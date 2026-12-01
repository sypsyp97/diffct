--------------------------- MODULE ReportOwnership ---------------------------
EXTENDS Naturals, FiniteSets, TLC
CONSTANTS Threads, MaxCalls, Mutation, CheckUninstrumented, CheckSecondOrder
VARIABLES gen, active, view, calls, staleOverwrote, wrongIdentity,
          reachedStaleBwd, reachedBoundBwd, reachedSecondOrder

\* Models caller-owned execution generation and report ownership in:
\*   diffct/utils.py (_ExecutionRecord, _OwnerExecutionState, _ExecutionStats,
\*                    begin_execution, _publish_execution)
\*   diffct/operators.py (Projector._call_with_geometry, _ProjectorAutograd)
\*   diffct/backends.py (_PortableApply, ReferenceProjector._tensor_apply,
\*                       ReferenceProjector._geometry_grad)
\* Over-approximations (sound for safety and liveness):
\*   - Any completed forward call may run backward at any later time, including
\*     while a newer forward is running or after it finished, and may succeed
\*     or fail.
\*   - A succeeded first-order backward may also run one bounded second-order
\*     adjoint backward (create_graph=True) inheriting the same generation.
\*   - Forward calls nondeterministically use either the caller's Projector
\*     directly or a bound clone (trajectory override / learnable / surface),
\*     and either an instrumented path or uninstrumented full-CUDA path.
\*   - Data contents are abstracted to generation IDs and phase tags.

vars == <<gen, active, view, calls, staleOverwrote, wrongIdentity,
          reachedStaleBwd, reachedBoundBwd, reachedSecondOrder>>
CallIds == 1..MaxCalls
EmptyView == <<0, "none">>
Unused == [state |-> "unstarted", bound |-> FALSE, instrumented |-> TRUE,
           fwdReport |-> "none", bwdReport |-> "none",
           bwdPublishedTo |-> "none", secondDone |-> FALSE]

Init ==
  /\ gen = [t \in Threads |-> 0]
  /\ active = [t \in Threads |-> FALSE]
  /\ view = [t \in Threads |-> EmptyView]
  /\ calls = [t \in Threads |-> [c \in CallIds |-> Unused]]
  /\ staleOverwrote = FALSE
  /\ wrongIdentity = FALSE
  /\ reachedStaleBwd = FALSE
  /\ reachedBoundBwd = FALSE
  /\ reachedSecondOrder = FALSE

StartForward(t, isBound, isInstrumented) ==
  /\ ~active[t] /\ gen[t] < MaxCalls
  /\ LET nextGen == gen[t] + 1
     IN /\ gen' = [gen EXCEPT ![t] = nextGen]
        /\ active' = [active EXCEPT ![t] = TRUE]
        /\ view' = [view EXCEPT ![t] = EmptyView]
        /\ calls' = [calls EXCEPT ![t][nextGen] =
                      [state |-> "fwd_running", bound |-> isBound,
                       instrumented |-> isInstrumented,
                       fwdReport |-> "none", bwdReport |-> "none",
                       bwdPublishedTo |-> "none", secondDone |-> FALSE]]
  /\ UNCHANGED <<staleOverwrote, wrongIdentity, reachedStaleBwd,
                 reachedBoundBwd, reachedSecondOrder>>

FinishForwardOk(t) ==
  /\ active[t] /\ gen[t] > 0 /\ calls[t][gen[t]].state = "fwd_running"
  /\ LET g == gen[t]
         rep == IF calls[t][g].instrumented THEN "ok" ELSE "none"
     IN /\ calls' = [calls EXCEPT ![t][g].state = "fwd_ok",
                                  ![t][g].fwdReport = rep]
        /\ view' = [view EXCEPT ![t] = IF rep = "ok" THEN <<g, "fwd">> ELSE EmptyView]
  /\ active' = [active EXCEPT ![t] = FALSE]
  /\ UNCHANGED <<gen, staleOverwrote, wrongIdentity, reachedStaleBwd,
                 reachedBoundBwd, reachedSecondOrder>>

FinishForwardFail(t) ==
  /\ active[t] /\ gen[t] > 0 /\ calls[t][gen[t]].state = "fwd_running"
  /\ LET g == gen[t]
     IN /\ calls' = [calls EXCEPT ![t][g].state = "fwd_fail",
                                  ![t][g].fwdReport = "none"]
        /\ view' = [view EXCEPT ![t] = IF Mutation = "failKeepsStats" THEN <<g, "fwd">> ELSE EmptyView]
  /\ active' = [active EXCEPT ![t] = FALSE]
  /\ UNCHANGED <<gen, staleOverwrote, wrongIdentity, reachedStaleBwd,
                 reachedBoundBwd, reachedSecondOrder>>

\* Backward may start from fwd_ok (1st-order) or from bwd_ok once (2nd-order create_graph=True),
\* even while a newer generation is running or completed.
StartBackward(t, c) ==
  /\ (calls[t][c].state = "fwd_ok"
      \/ (CheckSecondOrder /\ calls[t][c].state = "bwd_ok" /\ ~calls[t][c].secondDone))
  /\ LET isCurrent == c = gen[t]
         isSecond == calls[t][c].state = "bwd_ok"
         isCloneMisrouted == calls[t][c].bound /\ Mutation = "boundCloneIdentity"
         clobbersStale == ~isCurrent /\ Mutation = "staleBackward" /\ ~isCloneMisrouted
     IN /\ calls' = [calls EXCEPT ![t][c].state = IF isSecond THEN "bwd2_running" ELSE "bwd_running"]
        /\ view' = IF (isCurrent /\ ~isCloneMisrouted) \/ clobbersStale
                   THEN [view EXCEPT ![t] = EmptyView]
                   ELSE view
        /\ staleOverwrote' = (staleOverwrote \/ clobbersStale)
  /\ UNCHANGED <<gen, active, wrongIdentity, reachedStaleBwd,
                 reachedBoundBwd, reachedSecondOrder>>

FinishBackwardOk(t, c) ==
  /\ calls[t][c].state \in {"bwd_running", "bwd2_running"}
  /\ LET isCurrent == c = gen[t]
         isSecond == calls[t][c].state = "bwd2_running"
         target == IF calls[t][c].bound /\ Mutation = "boundCloneIdentity" THEN "clone" ELSE "caller"
         rep == IF calls[t][c].instrumented THEN "ok" ELSE "none"
         writesStale == ~isCurrent /\ Mutation = "staleBackward" /\ target = "caller"
         newView == IF rep = "ok" THEN <<c, "bwd">> ELSE EmptyView
     IN /\ calls' = [calls EXCEPT ![t][c].state = "bwd_ok",
                                  ![t][c].bwdReport = rep,
                                  ![t][c].bwdPublishedTo = target,
                                  ![t][c].secondDone = (calls[t][c].secondDone \/ isSecond)]
        /\ wrongIdentity' = (wrongIdentity \/ target = "clone")
        /\ view' = IF (isCurrent /\ target = "caller") \/ writesStale
                   THEN [view EXCEPT ![t] = newView]
                   ELSE view
        /\ staleOverwrote' = (staleOverwrote \/ writesStale)
        /\ reachedStaleBwd' = (reachedStaleBwd \/ (~isCurrent /\ ~writesStale /\ target = "caller" /\ rep = "ok"))
        /\ reachedBoundBwd' = (reachedBoundBwd \/ (calls[t][c].bound /\ target = "caller" /\ rep = "ok"))
        /\ reachedSecondOrder' = (reachedSecondOrder \/ (isSecond /\ ~isCurrent /\ ~writesStale))
  /\ UNCHANGED <<gen, active>>

FinishBackwardFail(t, c) ==
  /\ calls[t][c].state \in {"bwd_running", "bwd2_running"}
  /\ LET isCurrent == c = gen[t]
         isSecond == calls[t][c].state = "bwd2_running"
         target == IF calls[t][c].bound /\ Mutation = "boundCloneIdentity" THEN "clone" ELSE "caller"
         clobbersStale == ~isCurrent /\ Mutation = "staleBackward" /\ target = "caller"
     IN /\ calls' = [calls EXCEPT ![t][c].state = "bwd_fail",
                                  ![t][c].bwdReport = "none",
                                  ![t][c].bwdPublishedTo = target,
                                  ![t][c].secondDone = (calls[t][c].secondDone \/ isSecond)]
        /\ wrongIdentity' = (wrongIdentity \/ target = "clone")
        /\ view' = IF isCurrent /\ target = "caller"
                   THEN [view EXCEPT ![t] = IF Mutation = "failKeepsStats" THEN <<c, "fwd">> ELSE EmptyView]
                   ELSE IF clobbersStale THEN [view EXCEPT ![t] = EmptyView]
                   ELSE view
        /\ staleOverwrote' = (staleOverwrote \/ clobbersStale)
  /\ UNCHANGED <<gen, active, reachedStaleBwd, reachedBoundBwd, reachedSecondOrder>>

Done == \A t \in Threads :
  /\ gen[t] = MaxCalls /\ ~active[t]
  /\ \A c \in CallIds :
       calls[t][c].state = "fwd_fail"
       \/ calls[t][c].state = "bwd_fail"
       \/ (calls[t][c].state = "bwd_ok" /\ (~CheckSecondOrder \/ calls[t][c].secondDone))

InstChoices == IF CheckUninstrumented THEN BOOLEAN ELSE {TRUE}

Advance == \E t \in Threads :
  (\E b \in BOOLEAN, inst \in InstChoices : StartForward(t, b, inst))
  \/ FinishForwardOk(t)
  \/ FinishForwardFail(t)
  \/ (\E c \in CallIds : StartBackward(t, c) \/ FinishBackwardOk(t, c) \/ FinishBackwardFail(t, c))

Next == Advance \/ (Done /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Advance)
ThreadSymmetry == Permutations(Threads)

ViewVals == {EmptyView} \cup (CallIds \X {"fwd", "bwd"})
TypeOK ==
  /\ gen \in [Threads -> 0..MaxCalls]
  /\ active \in [Threads -> BOOLEAN]
  /\ view \in [Threads -> ViewVals]
  /\ calls \in [Threads -> [CallIds -> [
       state : {"unstarted", "fwd_running", "fwd_ok", "fwd_fail",
                "bwd_running", "bwd2_running", "bwd_ok", "bwd_fail"},
       bound : BOOLEAN,
       instrumented : BOOLEAN,
       fwdReport : {"none", "ok"},
       bwdReport : {"none", "ok"},
       bwdPublishedTo : {"none", "caller", "clone"},
       secondDone : BOOLEAN]]]
  /\ {staleOverwrote, wrongIdentity, reachedStaleBwd,
      reachedBoundBwd, reachedSecondOrder} \subseteq BOOLEAN

\* Compatibility view always reflects ONLY current generation's record (never overwritten or cleared by stale gen).
ExpectedCurrentView(t) ==
  IF gen[t] = 0 THEN EmptyView
  ELSE LET cur == calls[t][gen[t]]
       IN IF cur.state = "fwd_ok" /\ cur.fwdReport = "ok" THEN <<gen[t], "fwd">>
          ELSE IF cur.state = "bwd_ok" /\ cur.bwdReport = "ok" THEN <<gen[t], "bwd">>
          ELSE EmptyView

NoStaleOverwrite ==
  /\ ~staleOverwrote
  /\ \A t \in Threads : view[t] = EmptyView \/ view[t][1] = gen[t]
  /\ \A t \in Threads : (gen[t] > 0 /\ calls[t][gen[t]].state = "fwd_ok" /\ calls[t][gen[t]].fwdReport = "ok")
                        => view[t] = <<gen[t], "fwd">>

CallerIdentity ==
  /\ ~wrongIdentity
  /\ \A t \in Threads : \A c \in CallIds :
       calls[t][c].state \in {"bwd_ok", "bwd_fail"} => calls[t][c].bwdPublishedTo = "caller"

NoStatsOnActiveFailure ==
  \A t \in Threads :
    (gen[t] > 0 /\ calls[t][gen[t]].state \in {"fwd_fail", "bwd_fail"}) => view[t] = EmptyView

BoundCurrentShowsBackward ==
  \A t \in Threads : view[t] = ExpectedCurrentView(t)

Termination == <>Done

\* Reachability witnesses (must be violated by positive spec to prove non-vacuity).
StaleBackwardNotReached == ~reachedStaleBwd
BoundBackwardNotReached == ~reachedBoundBwd
SecondOrderNotReached == ~reachedSecondOrder
=============================================================================
