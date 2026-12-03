--------------------------- MODULE SolverCallback ---------------------------
\* Iteration order of diffct/solvers.py `sirt` and `tv_reconstruction` with an
\* optional callback that may change the iterate in place, a checkpoint after
\* every completed iteration, and crash/resume from the latest checkpoint.
\*
\* Abstraction: an iterate is identified by its lineage, the sequence of
\* in-place changes applied since the initial volume ("u" = solver update,
\* "m" = callback change). A residual value is identified by the lineage of
\* the iterate it was computed from. Numerical values, operator changes, SIRT
\* normalizers and TV Adam moments are not modeled. The callback is
\* deterministic per iteration (Plan), as the resume-equivalence contract
\* requires; a crash can happen at any non-terminal step.
EXTENDS Naturals, Sequences
CONSTANTS MaxIterations, MaxCrashes, AfterCallback, Recompute, Witness
VARIABLES phase, it, x, resid, hist, ckpt, callbacks, plan, crashes, proj, resumed
vars == <<phase, it, x, resid, hist, ckpt, callbacks, plan, crashes, proj, resumed>>

Modes == {"observe", "mutate", "stop", "mutateStop", "raise"}
Mutates(m) == m \in {"mutate", "mutateStop"}
Stops(m) == m \in {"stop", "mutateStop"}
None == <<"none">>
NoCheckpoint == [ok |-> FALSE, it |-> 0, x |-> <<>>, hist |-> <<<<>>>>]

\* Lineage of the iterate an uninterrupted run hands to iteration k + 1.
RECURSIVE Ideal(_)
Ideal(k) == IF k = 0 THEN <<>>
            ELSE Ideal(k - 1) \o <<"u">> \o
                 (IF callbacks /\ Mutates(plan[k]) THEN <<"m">> ELSE <<>>)
IdealHistory(k) == [i \in 1..k + 1 |-> Ideal(i - 1)]

Init == /\ phase = "ready" /\ it = 0 /\ x = <<>> /\ resid = <<>>
        /\ hist = <<<<>>>>
        /\ ckpt = NoCheckpoint
        /\ callbacks \in BOOLEAN
        /\ plan \in [1..MaxIterations -> Modes]
        /\ crashes = 0 /\ proj = 0 /\ resumed = FALSE

\* One projection whenever the cached residual does not describe the iterate.
Begin == /\ phase = "ready" /\ it < MaxIterations
         /\ IF resid # x THEN /\ resid' = x /\ proj' = 1
                         ELSE /\ UNCHANGED resid /\ proj' = 0
         /\ phase' = "start"
         /\ UNCHANGED <<it, x, hist, ckpt, callbacks, plan, crashes, resumed>>

\* Backprojection update, then the projection for the post-update residual.
Update == /\ phase = "start"
          /\ x' = x \o <<"u">> /\ resid' = x \o <<"u">> /\ proj' = proj + 1
          /\ it' = it + 1
          /\ phase' = IF AfterCallback THEN "callback" ELSE "record"
          /\ UNCHANGED <<hist, ckpt, callbacks, plan, crashes, resumed>>

Callback == /\ phase = "callback"
            /\ LET m == plan[it] IN
               IF ~callbacks THEN /\ phase' = IF AfterCallback THEN "record" ELSE "decide"
                                  /\ UNCHANGED <<x, resid, proj>>
               ELSE IF m = "raise" THEN /\ phase' = "error"
                                        /\ UNCHANGED <<x, resid, proj>>
               ELSE /\ x' = IF Mutates(m) THEN x \o <<"m">> ELSE x
                    \* With a callback, recompute so the residual describes the post-callback iterate.
                    /\ IF Recompute /\ AfterCallback
                       THEN /\ resid' = x' /\ proj' = proj + 1
                       ELSE UNCHANGED <<resid, proj>>
                    /\ phase' = IF AfterCallback THEN "record" ELSE "decide"
            /\ UNCHANGED <<it, hist, ckpt, callbacks, plan, crashes, resumed>>

Record == /\ phase = "record"
          /\ hist' = Append(hist, resid)
          /\ ckpt' = [ok |-> TRUE, it |-> it, x |-> x, hist |-> Append(hist, resid)]
          /\ phase' = IF AfterCallback THEN "decide" ELSE "callback"
          /\ UNCHANGED <<it, x, resid, callbacks, plan, crashes, proj, resumed>>

Decide == /\ phase = "decide"
          /\ phase' = IF (callbacks /\ Stops(plan[it])) \/ it = MaxIterations THEN "done" ELSE "ready"
          /\ resumed' = FALSE /\ proj' = 0
          /\ UNCHANGED <<it, x, resid, hist, ckpt, callbacks, plan, crashes>>

\* Resuming at the target iteration count returns without another step.
Finish == /\ phase = "ready" /\ it = MaxIterations /\ phase' = "done"
          /\ UNCHANGED <<it, x, resid, hist, ckpt, callbacks, plan, crashes, proj, resumed>>

\* Process death at any non-terminal step; the next call resumes from the
\* latest published checkpoint (or starts over) and recomputes the residual.
Crash == /\ phase \notin {"done", "error"} /\ crashes < MaxCrashes
         /\ crashes' = crashes + 1 /\ phase' = "ready" /\ proj' = 0 /\ resumed' = TRUE
         /\ IF ~ckpt.ok
            THEN /\ it' = 0 /\ x' = <<>> /\ hist' = <<<<>>>>
            ELSE /\ it' = ckpt.it /\ x' = ckpt.x /\ hist' = ckpt.hist
         /\ resid' = None
         /\ UNCHANGED <<ckpt, callbacks, plan>>

Terminal == phase \in {"done", "error"} /\ UNCHANGED vars
Advance == Begin \/ Update \/ Callback \/ Record \/ Decide \/ Finish
Next == Advance \/ Crash \/ Terminal
Spec == Init /\ [][Next]_vars /\ WF_vars(Advance)

\* C2/C4: every history entry is the residual of the iterate the solver continues from.
HistoryIdeal == phase \in {"ready", "done"} => hist = IdealHistory(it)
\* C7: resumed runs continue from the same iterate as an uninterrupted run.
IterateIdeal == phase \in {"ready", "done"} => x = Ideal(it)
\* C5: a published checkpoint holds the post-callback iterate and its history.
CheckpointIdeal == ckpt.ok => (ckpt.x = Ideal(ckpt.it) /\ ckpt.hist = IdealHistory(ckpt.it))
\* C6: a raising callback publishes no checkpoint for its iteration.
NoCheckpointOnRaise == phase = "error" => (~ckpt.ok \/ ckpt.it < it)
\* C8: one projection per iteration without callbacks, two with callbacks,
\* one more on the first iteration after a resume.
ProjectionBound == proj <= (IF callbacks THEN 2 ELSE 1) + (IF resumed THEN 1 ELSE 0)
Termination == <>(phase \in {"done", "error"})

\* Reachability witnesses (expected to be violated).
MutateResumeNotReached == ~(Witness = "mutateResume" /\ phase = "done" /\ crashes > 0 /\ callbacks
                            /\ \E k \in 1..it : Mutates(plan[k]))
MutateStopNotReached == ~(Witness = "mutateStop" /\ phase = "done" /\ callbacks /\ plan[it] = "mutateStop")
RaiseNotReached == ~(Witness = "raise" /\ phase = "error" /\ ckpt.ok)
=============================================================================
