---------------------------- MODULE MappedSolverIO ----------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Ranks, Mutation
VARIABLES attempt, faultKind, pc, localErr, agreedErr, errKind,
          rootDir, rootCreator, stepDir, stepCreator, rankDir, createdRank,
          cleanupFailed, reportedCleanupFail,
          deletedPreexisting, leakedAttemptDir,
          reachedMidIOAbort, reachedPublishRetryCommit, reachedPreexistingConflict,
          reachedCleanupFailReported

\* Models mapped CGLS rank-local I/O failure gating and explicit checkpoint
\* phases / layered attempt-created directory cleanup in:
\*   diffct/solvers.py (cgls_into init/resume, update_blocks x/r and p, per-iter & final flush)
\*   diffct/_solver_state.py (squared_norm, solver_io_phase, save_checkpoint,
\*                            _CheckpointAttempt, _mkdir_tracked, _cleanup_rank_dir,
\*                            _cleanup_parent_dirs)
\*   diffct/distribution.py (preflight OSError preservation)
\* Over-approximations (sound for safety and liveness):
\*   - Rank 1 may experience a caught exception at any single local I/O boundary:
\*     init/resume copy, norm read, update x/r, update p, iter flush, final flush,
\*     checkpoint staging, checkpoint atomic publish, pre-existing rank conflict,
\*     or rank-directory deletion failure during abort cleanup.
\*   - Shared rootDir and stepDir creation races between ranks; cleanup runs
\*     rank -> sync -> step -> sync -> root (removing only attempt-created dirs).
\*     Cleanup failures never skip the cross-rank cleanup sync and are reported
\*     collectively across all ranks.
\*   - On attempt 2 (retry of the SAME step), transient faults clear while
\*     pre-existing directory conflicts and uncleaned leftover rank directories
\*     persist on disk until removed externally.
\* Excluded: dead-rank crashes (SIGKILL) and rollback of caller-owned output.

vars == <<attempt, faultKind, pc, localErr, agreedErr, errKind,
          rootDir, rootCreator, stepDir, stepCreator, rankDir, createdRank,
          cleanupFailed, reportedCleanupFail,
          deletedPreexisting, leakedAttemptDir,
          reachedMidIOAbort, reachedPublishRetryCommit, reachedPreexistingConflict,
          reachedCleanupFailReported>>

FaultKinds == {"none", "init_io", "norm_read", "update_xr", "update_p",
               "flush_x", "final_flush", "ckpt_stage", "ckpt_publish",
               "ckpt_preexisting", "ckpt_cleanup_fail"}
AllAt(label) == \A r \in Ranks : pc[r] = label
AnyErr == \E r \in Ranks : localErr[r]
Terminal == \A r \in Ranks : pc[r] \in {"error", "done"}
CollectivePCs == {"norm_reduce", "op2", "norm2_reduce", "ckpt_mkdir_root", "final_flush_gate", "done"}

Init ==
  /\ attempt = 1
  /\ faultKind \in FaultKinds
  /\ pc = [r \in Ranks |-> "init_io"]
  /\ localErr = [r \in Ranks |-> FALSE]
  /\ agreedErr = FALSE
  /\ errKind = [r \in Ranks |-> "none"]
  /\ rootDir = IF faultKind = "ckpt_preexisting" THEN "preexisting" ELSE "absent"
  /\ rootCreator = 0
  /\ stepDir = IF faultKind = "ckpt_preexisting" THEN "preexisting" ELSE "absent"
  /\ stepCreator = 0
  /\ rankDir = [r \in Ranks |-> IF faultKind = "ckpt_preexisting" /\ r = 1
                                THEN "preexisting" ELSE "absent"]
  /\ createdRank = [r \in Ranks |-> FALSE]
  /\ cleanupFailed = [r \in Ranks |-> FALSE]
  /\ reportedCleanupFail = [r \in Ranks |-> FALSE]
  /\ deletedPreexisting = FALSE
  /\ leakedAttemptDir = FALSE
  /\ reachedMidIOAbort = FALSE
  /\ reachedPublishRetryCommit = FALSE
  /\ reachedPreexistingConflict = FALSE
  /\ reachedCleanupFailReported = FALSE

\* Helper macro-like transitions for gated local I/O phases (preserving OSError via preflight)
LocalPhase(r, curPc, gatePc, targetFault) ==
  /\ pc[r] = curPc
  /\ LET fail == attempt = 1 /\ r = 1 /\ faultKind = targetFault
     IN /\ localErr' = [localErr EXCEPT ![r] = fail]
        /\ errKind' = [errKind EXCEPT ![r] = IF fail /\ Mutation = "ungatedIO" THEN "oserror" ELSE @]
        /\ pc' = [pc EXCEPT ![r] = IF fail /\ Mutation = "ungatedIO" THEN "error" ELSE gatePc]
  /\ UNCHANGED <<attempt, faultKind, agreedErr, rootDir, rootCreator, stepDir,
                 stepCreator, rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

AgreeLocalPhase(gatePc, nextPc) ==
  /\ AllAt(gatePc) /\ Mutation # "ungatedIO"
  /\ pc' = [r \in Ranks |-> IF AnyErr THEN "error" ELSE nextPc]
  /\ errKind' = [r \in Ranks |-> IF AnyErr THEN "oserror" ELSE "none"]
  /\ agreedErr' = AnyErr
  /\ reachedMidIOAbort' = (reachedMidIOAbort \/ AnyErr)
  /\ UNCHANGED <<attempt, faultKind, localErr, rootDir, rootCreator, stepDir,
                 stepCreator, rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedPublishRetryCommit,
                 reachedPreexistingConflict, reachedCleanupFailReported>>

SkipLocalGate(r, gatePc, nextPc) ==
  /\ Mutation = "ungatedIO" /\ pc[r] = gatePc
  /\ pc' = [pc EXCEPT ![r] = nextPc]
  /\ UNCHANGED <<attempt, faultKind, localErr, agreedErr, errKind, rootDir,
                 rootCreator, stepDir, stepCreator, rankDir, createdRank,
                 cleanupFailed, reportedCleanupFail, deletedPreexisting,
                 leakedAttemptDir, reachedMidIOAbort, reachedPublishRetryCommit,
                 reachedPreexistingConflict, reachedCleanupFailReported>>

CollectiveStep(curPc, nextPc) ==
  /\ AllAt(curPc)
  /\ pc' = [r \in Ranks |-> nextPc]
  /\ UNCHANGED <<attempt, faultKind, localErr, agreedErr, errKind, rootDir,
                 rootCreator, stepDir, stepCreator, rankDir, createdRank,
                 cleanupFailed, reportedCleanupFail, deletedPreexisting,
                 leakedAttemptDir, reachedMidIOAbort, reachedPublishRetryCommit,
                 reachedPreexistingConflict, reachedCleanupFailReported>>

\* ---- Checkpoint layered mkdir: root -> step -> rank ----
CkptMkdirRoot(r) ==
  /\ pc[r] = "ckpt_mkdir_root"
  /\ IF rootDir = "absent" THEN
       /\ rootDir' = "created" /\ rootCreator' = r
     ELSE
       UNCHANGED <<rootDir, rootCreator>>
  /\ pc' = [pc EXCEPT ![r] = "ckpt_mkdir_step"]
  /\ UNCHANGED <<attempt, faultKind, localErr, agreedErr, errKind, stepDir,
                 stepCreator, rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

CkptMkdirStep(r) ==
  /\ pc[r] = "ckpt_mkdir_step"
  /\ IF stepDir = "absent" THEN
       /\ stepDir' = "created" /\ stepCreator' = r
     ELSE
       UNCHANGED <<stepDir, stepCreator>>
  /\ pc' = [pc EXCEPT ![r] = "ckpt_stage"]
  /\ UNCHANGED <<attempt, faultKind, localErr, agreedErr, errKind, rootDir,
                 rootCreator, rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

CkptStage(r) ==
  /\ pc[r] = "ckpt_stage"
  /\ LET alreadyExists == rankDir[r] # "absent"
         stageFail == attempt = 1 /\ r = 1 /\ faultKind = "ckpt_stage"
     IN IF alreadyExists THEN
          /\ createdRank' = [createdRank EXCEPT ![r] = FALSE]
          /\ rankDir' = rankDir
          /\ localErr' = [localErr EXCEPT ![r] = TRUE]
        ELSE
          /\ createdRank' = [createdRank EXCEPT ![r] = TRUE]
          /\ rankDir' = [rankDir EXCEPT ![r] = "created"]
          /\ localErr' = [localErr EXCEPT ![r] = stageFail]
  /\ pc' = [pc EXCEPT ![r] = "ckpt_stage_gate"]
  /\ UNCHANGED <<attempt, faultKind, agreedErr, errKind, rootDir, rootCreator,
                 stepDir, stepCreator, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

AgreeCkptStage ==
  /\ AllAt("ckpt_stage_gate")
  /\ agreedErr' = AnyErr
  /\ pc' = [r \in Ranks |-> IF AnyErr THEN "ckpt_cleanup_rank" ELSE "ckpt_publish"]
  /\ localErr' = [r \in Ranks |-> FALSE]
  /\ errKind' = [r \in Ranks |-> IF AnyErr THEN "valueerror" ELSE "none"]
  /\ UNCHANGED <<attempt, faultKind, rootDir, rootCreator, stepDir, stepCreator,
                 rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

CkptPublish(r) ==
  /\ pc[r] = "ckpt_publish"
  /\ LET pubFail == attempt = 1 /\ r = 1 /\ faultKind \in {"ckpt_publish", "ckpt_cleanup_fail"}
     IN /\ localErr' = [localErr EXCEPT ![r] = pubFail]
        /\ rankDir' = [rankDir EXCEPT ![r] = IF pubFail THEN @ ELSE "committed"]
        /\ errKind' = [errKind EXCEPT ![r] = IF pubFail /\ Mutation = "unagreedPublish" THEN "valueerror" ELSE @]
        /\ pc' = [pc EXCEPT ![r] = IF Mutation = "unagreedPublish"
                                   THEN (IF pubFail THEN "error" ELSE "final_flush")
                                   ELSE "ckpt_publish_gate"]
  /\ UNCHANGED <<attempt, faultKind, agreedErr, rootDir, rootCreator, stepDir,
                 stepCreator, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

AgreeCkptPublish ==
  /\ AllAt("ckpt_publish_gate") /\ Mutation # "unagreedPublish"
  /\ agreedErr' = AnyErr
  /\ pc' = [r \in Ranks |-> IF AnyErr THEN "ckpt_cleanup_rank" ELSE "final_flush"]
  /\ errKind' = [r \in Ranks |-> IF AnyErr THEN "valueerror" ELSE "none"]
  /\ UNCHANGED <<attempt, faultKind, localErr, rootDir, rootCreator, stepDir,
                 stepCreator, rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

\* ---- Layered bottom-up cleanup: rank -> sync -> step -> sync -> root ----
CkptCleanupRank(r) ==
  /\ pc[r] = "ckpt_cleanup_rank"
  /\ LET shouldRemove == IF Mutation = "noCleanup" THEN FALSE
                         ELSE IF Mutation = "deletePreexisting" THEN rankDir[r] # "absent"
                         ELSE createdRank[r]
         cleanFail == attempt = 1 /\ r = 1 /\ faultKind = "ckpt_cleanup_fail" /\ shouldRemove
         wasPre == rankDir[r] = "preexisting"
     IN /\ rankDir' = [rankDir EXCEPT ![r] = IF shouldRemove /\ ~cleanFail THEN "absent" ELSE @]
        /\ cleanupFailed' = [cleanupFailed EXCEPT ![r] = cleanFail]
        /\ deletedPreexisting' = (deletedPreexisting \/ (shouldRemove /\ ~cleanFail /\ wasPre))
  /\ pc' = [pc EXCEPT ![r] = "ckpt_cleanup_rank_sync"]
  /\ UNCHANGED <<attempt, faultKind, localErr, agreedErr, errKind, rootDir,
                 rootCreator, stepDir, stepCreator, createdRank, reportedCleanupFail,
                 leakedAttemptDir, reachedMidIOAbort, reachedPublishRetryCommit,
                 reachedPreexistingConflict, reachedCleanupFailReported>>

CkptCleanupStep ==
  /\ AllAt("ckpt_cleanup_rank_sync")
  /\ LET stepEmpty == \A p \in Ranks : rankDir[p] = "absent"
         removeStep == Mutation # "noCleanup" /\ stepDir = "created" /\ stepCreator \in Ranks /\ stepEmpty
     IN /\ stepDir' = IF removeStep THEN "absent" ELSE stepDir
        /\ stepCreator' = IF removeStep THEN 0 ELSE stepCreator
  /\ pc' = [p \in Ranks |-> "ckpt_cleanup_step_sync"]
  /\ UNCHANGED <<attempt, faultKind, localErr, agreedErr, errKind, rootDir,
                 rootCreator, rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
                 reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

CkptCleanupRoot ==
  /\ AllAt("ckpt_cleanup_step_sync")
  /\ LET rootEmpty == stepDir = "absent"
         removeRoot == Mutation # "noCleanup" /\ rootDir = "created" /\ rootCreator \in Ranks /\ rootEmpty
         anyCleanupFail == \E p \in Ranks : cleanupFailed[p]
         reportCleanup == anyCleanupFail /\ Mutation # "silentCleanupFail"
     IN /\ rootDir' = IF removeRoot THEN "absent" ELSE rootDir
        /\ rootCreator' = IF removeRoot THEN 0 ELSE rootCreator
        /\ reportedCleanupFail' = [p \in Ranks |-> reportCleanup]
        /\ errKind' = [p \in Ranks |-> IF reportCleanup THEN "cleanup_error" ELSE errKind[p]]
        /\ leakedAttemptDir' = (leakedAttemptDir
             \/ (~anyCleanupFail /\
                 ((\E p \in Ranks : createdRank[p] /\ rankDir[p] # "absent")
                  \/ (stepDir = "created" /\ \A p \in Ranks : rankDir[p] = "absent")
                  \/ (rootDir = "created" /\ rootEmpty /\ ~removeRoot))))
        /\ reachedPreexistingConflict' = (reachedPreexistingConflict \/
             (faultKind = "ckpt_preexisting" /\ rankDir[1] = "preexisting" /\ rankDir[2] = "absent"))
        /\ reachedCleanupFailReported' = (reachedCleanupFailReported \/
             (reportCleanup /\ rankDir[1] = "created" /\ rankDir[2] = "absent"))
  /\ pc' = [p \in Ranks |-> "error"]
  /\ createdRank' = [p \in Ranks |-> FALSE]
  /\ UNCHANGED <<attempt, faultKind, localErr, agreedErr, stepDir,
                 stepCreator, rankDir, cleanupFailed, deletedPreexisting,
                 reachedMidIOAbort, reachedPublishRetryCommit>>

\* ---- Final post-loop flush before returning SolverResult ----
AgreeFinalFlush ==
  /\ AllAt("final_flush_gate") /\ Mutation # "ungatedIO"
  /\ pc' = [r \in Ranks |-> IF AnyErr THEN "error" ELSE "done"]
  /\ errKind' = [r \in Ranks |-> IF AnyErr THEN "oserror" ELSE "none"]
  /\ agreedErr' = AnyErr
  /\ reachedMidIOAbort' = (reachedMidIOAbort \/ AnyErr)
  /\ reachedPublishRetryCommit' = (reachedPublishRetryCommit \/
       (attempt = 2 /\ faultKind = "ckpt_publish" /\ ~AnyErr))
  /\ UNCHANGED <<attempt, faultKind, localErr, rootDir, rootCreator, stepDir,
                 stepCreator, rankDir, createdRank, cleanupFailed, reportedCleanupFail,
                 deletedPreexisting, leakedAttemptDir, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

RetrySameStep ==
  /\ attempt = 1 /\ Terminal
  /\ attempt' = 2
  /\ IF AllAt("error") /\ faultKind \notin {"ckpt_preexisting", "ckpt_cleanup_fail"} THEN
       /\ pc' = [r \in Ranks |-> "init_io"]
       /\ localErr' = [r \in Ranks |-> FALSE]
       /\ agreedErr' = FALSE
       /\ errKind' = [r \in Ranks |-> "none"]
       /\ createdRank' = [r \in Ranks |-> FALSE]
       /\ cleanupFailed' = [r \in Ranks |-> FALSE]
       /\ reportedCleanupFail' = [r \in Ranks |-> FALSE]
     ELSE
       UNCHANGED <<pc, localErr, agreedErr, errKind, createdRank, cleanupFailed, reportedCleanupFail>>
  /\ UNCHANGED <<faultKind, rootDir, rootCreator, stepDir, stepCreator,
                 rankDir, deletedPreexisting, leakedAttemptDir,
                 reachedMidIOAbort, reachedPublishRetryCommit, reachedPreexistingConflict,
                 reachedCleanupFailReported>>

Advance ==
  (\E r \in Ranks :
      LocalPhase(r, "init_io", "init_gate", "init_io")
   \/ SkipLocalGate(r, "init_gate", "norm_read")
   \/ LocalPhase(r, "norm_read", "norm_gate", "norm_read")
   \/ SkipLocalGate(r, "norm_gate", "norm_reduce")
   \/ LocalPhase(r, "update_xr", "xr_gate", "update_xr")
   \/ SkipLocalGate(r, "xr_gate", "op2")
   \/ LocalPhase(r, "update_p", "p_gate", "update_p")
   \/ SkipLocalGate(r, "p_gate", "norm2_reduce")
   \/ LocalPhase(r, "flush_x", "flush_gate", "flush_x")
   \/ SkipLocalGate(r, "flush_gate", "ckpt_mkdir_root")
   \/ LocalPhase(r, "final_flush", "final_flush_gate", "final_flush")
   \/ SkipLocalGate(r, "final_flush_gate", "done")
   \/ CkptMkdirRoot(r) \/ CkptMkdirStep(r) \/ CkptStage(r) \/ CkptPublish(r)
   \/ CkptCleanupRank(r))
  \/ AgreeLocalPhase("init_gate", "norm_read")
  \/ AgreeLocalPhase("norm_gate", "norm_reduce")
  \/ CollectiveStep("norm_reduce", "update_xr")
  \/ AgreeLocalPhase("xr_gate", "op2")
  \/ CollectiveStep("op2", "update_p")
  \/ AgreeLocalPhase("p_gate", "norm2_reduce")
  \/ CollectiveStep("norm2_reduce", "flush_x")
  \/ AgreeLocalPhase("flush_gate", "ckpt_mkdir_root")
  \/ AgreeCkptStage \/ AgreeCkptPublish \/ CkptCleanupStep \/ CkptCleanupRoot
  \/ AgreeFinalFlush \/ RetrySameStep

Done == attempt = 2 /\ Terminal
Next == Advance \/ (Done /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Advance)

TypeOK ==
  /\ attempt \in 1..2
  /\ faultKind \in FaultKinds
  /\ pc \in [Ranks -> {"init_io", "init_gate", "norm_read", "norm_gate", "norm_reduce",
                       "update_xr", "xr_gate", "op2", "update_p", "p_gate", "norm2_reduce",
                       "flush_x", "flush_gate", "ckpt_mkdir_root", "ckpt_mkdir_step",
                       "ckpt_stage", "ckpt_stage_gate", "ckpt_publish", "ckpt_publish_gate",
                       "ckpt_cleanup_rank", "ckpt_cleanup_rank_sync", "ckpt_cleanup_step_sync",
                       "final_flush", "final_flush_gate", "error", "done"}]
  /\ localErr \in [Ranks -> BOOLEAN]
  /\ agreedErr \in BOOLEAN
  /\ errKind \in [Ranks -> {"none", "oserror", "valueerror", "cleanup_error"}]
  /\ rootDir \in {"absent", "preexisting", "created"}
  /\ rootCreator \in {0} \cup Ranks
  /\ stepDir \in {"absent", "preexisting", "created"}
  /\ stepCreator \in {0} \cup Ranks
  /\ rankDir \in [Ranks -> {"absent", "preexisting", "created", "committed"}]
  /\ createdRank \in [Ranks -> BOOLEAN]
  /\ cleanupFailed \in [Ranks -> BOOLEAN]
  /\ reportedCleanupFail \in [Ranks -> BOOLEAN]
  /\ {deletedPreexisting, leakedAttemptDir, reachedMidIOAbort,
      reachedPublishRetryCommit, reachedPreexistingConflict,
      reachedCleanupFailReported} \subseteq BOOLEAN

\* Order-independent safety invariant: no rank waits at a collective or returns done while a peer errored.
NoStrandedCollective ==
  (\E r \in Ranks : pc[r] \in CollectivePCs) => (\A p \in Ranks : pc[p] # "error")

SolverOutcomeAgreement ==
  Terminal =>
    /\ (AllAt("done") \/ AllAt("error"))
    /\ (\A r, p \in Ranks : errKind[r] = errKind[p])

NoLeakedAttemptDir == ~leakedAttemptDir
CleanupFailureReported ==
  (Terminal /\ (\E r \in Ranks : cleanupFailed[r])) =>
    (\A r \in Ranks : reportedCleanupFail[r] /\ errKind[r] = "cleanup_error")
PreexistingPreserved ==
  ~deletedPreexisting /\ (faultKind = "ckpt_preexisting" =>
    rootDir = "preexisting" /\ stepDir = "preexisting" /\ rankDir[1] = "preexisting")

Termination == <>Done
RecoverableRetryCommits ==
  (faultKind \notin {"ckpt_preexisting", "final_flush", "ckpt_cleanup_fail"}) =>
    <>(attempt = 2 /\ AllAt("done"))

\* Reachability witnesses (must be violated by positive spec to prove non-vacuity).
MidIOAbortNotReached == ~reachedMidIOAbort
PublishRetryCommitNotReached == ~reachedPublishRetryCommit
PreexistingConflictNotReached == ~reachedPreexistingConflict
CleanupFailReportedNotReached == ~reachedCleanupFailReported
=============================================================================
