---------------------------- MODULE SearchWorker ----------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS MaxMessages, Mutation
VARIABLES phase, backend, hasExtractor, stagedExtractor, runningQuery, latestQuery,
          nextQueryId, loadCount, terminalSignals, msgsLeft, closed,
          lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce,
          reachedEmbedFallback

\* Models the documentation semantic search Web Worker explicit lifecycle in:
\*   docs/source/_static/search-worker.js (load, drain, fallback, fail, onmessage)
\* Over-approximations (sound for safety and liveness):
\*   - Splits model pipeline creation (stagedExtractor) and post-cache-check
\*     publication (LoadPostReady) so embeds/failures arriving in that async
\*     window are explicitly explored.
\*   - Host may send load or embed messages in any order up to MaxMessages,
\*     including duplicate loads and late embeds/continuations after terminal.
\*   - Tracks query IDs (runningQuery, latestQuery) to verify newest-only coalescing.

vars == <<phase, backend, hasExtractor, stagedExtractor, runningQuery, latestQuery,
          nextQueryId, loadCount, terminalSignals, msgsLeft, closed,
          lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce,
          reachedEmbedFallback>>

Init ==
  /\ phase = "idle"
  /\ backend = "none"
  /\ hasExtractor = FALSE
  /\ stagedExtractor = FALSE
  /\ runningQuery = 0
  /\ latestQuery = 0
  /\ nextQueryId = 0
  /\ loadCount = 0
  /\ terminalSignals = 0
  /\ msgsLeft = MaxMessages
  /\ closed = FALSE
  /\ lateOutputAfterTerminal = FALSE
  /\ reenteredAfterFallback = FALSE
  /\ wrongCoalesce = FALSE
  /\ reachedEmbedFallback = FALSE

Terminal == phase \in {"fallback", "failed"}

RecvLoad ==
  /\ msgsLeft > 0
  /\ msgsLeft' = msgsLeft - 1
  /\ IF phase = "idle" \/ (Mutation = "duplicateLoad" /\ ~Terminal) THEN
       /\ phase' = "loading"
       /\ loadCount' = loadCount + 1
     ELSE
       UNCHANGED <<phase, loadCount>>
  /\ UNCHANGED <<backend, hasExtractor, stagedExtractor, runningQuery, latestQuery,
                 nextQueryId, terminalSignals, closed, lateOutputAfterTerminal,
                 reenteredAfterFallback, wrongCoalesce, reachedEmbedFallback>>

\* Step 1 of load(): pipeline resolved, cache check still pending.
\* Shipped code keeps extractor staged locally (hasExtractor stays FALSE until ready).
LoadStagePipeline(b) ==
  /\ phase = "loading" /\ ~stagedExtractor /\ b \in {"webgpu", "wasm"}
  /\ stagedExtractor' = TRUE
  /\ backend' = b
  /\ UNCHANGED <<phase, hasExtractor, runningQuery, latestQuery, nextQueryId,
                 loadCount, terminalSignals, msgsLeft, closed,
                 lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce,
                 reachedEmbedFallback>>

\* Step 2 of load(): cache check completes -> atomically commit extractor and post ready.
LoadPostReady ==
  /\ stagedExtractor
  /\ IF phase = "loading" THEN
       /\ phase' = "ready"
       /\ hasExtractor' = TRUE
       /\ stagedExtractor' = FALSE
       /\ UNCHANGED lateOutputAfterTerminal
     ELSE
       \* Late continuation after terminal: shipped code checks phase === 'loading' and drops it.
       /\ stagedExtractor' = FALSE
       /\ lateOutputAfterTerminal' = (lateOutputAfterTerminal \/ Mutation = "fallbackReentry")
       /\ UNCHANGED <<phase, hasExtractor>>
  /\ UNCHANGED <<backend, runningQuery, latestQuery, nextQueryId, loadCount,
                 terminalSignals, msgsLeft, closed, reenteredAfterFallback,
                 wrongCoalesce, reachedEmbedFallback>>

LoadWebGpuFallback ==
  /\ phase = "loading" /\ ~stagedExtractor
  /\ terminalSignals' = terminalSignals + 1
  /\ IF Mutation = "fallbackReentry" THEN
       /\ phase' = "idle"
       /\ UNCHANGED <<hasExtractor, latestQuery, closed>>
     ELSE
       /\ phase' = "fallback"
       /\ hasExtractor' = FALSE
       /\ latestQuery' = 0
       /\ closed' = TRUE
  /\ UNCHANGED <<backend, stagedExtractor, runningQuery, nextQueryId, loadCount,
                 msgsLeft, lateOutputAfterTerminal, reenteredAfterFallback,
                 wrongCoalesce, reachedEmbedFallback>>

LoadFatal ==
  /\ phase = "loading"
  /\ phase' = "failed"
  /\ hasExtractor' = FALSE
  /\ stagedExtractor' = FALSE
  /\ latestQuery' = 0
  /\ closed' = TRUE
  /\ terminalSignals' = terminalSignals + 1
  /\ UNCHANGED <<backend, runningQuery, nextQueryId, loadCount, msgsLeft,
                 lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce,
                 reachedEmbedFallback>>

RecvEmbed ==
  /\ msgsLeft > 0
  /\ msgsLeft' = msgsLeft - 1
  /\ IF ~Terminal THEN
       /\ nextQueryId' = nextQueryId + 1
       /\ latestQuery' = nextQueryId + 1
     ELSE
       UNCHANGED <<nextQueryId, latestQuery>>
  /\ UNCHANGED <<phase, backend, hasExtractor, stagedExtractor, runningQuery,
                 loadCount, terminalSignals, closed, lateOutputAfterTerminal,
                 reenteredAfterFallback, wrongCoalesce, reachedEmbedFallback>>

StartDrain ==
  /\ phase = "ready" /\ hasExtractor /\ latestQuery > 0
  /\ phase' = "draining"
  /\ runningQuery' = latestQuery
  /\ wrongCoalesce' = (wrongCoalesce \/ latestQuery # nextQueryId)
  /\ latestQuery' = 0
  /\ reenteredAfterFallback' = (reenteredAfterFallback \/ terminalSignals > 0)
  /\ UNCHANGED <<backend, hasExtractor, stagedExtractor, nextQueryId, loadCount,
                 terminalSignals, msgsLeft, closed, lateOutputAfterTerminal,
                 reachedEmbedFallback>>

EmbedOk ==
  /\ phase = "draining"
  /\ phase' = "ready"
  /\ runningQuery' = 0
  /\ UNCHANGED <<backend, hasExtractor, stagedExtractor, latestQuery, nextQueryId,
                 loadCount, terminalSignals, msgsLeft, closed,
                 lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce,
                 reachedEmbedFallback>>

EmbedWebGpuFallback ==
  /\ phase = "draining" /\ backend = "webgpu"
  /\ terminalSignals' = terminalSignals + 1
  /\ reachedEmbedFallback' = TRUE
  /\ runningQuery' = 0
  /\ IF Mutation = "fallbackReentry" THEN
       /\ phase' = "ready"
       /\ UNCHANGED <<hasExtractor, latestQuery, closed>>
     ELSE
       /\ phase' = "fallback"
       /\ hasExtractor' = FALSE
       /\ latestQuery' = 0
       /\ closed' = TRUE
  /\ UNCHANGED <<backend, stagedExtractor, nextQueryId, loadCount, msgsLeft,
                 lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce>>

EmbedFatal ==
  /\ phase = "draining" /\ backend = "wasm"
  /\ phase' = "failed"
  /\ hasExtractor' = FALSE
  /\ runningQuery' = 0
  /\ latestQuery' = 0
  /\ closed' = TRUE
  /\ terminalSignals' = terminalSignals + 1
  /\ UNCHANGED <<backend, stagedExtractor, nextQueryId, loadCount, msgsLeft,
                 lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce,
                 reachedEmbedFallback>>

UnhandledRejection ==
  /\ ~Terminal /\ phase \in {"loading", "ready", "draining"}
  /\ phase' = "failed"
  /\ hasExtractor' = FALSE
  /\ runningQuery' = 0
  /\ latestQuery' = 0
  /\ closed' = TRUE
  /\ terminalSignals' = terminalSignals + 1
  /\ UNCHANGED <<backend, stagedExtractor, nextQueryId, loadCount, msgsLeft,
                 lateOutputAfterTerminal, reenteredAfterFallback, wrongCoalesce,
                 reachedEmbedFallback>>

Done ==
  /\ msgsLeft = 0 /\ ~stagedExtractor
  /\ (Terminal \/ phase = "idle" \/ (phase = "ready" /\ latestQuery = 0))

Advance ==
  RecvLoad \/ (\E b \in {"webgpu", "wasm"} : LoadStagePipeline(b))
  \/ LoadPostReady \/ LoadWebGpuFallback \/ LoadFatal
  \/ RecvEmbed \/ StartDrain \/ EmbedOk \/ EmbedWebGpuFallback \/ EmbedFatal
  \/ UnhandledRejection

Next == Advance \/ (Done /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Advance)

TypeOK ==
  /\ phase \in {"idle", "loading", "ready", "draining", "fallback", "failed"}
  /\ backend \in {"none", "webgpu", "wasm"}
  /\ {hasExtractor, stagedExtractor, closed, lateOutputAfterTerminal,
      reenteredAfterFallback, wrongCoalesce, reachedEmbedFallback} \subseteq BOOLEAN
  /\ runningQuery \in 0..MaxMessages
  /\ latestQuery \in 0..MaxMessages
  /\ nextQueryId \in 0..MaxMessages
  /\ loadCount \in 0..MaxMessages
  /\ terminalSignals \in 0..(MaxMessages + 2)
  /\ msgsLeft \in 0..MaxMessages

SingleTerminalSignal == terminalSignals <= 1
SingleLoad == loadCount <= 1
NoEmbedAfterFallback == ~reenteredAfterFallback
NoLateOutput == ~lateOutputAfterTerminal
NewestOnly == ~wrongCoalesce
TerminalClosesCleanly == Terminal => (closed /\ ~hasExtractor /\ latestQuery = 0 /\ runningQuery = 0)
Termination == <>Done

\* Reachability witness (must be violated by positive spec to prove non-vacuity).
EmbedFallbackNotReached == ~reachedEmbedFallback
=============================================================================
