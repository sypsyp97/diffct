# Protocol source bindings

These bindings target main `f3447e2` (release 2.4.4). Trace validation compares the SHA-256 of every library Python file with the checked tree.
Line references below refer to that immutable revision. The models are handwritten protocol abstractions, not generated Python semantics.

## Models and configurations

| Model and configuration | Implementation binding | Safety property and required mutation |
| --- | --- | --- |
| `BudgetAgreement.small.cfg` | `diffct/backends.py:306` computes allocator limits over compute and CUDA data devices; `:331` applies the host ceiling; `:340` agrees negated limits through `diffct/distribution.py:58`; `diffct/backends.py:423` agrees leading limits | `DeviceAgreement`: `device`; `HostAgreement`: `host`; `DeviceMinimum`: `deviceMax` restores the removed floor; `HostMinimum`: `hostMax`; `LeadingAgreement`: `localLeading` |
| `NativeAdmission.small.cfg` | `diffct/constants.py:18` checks per-axis bounds before FP32 conversion; `diffct/backends.py:95` selects the backend; `diffct/operators.py:435` handles parallel3d; `:485` checks explicit native spacing; `:610` agrees selected backend, spacing and trajectory dtypes; `:556` warns on auto fallback | `NativeRange`: `range`; `SelectionAgreement`: `selection`; `SpacingAgreement`: `spacing`; `TrajectoryAgreement`: `dtype`; `FallbackWarning`: `warning` |
| `Distributed.small.cfg`, `Distributed.large.cfg`, generated `Distributed.symmetry.cfg` | `diffct/distribution.py:83` preflights local errors and metadata; `diffct/backends.py:849` issues subgroup SUMs; `:890` preflights inputs; `:1016` and `:189` force distributed autograd/geometry participation | `BudgetAgreement`: `localBudget`; `CollectiveOrder`: generated `order`; empty/untrained participation: `skipEmpty`/`skipUntrained` deadlocks; absent numerical abort: `localError` deadlock; a local validation phase that lets user-code exceptions other than `TypeError`/`ValueError`/`RuntimeError` escape before `preflight`: `narrowCatch` deadlock (the local validation phases in `diffct/operators.py`, `diffct/backends.py` and `diffct/analytical_execution.py` catch `Exception`). `diffct/backends.py` `_NumericalFailure` and `diffct/distribution.py` `Partition.settle` implement `Abort` on the portable path and on the native kernel launches, streamed launches over NCCL only (`diffct/operators.py` `_run`, `_run_store_streamed`, `_ray_job`, `_choose_schedule`) |
| `MemoryEnvelope.small.cfg`, `MemoryEnvelope.symbolic.cfg` | `diffct/backends.py:360` and `:387` estimate work/staging; `:875` disables traversal recording; `:923` keeps one output piece; `:958` and `:1007` reduce one tile at a time; `:1049` halves geometry work limits; `:1051` retains the exempt cotangent | `DeviceBound`: `work`, `copy`, `graph`, `reduction`; `HostBound`: `host`; `OneReducedTile`: `twoTiles`; `CotangentException`: `cotangent`; `NoLeaks`: `leak` |
| `PipelineLifecycle.small.cfg` | `diffct/pipeline.py:47` waits before host drains; `:96` finishes a slot before reuse; `:113` retains upload ownership; `:152` waits before downloads; `:205` closes after success/errors; `:248` clears the per-call pipeline | `NoUnfinishedRead`: `unfinishedUpload`/`unfinishedDownload`; `NoEarlyReuse`: `reuseHost`/`releaseEarly`; `NoLeaks`: `leak`; `PoolBound`: `growPool` |
| `AutogradRouting.small.cfg` | `diffct/backends.py:56` inspects wrapped values/tangents; `:1016` selects `_PortableApply`; `:194` handles data JVP; `diffct/operators.py:77` rejects trajectory tangents before dispatch | `BoundedRecording`: `shallow`/`empty`; `PureForwardJvp`: `forceFunction`; `GeometryForwardRejected`: `geometryJvp` |
| `RecomputeOrder.small.cfg` | `diffct/backends.py:1059` reduces output replicas; `:1083` chooses a common leading limit; `:1101` visits leading pieces; `:1105` visits projection tiles then ray batches; `:1122` visits adjoint ray batches then tiles; `:1143` reduces parameter-gradient blocks | `ForwardOrder`: `rankOrder`; it constrains the complete reduction/pair sequence, not ordinary forward traversal order |
| `ThreadSafety.small.cfg` | `diffct/utils.py` `_ExecutionStats` keeps one statistics view per thread; `diffct/backends.py` `_tensor_apply` adds leading-piece counters to the caller's statistics without publishing them; `diffct/distribution.py` `_hybrid_groups` checks, creates and stores cached groups under `_HYBRID_LOCK` | `StatsIsolation`: `sharedStats`; `GroupReuse`: `unlockedCache` |
| `ReportOwnership.positive.cfg`, `ReportOwnership.threads.cfg` | `diffct/utils.py` `ExecutionRecord`, `_ExecutionPhase`, `_execution_forward`, `_execution_backward`, `_LastExecution`, `_ExecutionStats`; `diffct/operators.py` `_call_with_geometry`, `_clone_bound`, `_ProjectorAutograd`; `diffct/backends.py` `_PortableApply`, `_geometry_grad` | `NoStaleOverwrite`: `stale-backward`; `CallerIdentity`: `bound-owner`; `NoStatsOnActiveFailure`: `fail-keeps-stats`; reachability witnesses: `reach-stale-backward`, `reach-bound-backward`, `reach-second-order` |
| `MappedSolverIO.positive.cfg` | `diffct/solvers.py` `cgls_into` gated init/resume, updates, per-iteration and post-loop flushes; `diffct/_solver_state.py` `solver_io_phase`, `squared_norm`, `_CheckpointAttempt`, `_CheckpointPhase`, `_mkdir_tracked`, `_cleanup_rank_dir`, `_cleanup_parent_dirs`, `save_checkpoint`; `diffct/distribution.py` `preflight` `OSError` preservation | `NoStrandedCollective`: `ungated-io`, `unagreed-publish`; `NoLeakedAttemptDir`: `no-cleanup`; `CleanupFailureReported`: `silent-cleanup-fail`; `PreexistingPreserved`: `delete-preexisting`; reachability witnesses: `reach-mid-io-abort`, `reach-publish-retry`, `reach-preexisting-preserved`, `reach-cleanup-fail` |
| `SolverCallback.positive.cfg` | `diffct/solvers.py` `sirt` and `tv_reconstruction`: update, callback, post-callback residual recompute, history entry, then `save_checkpoint`; resume recomputes the residual of the loaded iterate | `HistoryIdeal`: `legacy-history`, `no-recompute`; `CheckpointIdeal`: `legacy-checkpoint`; `NoCheckpointOnRaise`: `legacy-raise`; `IterateIdeal` (resume equivalence): `legacy-resume`; `ProjectionBound` holds in `positive`; reachability witnesses: `reach-mutate-resume`, `reach-mutate-stop`, `reach-raise` |
| `SearchWorker.positive.cfg` | `docs/source/_static/search-worker.js` explicit lifecycle phases (`idle`, `loading`, `ready`, `draining`, `fallback`, `failed`) and terminal close cleanup | `NoEmbedAfterFallback`: `fallback-reentry`; `SingleLoad`: `duplicate-load`; reachability witness: `reach-embed-fallback` |

All small configurations check termination under weak fairness. Distributed large also checks error termination.
The generated symmetry configuration checks safety only. It does not use symmetry to claim liveness.
Apalache checks eight transitions of the same inventory with larger integer costs; its graph mutation must violate `DeviceBound`.
The memory inventory assumes sound admission and exact costs. It does not derive those assumptions from `_work_model`.
Its three-buffer cotangent exception is a separate permitted inventory, not evidence of a measured physical peak.
The portable path and the native kernel launches (streamed launches over NCCL only) supply the distributed abort action. Calls are not serialized between threads.

## Trace bindings

| Observation | Real call or state | Checked constraint |
| --- | --- | --- |
| `collective_enter` / `collective_exit` | Wrapped `torch.distributed.all_reduce`, `all_gather`, `broadcast`; includes control and subgroup data calls | `CollectiveAgreement`, `CompletionCounts`, `CollectivesFinished`; a changed real signature must fail |
| `group_create` | Wrapped `new_group` from `diffct/distribution.py:18`; a second Projector uses the same live parent | `GroupReuse`; repeated creation mutation must fail |
| `plan_agreement`, `budget_result`, `budget_observation` | Real `_work_budget`, `_agreed_limit`, `_work_chunks`, `_intervals` and traversal under saved-tensor hooks | `PlanAgreement`, `BudgetMinimum`, `BudgetBound`; local limits and hardware observations are explicitly injected |
| `route` | Actual `_PortableApply.forward` entries around public project/backproject, backward, no-grad, JVP and vmap calls | `BoundedRoute`, `PureForwardRoute`, `GeometryRejected`; one malformed observation per property |
| `selection_observation`, `fallback_warning`, `request_rejection` | Actual auto constructors at pitch boundaries; explicit native rejection; rank layout mismatch; a warmed per-call trajectory dtype mismatch | `NativeSelection`, `FallbackWarning`, `AdmissionRejected`; wrong selection, missing warning and accepted rejection mutations |
| `call_begin`, `call_end`, `call_error`, `runtime_timeout` | Public calls and direct geometry replays; numerical OOM injection keeps the failed rank alive | `CallsFinished`, `NoMixedOutcomes`, `NoRuntimeTimeout`, `NoUnexpectedCrash`; one malformed observation per property |
| `host_read`, `host_reuse`, `pool_close` | `_HostSlot.finish`, `_DevicePipeline.slot`, `_DevicePipeline.close`; scalar/per-axis native stores and a store-write exception | `NoUnfinishedRead`, `NoLeaks`; unfinished read and retained-pool mutations |
| `geometry_begin`, `chunk_plan`, `leading_plan`, `pair_begin`, `geometry_reduce` | Real `_geometry_grad`, `_work_chunks`, `_leading_pieces`, `_intervals` and `_reduce` | `RecomputeTrace` constrains the same `RecomputeOrder.Step`; rectangles/pieces are independently enumerated; swap and truncation mutations must fail |

Every invariant in `ObservedProtocol` and `TraceValidation` has a named malformed execution in `guard_mutations`.
Successful traces must also contain the observation kinds required for their scenario; an empty manifest cannot pass.
Required fields must be present. Defaults apply only to fields that the event does not use.
Every geometry call is parsed. A prior TLC result is reused only for identical domain constants and the complete mapped event sequence.
`RecomputeTrace.ObservedLength` has a truncation mutation. Pair/reduction reordering blocks `TraceStep` and must produce a TLC deadlock.
The collector preserves failed collective entries, actual worker exit codes and parent-observed watchdog termination.

## Boundaries

The numerical-failure and shared-statistics counterexamples are no longer expected implementation failures.
The budget-floor and retained-forward-graph failures from the pre-merge branches are removed from the expected failures.
Local constructor exceptions before `Partition` exists have no modeled all-rank termination guarantee.
On the portable path, a rank-local exception in the numerical stage reaches every rank of the call through `Partition.settle`.
On the native path, the same holds for exceptions of the kernel launches (`Projector._project_raw`/`_backproject_raw`,
schedule pilots, and `_project_into`/`_backproject_into` over NCCL). Native traces do not cover this binding.
Exceptions between admission and the numerical stage, failed collectives, native pipeline buffer allocations and native
geometry-gradient launches have no such guarantee.
Hardware snapshots and flight-recorder files support inspection of the collected execution; TLC does not classify every allocation or validate derivative values.
