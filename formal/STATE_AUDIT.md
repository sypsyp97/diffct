# Implicit-state audit — DiffCT

Baseline: `f78a772` (`main`, 2026-11-11). The original developer checkout is unchanged. Work uses isolated TDD worktrees.

## Scope and contracts

Discovery covers the installed Python package, distributed execution, checkpoint persistence, autograd ownership, native transfer lifetimes, lazy kernel loading, seeded random generation and documentation search. Examples and documentation build processes are inspected as call-local entrypoints; this is not a claim of exhaustive numerical correctness or arbitrary concurrent-call support.

The repair cohort is runtime store failure propagation, analytical weight/output alias admission, search request cancellation and read-only CGLS callbacks. Callback checks compare logical contents, shape, dtype and advertised device. Public signatures and numerical formulas remain unchanged. Store operations can leave partial output after an exception; transactional rollback is not promised. Process-group transport failure itself is outside the recovery contract. Search keeps its existing shared newest-query policy.

## Inventory and traceability

| State owner | Retained facts and transitions | Relevant existing verification / audit conclusion |
|---|---|---|
| `pipeline._HostSlot` | Explicit `_SlotPhase` (`idle` → `reserved` → `upload_pending` / `download_pending` → `draining` → `idle` / `closed`) guarding event sync, drain execution and re-entry | `test_transfer_pipeline`, `test_transfer_retirement_lifetimes`, `test_completed_transfer_reuse`, `test_execution_state_ownership{,_gpu}` |
| `pipeline._DevicePipeline` | Explicit `_PipelinePhase` (`open` → `closing` → `closed`), captured streams, retained transfer tensors and ordered slot close/resource release | `test_cuda_sink_lifetimes`, `test_output_pipeline_overlap`, `test_execution_buffers`, `test_execution_state_ownership{,_gpu}` |
| `pipeline._TransferPipeline` | Explicit `_PipelinePhase`, lazy device-pipe ownership, idempotent `close()` and error-preserving context exit | Transfer suites, `test_execution_state_ownership{,_gpu}` |
| `chunking` | Immutable plan; live allocator fraction/cache/stream observations determine admission | `test_allocator_capacity`, `test_plan_memory_bounds`; finite admission models |
| `storage.TensorStore` | Caller tensor survives detached reads and overwrite/accumulate writes | `test_block_storage`; numerical exceptions require parent agreement |
| `storage.NpyStore` | Exclusive create → mapped access → explicit flush; mapping persists as store owner | `test_block_storage`, checkpoint tests; no explicit close API promised |
| `streaming` admission | Delegated backing traversal; writable/type/shape/autograd/internal and cross-store overlap checks | `test_block_storage`; analytical weight aliases missing from admission |
| `distribution.Partition` | Parent/subgroup ownership, balanced slices, current-metadata digest cache | `test_partition_lifecycle`, `test_spatial_partition`, `test_portable_distributed_geometry` |
| Hybrid group cache | Weak parent identity → unanimous cache reuse or ordered subgroup construction | Existing concurrency model assumes serialized calls; arbitrary simultaneous constructors remain unsupported |
| `ReferenceProjector` | Per-call snapshot/plan, bounded batch/tile accumulation, successful statistics publication | `test_reference_backend`, portable execution suites; reproduced one-rank I/O failure strands peer |
| Portable autograd | Saved call owner/mode/input geometry; adjoint and bounded VJP replay; collective participation | `test_training_transforms`, `test_portable_bounded_autograd`, distributed transform suites |
| `Projector` constructor/call owner | Detached static frames or live learnable references; override and parameterized-surface owner copies isolate outstanding graphs | `test_call_trajectory`, `test_live_trajectory_validation`, `test_surface_parameter_updates` |
| Fixed geometry cache | Device/view-slice key; stage and record readiness; hit waits and records consumer stream | `test_projector_geometry_devices`, native GPU suites; fixed constructor geometry is cloned |
| Schedule cache | Workload/budget/layout identity → pilot → selected metadata; collective selection bypasses local reuse | `test_execution_schedules`, `test_reconstruction_work_reuse` |
| Execution statistics | Per-thread caller-owned `ExecutionRecord` (`_ExecutionPhase`, weak owner reference, per-execution snapshot D2H counter) plus compatibility `last_execution_stats` view; stale/higher-order backward cannot overwrite newer calls; bound clones preserve caller owner | `test_execution_state_ownership{,_gpu}`, `ReportOwnership.tla` |
| Native autograd Functions | Saved tensor version/lifetime, dimensions and spacings; matched data adjoints; explicit geometry second-derivative rejection | `test_gradcheck`, `test_geometry_autograd`, native geometry/surface suites |
| `ParameterizedSurface` | Sampler and parameter references; invocation captures Python wrapper; execution snapshots tensors for replay | Surface snapshot, saved-budget and replay tests; nonparameter sampler configuration must remain immutable |
| Low-level analytical autograd | Private cloned geometry/isocenter; gather/transpose contexts alternate for data derivatives | `test_analytical_autograd`; not a proof of GPU floating-point behavior |
| External-stream bridge | One cached device/pointer and wrapper; public numerical callers enter matching contexts | No supported runtime failure reproduced; split global publication is a concurrency limitation, not a claimed fixed bug |
| Lazy kernel exports | Unloaded → import dispatcher → module-global publication; observers resolve real current exports | `test_lazy_native_observers` |
| CUDA exit handler | Finalizer registration order → process-exit deallocation suppression | `test_cuda_exit_deallocations`, `test_multi_gpu_exit`; physical multi-GPU execution unavailable here |
| Seeded geometry generation | Per-call private device RNG when seeded; default global RNG only when unseeded | `test_geometry_input_validation`; no newly reproduced defect |
| CGLS recurrence | `x,s,p,r,q,gamma`, norm/history/count; checkpoint and callback after iteration update | Solver and checkpoint suites; user selected read-only callback iterates; new tests reject changes before the next numerical call |
| SIRT recurrence | Iterate, cached row/column normalizers and residual; callbacks/resume force residual recomputation | `test_reconstruction_work_reuse`, `test_solver_api` |
| TV optimizer | Leaf iterate, Adam moments/step, scoped gradient graph, clamp and history; resume restores state | Solver/TV/checkpoint suites |
| Mapped CGLS workspace | Fresh directory admission → mapped states → bounded recurrence with `solver_io_phase` gating on every local read/update/norm/flush before collectives → flush/checkpoint/callback | `test_block_cgls`, `test_cgls_state_admission`, `test_solver_collective_failures`, `test_mapped_solver_io_and_checkpoint`, `MappedSolverIO.tla` |
| Checkpoint persistence | Explicit `_CheckpointPhase` / `_CheckpointAttempt` (`init` → `staging` → `stage_agree` → `publishing` → `publish_agree` → `committed` or `cleanup` → `aborted`); exclusive rank directories; attempt-created-only layered cleanup on agreed failure with cross-rank reporting of cleanup failures and leftover paths | `test_solver_checkpoint_edges`, `test_checkpoint_metadata_validation`, `test_mapped_solver_io_and_checkpoint`, `MappedSolverIO.tla` |
| Solver callback control | Exceptions and literal-False stop agree before next numerical work | `test_solver_collective_failures`; CGLS mutation rejection takes precedence over a callback returning `False`; SIRT/TV retain their existing mutation behavior |
| TV halo context | Captured peer ownership/device/face shape; forward exchange, backward opposite face gradient | `test_spatial_partition`, TV tests; NCCL-specific paths remain hardware gated |
| Analytical execution | Constructor snapshots geometry and derives angles; retained weight tensors reread per tile; bounded filter/gather then group sum | Reproduced output/projection-weight alias corrupts later tiles; numerical I/O errors also need collective agreement |
| Analytical participation | Bundled input-gradient node fixes collective order, including empty ranks | `test_analytical_distribution`, `test_analytical_autograd` |
| Search engine | Cached index promise; model off/idle/loading/ready/error; worker fallback; one pending request ID and persistent preferences | Existing browser ordering/cancellation/error suites; cross-widget cancellation reproduced |
| Search widget | Query ticket, debounce timer, keyword/semantic results, pending flag, expansion and keyboard focus | Current canceled request must settle; obsolete request must not clear newer pending state |
| Search worker | Explicit phase (`idle` / `loading` / `ready` / `draining` / `fallback` / `failed`), extractor, latest queued query, download counters and terminal close cleanup | `worker-lifecycle.spec.mjs`, `SearchWorker.tla`, existing single-load/cancellation/leak browser tests |
| Search core/build | Index vector views/BM25/page maps; build-only extractor and quantization work buffers | Pure ranking functions and build-time state; no new defect reproduced |

## Source-backed questions kept visible

1. The original CGLS live-iterate callback could invalidate retained residual and direction: a reported residual of `0.11559865798979033` differed from the actual `2.2658331394195557`. The repaired contract checks the supplied iterate's contents and advertised device; arbitrary side effects on closed-over operator objects, globals or private backing-object graphs are not sandboxed.
2. Checkpoint signatures are captured before iteration. External changes to operator geometry can make later state and the original signature disagree. Changing operator geometry during a solve is outside the read-only CGLS callback contract; this audit does not claim to detect arbitrary Python side effects.
3. `last_execution_stats` is a per-thread view and hybrid group-cache creation holds a lock, so these two no longer assume serialized calls. This does not establish that all public APIs support arbitrary concurrent use.
4. Native CUDA distributed runtime abort/recovery remains distinct from portable numerical store I/O. The portable projector path and the native kernel launches (streamed launches over NCCL only) agree rank-local numerical failures through `Partition.settle`. The failure-recovery tests concern the portable projector, the native NCCL kernel launches and analytical store paths. A single physical GPU cannot validate multi-device/NCCL lifecycle guarantees.
5. Weight/output admission compares byte addresses for visible tensor backing, including a tensor wrapping the same `NpyStore` mapping. Independent mappings of the same file can have distinct virtual addresses while sharing file bytes; tensor wrappers do not expose file provenance, and this check does not establish safety for that case. Custom store metadata must be truthful.

## Evidence

- Baseline CPU: `python -m pytest tests -q --tb=short`, WSL CPU PyTorch 2.13.0, threads limited to two: **2013 passed, 1700 skipped**, 257.45 seconds.
- Baseline physical CUDA transfer/lifetime cohort: **40 passed, 13 skipped**, 87.28 seconds, RTX 4070 SUPER. Two-device cases skipped.
- Combined CPU suite with branch instrumentation and real subprocess coverage: **2189 passed, 1701 skipped**, 786.87 seconds. This checkpoint precedes the final callback metadata guards; separate final CGLS coverage and runtime results appear below.
- Combined initial repair regressions: **121 passed** (69 alias cases and 52 store-failure/recovery cases); alias admission coverage was subsequently strengthened to **78 passing cases**.
- Native analytical host-store execution plus CGLS native callback: **7 passed** with source coverage instrumentation, 7.35 seconds. Native compilation is runtime-tested; Python coverage does not measure compiled CUDA kernel instructions.
- Browser fixture: **6 passed**. Actual `search-ui.js` and `search-core.js` execute through real DOM entrypoints with a controlled Worker and finite test index. Built Sphinx integration, model inference and arbitrary worker failure liveness are outside this fixture.
- Search source mutation: Stryker 9.6.1 generated **24** in-scope mutants; **20 assertion kills, 4 survivors**, no errors/timeouts/no-coverage, raw score **83.33%**. IDs 19–22 only change `console.error` selection; DOM/results/pending behavior is unchanged under the frozen UI contract. Raw score is retained without an adjusted percentage.
- Search coverage: `runSemantic` has **17/17 converter lines and 12/12 V8 block branches**; whole `search-ui.js` has **418/509 lines and 108/145 V8 blocks**. Converted lines include non-executable syntax; V8 blocks do not establish an exhaustive AST/condition denominator. The sixth late-model-error test is runtime evidence; the cancellation model does not add a global error state.
- The maintained TLC runner completed **77/77 expected outcomes**: the original 45 checks plus five new positive configurations, fourteen negative controls and thirteen reachability witnesses. Positive model assumptions and sensitivity/reachability verdicts remain distinct; a deliberately violated witness is not a software mutant kill.
- Combined CPU subprocess and physical GPU coverage measures the five I/O repair functions at **124/124 executable lines and 42/42 branch outcomes**: `ReferenceProjector.into` 60/60 and 14/14; `AnalyticalExecution._tile` 10/10 and 4/4; `AnalyticalExecution.into` 32/32 and 16/16; `_store_rounds` 11/11 and 4/4; `_store_phase` 11/11 and 4/4. Real Gloo child arcs include exhausted ranks. Coverage.py does not separately enumerate conditional-expression outcomes; six physical native analytical cases supply additional runtime evidence.

| Positive finite model | Bounds | Generated / distinct states | Search depth |
|---|---|---:|---:|
| `StoreFailure.uneven` | Four parent ranks, two subgroups, two rounds, one failed request then a healthy retry | 14331 / 5552 | 78 |
| `StoreFailure.empty` | Same, with an empty subgroup | 7560 / 3320 | 72 |
| `AnalyticalAlias.small` | Five semantic input kinds, three byte-footprint classes, two tiles | 93 / 78 | 6 |
| `SearchCancel.positive` | Two hosts, two nonreused tickets each, four requests | 251545 / 64613 | 19 |
| `CglsCallback.positive` | Two ranks, two iterations, absent/observer/mutator/raising callbacks | 566 / 429 | 9 |
| `ReportOwnership.positive` | One thread, two generations, bound/uninstrumented/second-order backward, weak fairness termination | 2941 / 1549 | — |
| `ReportOwnership.threads` | Two threads with `ThreadSymmetry`, two generations each, safety invariants | 35465 / 11827 | — |
| `MappedSolverIO.positive` | Two ranks, two attempts, all local I/O & checkpoint staging/publish/preexisting/cleanup-failure faults, layered cleanup & retry liveness | 1828 / 1395 | — |
| `SearchWorker.positive` | Message budget 4, duplicate loads, coalesced embeds, WebGPU load/embed fallback & fatal errors | 437 / 153 | — |

The CGLS tests cover integer/complex storage replacement, one-rank observers, equal-byte CPU-to-CUDA migration, independent nondefault groups, operators without optional distributed metadata and stores without optional device metadata. The final helper passed **62 CPU tests** with real Gloo subprocess coverage at **13/13 executable lines and 6/6 branch outcomes**, with no exclusions. A separate physical CUDA cohort passed **5 cases**, including all four device-migration paths. Both accepted CGLS callsite opt-ins and the device-comparison check have actual-source negative controls. The two disjoint-group cases are runtime evidence beyond the finite model's single two-rank group. Checks do not sandbox post-return writes or mutate-then-restore operations.

The additional store-contract cohort passed **6 CPU and 2 physical CUDA cases**: opaque tensor/mapped stores without optional device metadata, observed I/O statistics, inferred CUDA placement and two independent parent groups. Same-device GPU stores avoid unnecessary device-to-host staging. Ten protocol/statistics/ownership source controls produced thirteen intended failures. Two additional sink-placement controls produced four GPU failures after exposing a gap in the previous oracle. These protocol and parent-isolation checks supply runtime evidence; they do not enlarge the finite model bounds.

Fresh mutmut 3.5.0 execution of `callback_stop` completed **79/79 selected mutants: 74 tool-reported kills and 5 survivors**, with no timeouts, errors or pending outcomes. Three survivors only change diagnostic-message casing/decorations. Two default-argument mutations are masked by the generated trampoline: changing the real `readonly` default is caught by the existing mutable SIRT/TV tests; changing the private fingerprint block bound from 1048576 to 1048577 preserves logical row-major bytes and the numerical/content/device contract. The latter can change private fragment sizes and peak allocations, so it is not resource-equivalent. Raw outcomes are retained without an adjusted score or an assertion-only kill claim.

Fresh I/O mutation execution completed **398/398 selected mutants: 330 tool-reported kills and 68 survivors**, with no framework timeouts, errors or pending outcomes. The scope comprises `ReferenceProjector.into`, `AnalyticalExecution.into`, `AnalyticalExecution._tile` and `_store_rounds`. Its frozen test union contains 125 cases, including all 78 analytical alias cases; owner-specific selections contain 26, 99, 99 and 71 cases respectively. CPU runs cannot execute the two CUDA cases. The raw kills comprise 78 assertion outcomes, 249 source-behavior exceptions and three source-induced Gloo child aborts; these categories are not conflated with assertion-only detection or tool infrastructure failure.

Every survivor was inspected. Actual-source replay controls detect **59 non-equivalent survivors** through real public entrypoints; the other **9 preserve the scoped numerical/control contract** (four diagnostic variants, two false-to-None flags, an empty-dependency sign, a fixed two-dimensional reduction axis and a singleton local-control fast path). Diagnostic text and private execution costs are not claimed strictly equivalent. Replays remain supplemental evidence: the raw framework score stays **330/398**, without an adjusted percentage. Mutmut's decorated-function filter generates none for `_store_phase`; seven additional phase/order controls reproduce their intended failures. The `_tile` default masked by the generated trampoline has its own actual-source negative control.

The additional **14-case** oracle cohort passed **6 CPU and 8 physical CUDA cases** after integration. It covers actual mixed-store transfer accounting, empty-contributor SUM normalization, one legacy geometry snapshot per invocation, explicit-precision independence from global default dtype, automatic live-memory planning and shared plans. The four dtype variants remain normalized at SUM but change public outputs by `1.0` when only the global default dtype changes; the fixed-precision tests catch that separate coupling without inspecting private buffer types. Transfer observers forward actual tensor copies. Resource tests use synthetic memory inventory and real numerical work, store rectangles, reports and payloads; they do not measure aggregate peak allocation or impose physical memory pressure. The shared-plan case uses two Gloo processes on the same GPU, not multiple physical devices. All production files and the original frozen mutation oracle remain unchanged by these test additions.

Task-local adapters handle PyTorch spawn/statistics compatibility and bind each owner to its declared oracle. Framework timeouts derive from actual measured test durations; earlier tool-failed and partial discovery runs receive no final score credit. The final installed-wheel CI links, raw I/O mutation outcomes, survivor classifications and supplemental-control receipts are recorded in [pull request #69](https://github.com/sypsyp97/diffct/pull/69). Coverage denominators apply to the named repair functions, not the whole package.

Reproduce the committed finite checks from the repository root:

```text
python formal/tla/check.py --only models --skip-apalache --out <local-results-directory>
python -m pytest tests/test_runtime_store_failures.py tests/test_analytical_input_alias.py tests/test_cgls_readonly_callback.py -q
node docs/search/node_modules/@playwright/test/cli.js test -c docs/search/tests/runtime-cancel.config.mjs
```

No inventory, finite TLC completion or passing sample establishes that every real-world state machine is defect-free. Uncovered branches, surviving mutants and unexecuted hardware boundaries must be reported explicitly.
