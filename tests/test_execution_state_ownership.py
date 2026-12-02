"""Caller-owned execution reports and bounded transfer lifecycles."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import gc
import math
from queue import Queue
import random
import threading
import weakref

import pytest
import torch

from diffct import NpyStore, ParameterizedSurface, Projector, TensorStore, backends
import diffct.pipeline as pipeline


OPERATIONS = {"project": "backproject", "backproject": "project"}
BOUND_KINDS = ("override", "learnable", "surface")
WAIT_SECONDS = 60
PIXEL_TILT = 0.4
CHORD = math.hypot(1, PIXEL_TILT / 4)
BLOCK = (slice(0, 1), slice(0, 1))


def _frames(*, tilt=PIXEL_TILT, views=1):
    return tuple(torch.tensor([point] * views, dtype=torch.float64)
                 for point in ((-2., 0.), (2., tilt), (0., 1.)))


def _projector(kind="fixed", *, geometry_grad=False, backend="torch", views=1, on_sample=None, **options):
    frames = _frames(tilt=0 if kind == "surface" else PIXEL_TILT, views=views)
    parameter = None
    call_options = {}
    if kind == "override":
        frames = _frames(tilt=0, views=views)
        override = _frames(views=views)
        parameter = override[1].requires_grad_(geometry_grad)
        call_options["trajectory"] = override
    elif kind == "learnable":
        parameter = frames[1].requires_grad_()
    elif kind == "surface":
        parameter = torch.tensor(PIXEL_TILT, dtype=torch.float64, requires_grad=geometry_grad)

        def offsets(u, v, ids, shift):
            if on_sample is not None:
                on_sample()
            return torch.stack((u + shift, v, torch.zeros_like(u)), dim=-1)

        options["detector_surface"] = ParameterizedSurface(offsets, (parameter,))
    result = Projector(frames, (1, 1), (1,), beam="fan", backend=backend,
                       precision="float64" if backend == "torch" else "fast", **options)
    if kind == "learnable" and not geometry_grad:
        parameter.requires_grad_(False)
    return result, call_options, parameter


def _value(seed, *, grad=False, dtype=torch.float64, device="cpu"):
    return torch.full((1, 1), float(seed), dtype=dtype, device=device, requires_grad=grad)


def _stable(stats):
    assert isinstance(stats, dict)
    return deepcopy({key: value for key, value in stats.items() if key != "elapsed_seconds"})


def _expected_portable(operation, *, schedule="views", pairs=1, store=False):
    return dict(operation=operation, backend="torch", precision="float64", dtype="torch.float64",
                schedule=schedule, chunk_shape=(1, 1), view_chunk_size=1, detector_chunk_shape=(1,),
                devices=["cpu"], ray_tile_pairs=pairs, store_reads=int(store), store_writes=int(store),
                read_bytes=8 * store, write_bytes=8 * store, h2d_bytes=0, d2h_bytes=0, p2p_bytes=0,
                collective_calls=0, collective_bytes=0)


def _forward_record(projector, generation, operation, *, instrumented=True):
    record = projector.last_execution
    assert type(record.generation) is int and record.generation == generation
    assert record.owner is projector
    assert record.phase == "forward_succeeded"
    assert record.backward_stats is None
    assert record.latest_stats is record.forward_stats is projector.last_execution_stats
    if instrumented:
        assert record.forward_stats["operation"] == operation
    else:
        assert record.forward_stats is None
    return record


class _InjectedError(RuntimeError):
    pass


def _backward_with_sparse_cotangent(output):
    # The shape and dtype match the output, so autograd calls the operator.
    # Its adjoint and geometry VJP need dense block access.
    cotangent = torch.ones_like(output).to_sparse()
    with pytest.raises(RuntimeError, match="(?i)sparse"):
        output.backward(cotangent)


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("kind,gradients", [("fixed", "data")] + [
    (kind, gradients) for kind in BOUND_KINDS for gradients in ("data", "geometry")
])
@pytest.mark.parametrize("fails", (False, True), ids=("succeeds", "fails"))
def test_stale_backward_cannot_change_newer_forward(operation, kind, gradients, fails):
    data_grad = gradients == "data"
    projector, options, parameter = _projector(kind, geometry_grad=not data_grad)
    call = getattr(projector, operation)
    earlier_input = _value(2, grad=data_grad)
    old = call(earlier_input, **options)
    # Defer requiring the new API until both graphs have run. The old view
    # alone exposes the overwrite for the fixed-geometry regression.
    first = getattr(projector, "last_execution", None)
    first_stats = projector.last_execution_stats
    new = call(_value(5, grad=data_grad), **options)
    second = getattr(projector, "last_execution", None)
    second_stats = projector.last_execution_stats
    expected_stats = deepcopy(second_stats)
    assert not torch.equal(old, new)

    if fails:
        _backward_with_sparse_cotangent(old)
    else:
        old.sum().backward()
        leaf = earlier_input if data_grad else parameter
        assert leaf.grad is not None and leaf.grad.abs().max().item() > 0

    assert projector.last_execution_stats is second_stats
    assert second_stats == expected_stats
    assert _forward_record(projector, 2, operation) is second
    assert first.generation == 1 and first.owner is projector
    assert first.forward_stats is first_stats and first_stats is not second_stats
    assert first.latest_stats is first.backward_stats
    if fails:
        assert first.phase == "backward_failed"
        assert first.backward_stats is None
    else:
        assert first.phase == "backward_succeeded"
        expected = OPERATIONS[operation] if data_grad else "geometry_vjp"
        assert first.backward_stats["operation"] == expected


@pytest.mark.parametrize("operation", OPERATIONS)
def test_higher_order_data_backward_inherits_the_older_generation(operation):
    projector, _, _ = _projector()
    call = getattr(projector, operation)
    value = _value(2, grad=True)
    first_output = call(value)
    first = _forward_record(projector, 1, operation)
    # An independent cotangent makes the second backward traverse the adjoint
    # graph without also replaying the backward of first_output.
    cotangent = _value(3, grad=True)
    first_gradient, = torch.autograd.grad(first_output, value, cotangent, create_graph=True)
    assert projector.last_execution is first and first.phase == "backward_succeeded"
    first_backward_stats = first.backward_stats
    assert first_backward_stats is first.latest_stats is projector.last_execution_stats
    assert first_backward_stats["operation"] == OPERATIONS[operation]
    expected_first_backward = deepcopy(first_backward_stats)

    second_output = projector.project(_value(5, grad=True))
    second = _forward_record(projector, 2, "project")
    second_stats = second.forward_stats
    expected_stats = deepcopy(second_stats)
    assert expected_stats["elapsed_seconds"] >= 0

    first_gradient.sum().backward()

    torch.testing.assert_close(cotangent.grad, _value(CHORD), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(second_output, _value(5 * CHORD), rtol=1e-12, atol=1e-12)
    assert projector.last_execution_stats is second_stats
    assert second.forward_stats is second_stats and second_stats == expected_stats
    assert _forward_record(projector, 2, "project") is second
    assert first.generation == 1 and first.phase == "backward_succeeded"
    assert first.owner is projector and first.latest_stats is first.backward_stats
    assert first.backward_stats is not first_backward_stats
    assert first.backward_stats["operation"] == operation
    assert first_backward_stats == expected_first_backward
    call(_value(7))
    _forward_record(projector, 3, operation)


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("kind", BOUND_KINDS)
@pytest.mark.parametrize("gradients", ("data", "geometry", "both"))
def test_bound_forward_and_backward_report_on_the_caller(operation, kind, gradients):
    data_grad = gradients in ("data", "both")
    geometry_grad = gradients in ("geometry", "both")
    projector, options, parameter = _projector(kind, geometry_grad=geometry_grad)
    value = _value(3, grad=data_grad)
    output = getattr(projector, operation)(value, **options)
    plain, _, _ = _projector()
    assert torch.equal(output, getattr(plain, operation)(value.detach()))
    assert _stable(projector.last_execution_stats) == _stable(plain.last_execution_stats)
    record = _forward_record(projector, 1, operation)
    forward_stats = record.forward_stats

    output.sum().backward(retain_graph=True)

    assert projector.last_execution is record and record.owner is projector
    assert record.phase == "backward_succeeded"
    assert record.forward_stats is forward_stats
    assert projector.last_execution_stats is record.latest_stats is record.backward_stats
    backward_operation = record.backward_stats["operation"]
    if data_grad:
        torch.testing.assert_close(value.grad, _value(CHORD), rtol=1e-12, atol=1e-12)
    else:
        assert value.grad is None
    if geometry_grad:
        slope = (parameter.grad if kind == "surface" else parameter.grad[0, 1]).item()
        assert slope == pytest.approx(3 * PIXEL_TILT / (16 * CHORD), rel=1e-12, abs=1e-12)
    if gradients == "data":
        assert backward_operation == OPERATIONS[operation]
    elif gradients == "geometry":
        assert backward_operation == "geometry_vjp"
        assert record.backward_stats["ray_tile_pairs"] > 0
        assert 0.0 <= record.backward_stats["elapsed_seconds"] < 60.0
    else:
        assert backward_operation in (OPERATIONS[operation], "geometry_vjp")

    _backward_with_sparse_cotangent(output)
    assert projector.last_execution is record and record.owner is projector
    assert record.phase == "backward_failed" and record.forward_stats is forward_stats
    assert record.backward_stats is record.latest_stats is projector.last_execution_stats is None


def test_running_and_terminal_phases_clear_only_the_report_for_that_stage():
    expected = None
    observed = []
    fail = False

    def observe():
        # The constructor can sample before any execution exists.
        if expected is None:
            return
        record = projector.last_execution
        observed.append(record)
        assert record.phase == expected
        assert record.backward_stats is record.latest_stats is projector.last_execution_stats is None
        if expected == "forward_running":
            assert record.forward_stats is None
        else:
            assert record.forward_stats is forward_stats
        if fail:
            raise _InjectedError("observed failure during execution")

    projector, _, _ = _projector("surface", on_sample=observe)
    assert projector.last_execution_stats is projector.last_execution is None
    expected = "forward_running"
    output = projector.project(_value(2, grad=True))
    record = _forward_record(projector, 1, "project")
    assert observed and all(item is record for item in observed)
    forward_stats = record.forward_stats
    assert _stable(forward_stats) == _expected_portable("project")
    assert forward_stats["elapsed_seconds"] >= 0

    expected = "backward_running"
    observed.clear()
    output.sum().backward(retain_graph=True)
    assert observed and all(item is record for item in observed)
    assert record.phase == "backward_succeeded"
    assert record.backward_stats is record.latest_stats is projector.last_execution_stats
    assert _stable(record.backward_stats) == _expected_portable("backproject")
    assert record.backward_stats["elapsed_seconds"] >= 0

    observed.clear()
    fail = True
    with pytest.raises(_InjectedError, match="observed failure"):
        output.sum().backward()
    assert observed and all(item is record for item in observed)
    assert record.phase == "backward_failed" and record.forward_stats is forward_stats
    assert record.backward_stats is record.latest_stats is projector.last_execution_stats is None

    observed.clear()
    expected = "forward_running"
    with pytest.raises(_InjectedError, match="observed failure"):
        projector.project(_value(3))
    failed = projector.last_execution
    assert observed and all(item is failed for item in observed)
    assert failed.owner is projector and failed.generation == 2 and failed.phase == "forward_failed"
    assert failed.forward_stats is failed.backward_stats is failed.latest_stats is None
    assert projector.last_execution_stats is None


@pytest.mark.parametrize("operation", OPERATIONS)
def test_top_level_alias_and_into_each_allocate_one_generation(operation, tmp_path):
    projector, _, _ = _projector()
    first_output = projector(_value(2))
    first = _forward_record(projector, 1, "project")
    assert torch.equal(first_output, projector.project(_value(2)))
    second = _forward_record(projector, 2, "project")
    assert first is not second

    source = TensorStore(_value(5))
    path = tmp_path / "output.npy"
    sink = NpyStore.create(path, (1, 1), dtype=torch.float64)
    call = getattr(projector, f"{operation}_into")
    assert call(source, sink) is sink
    third = _forward_record(projector, 3, operation)
    schedule = "views" if operation == "project" else "spatial"
    assert _stable(third.forward_stats) == _expected_portable(operation, schedule=schedule, store=True)
    stored = NpyStore(path, mode="r").read(BLOCK)
    torch.testing.assert_close(stored, _value(5 * CHORD), rtol=1e-12, atol=1e-12)

    with pytest.raises(PermissionError, match="read-only"):
        call(TensorStore(_value(7)), NpyStore(path, mode="r"))
    failure = projector.last_execution
    assert failure.owner is projector and failure.generation == 4 and failure.phase == "forward_failed"
    assert failure.forward_stats is failure.backward_stats is failure.latest_stats is None
    assert projector.last_execution_stats is None
    assert torch.equal(NpyStore(path, mode="r").read(BLOCK), stored)
    assert third.phase == "forward_succeeded" and third.latest_stats is third.forward_stats


def test_execution_handle_is_read_only_and_does_not_keep_owner_or_graph_alive():
    projector, _, _ = _projector()
    value = _value(2, grad=True)
    output = projector(value)
    old = _forward_record(projector, 1, "project")
    output.sum().backward(retain_graph=True)
    projector.project(_value(3))
    latest = _forward_record(projector, 2, "project")
    for property_name in ("generation", "owner", "phase", "forward_stats", "backward_stats", "latest_stats"):
        with pytest.raises(AttributeError):
            setattr(old, property_name, None)

    references = (weakref.ref(projector), weakref.ref(value), weakref.ref(output))
    del projector, value, output
    gc.collect()

    assert all(reference() is None for reference in references)
    assert old.owner is latest.owner is None
    assert old.generation == 1 and old.phase == "backward_succeeded"
    assert latest.generation == 2 and latest.phase == "forward_succeeded"


@pytest.mark.parametrize("operation", OPERATIONS)
def test_warm_and_fresh_projectors_match_after_backward_out_of_order_and_failure(operation):
    warm, _, _ = _projector()
    fresh, _, _ = _projector()
    apply = getattr(warm, operation)
    other = getattr(fresh, operation)
    apply(_value(2, grad=True)).sum().backward()
    old = apply(_value(3, grad=True))
    latest = apply(_value(5, grad=True))
    old.sum().backward()
    assert torch.equal(latest, other(_value(5)))
    assert _stable(warm.last_execution_stats) == _stable(fresh.last_execution_stats)

    # Fail before traversal, after a previous report is already available.
    with pytest.raises(ValueError, match="trailing shape"):
        apply(torch.empty((), dtype=torch.float64))
    assert warm.last_execution_stats is None
    assert warm.last_execution.phase == "forward_failed" and warm.last_execution.generation == 4
    assert torch.equal(apply(_value(7)), other(_value(7)))
    assert _stable(warm.last_execution_stats) == _stable(fresh.last_execution_stats)
    _forward_record(warm, 5, operation)
    _forward_record(fresh, 2, operation)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_portable_leading_pieces_share_one_forward_and_backward_generation(operation, monkeypatch):
    monkeypatch.setattr(backends, "_REFERENCE_WORK_BYTES", 1)
    projector, _, _ = _projector()
    value = torch.stack([_value(seed) for seed in (2, 3, 5)]).requires_grad_()
    output = getattr(projector, operation)(value)
    record = _forward_record(projector, 1, operation)
    assert _stable(record.forward_stats) == _expected_portable(operation, pairs=3)
    torch.testing.assert_close(output, value * CHORD, rtol=1e-12, atol=1e-12)
    output.sum().backward()
    assert projector.last_execution is record and record.phase == "backward_succeeded"
    schedule = "spatial" if operation == "backproject" else "views"
    assert _stable(record.backward_stats) == _expected_portable(OPERATIONS[operation], schedule=schedule, pairs=3)
    assert record.backward_stats is projector.last_execution_stats
    torch.testing.assert_close(value.grad, torch.full_like(value, CHORD), rtol=1e-12, atol=1e-12)
    getattr(projector, operation)(_value(7))
    _forward_record(projector, 2, operation)


def _run_workers(*workers):
    errors = Queue()

    def run(worker):
        try:
            worker()
        except BaseException as error:
            errors.put(error)

    threads = [threading.Thread(target=run, args=(worker,), daemon=True) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=WAIT_SECONDS + 5)
    caught = []
    while not errors.empty():
        caught.append(errors.get_nowait())
    for error in caught:
        if not isinstance(error, threading.BrokenBarrierError):
            raise error
    assert not any(thread.is_alive() for thread in threads), "execution worker timed out"
    assert not caught, caught


def test_direct_stats_assignment_is_local_to_the_projector_and_thread():
    projector, _, _ = _projector()
    other, _, _ = _projector()
    marker = {"source": "main"}
    other_marker = {"source": "other"}
    worker_marker = {"source": "worker"}
    worker_ready = threading.Event()
    main_reset = threading.Event()
    assert projector.last_execution_stats is other.last_execution_stats is None

    projector.last_execution_stats = marker
    assert projector.last_execution_stats is marker
    assert other.last_execution_stats is None
    other.last_execution_stats = other_marker

    def worker():
        try:
            assert projector.last_execution_stats is other.last_execution_stats is None
            projector.last_execution_stats = worker_marker
            assert projector.last_execution_stats is worker_marker
            assert other.last_execution_stats is None
        finally:
            worker_ready.set()

        assert main_reset.wait(timeout=WAIT_SECONDS), "main thread did not reset its stats"
        assert projector.last_execution_stats is worker_marker

    with ThreadPoolExecutor(max_workers=1) as executor:
        completed = executor.submit(worker)
        try:
            assert worker_ready.wait(timeout=WAIT_SECONDS), "worker did not prepare its stats"
            assert projector.last_execution_stats is marker
            assert other.last_execution_stats is other_marker
            projector.last_execution_stats = None
            assert projector.last_execution_stats is None
            assert other.last_execution_stats is other_marker
        finally:
            main_reset.set()
        completed.result(timeout=WAIT_SECONDS)


def test_direct_stats_assignment_on_another_projector_preserves_active_forward():
    other, _, _ = _projector()
    other_marker = {"source": "other"}
    observed = []
    first = None

    def assign_other_stats():
        if first is None:
            return
        record = first.last_execution
        assert record.owner is first and record.phase == "forward_running"
        other.last_execution_stats = other_marker
        assert other.last_execution_stats is other_marker
        assert first.last_execution is record and record.phase == "forward_running"
        assert record.forward_stats is record.backward_stats is record.latest_stats is None
        assert first.last_execution_stats is None
        observed.append(record)

    first, _, _ = _projector("surface", on_sample=assign_other_stats)
    first.project(_value(2))

    record = _forward_record(first, 1, "project")
    assert observed and all(item is record for item in observed)
    assert _stable(first.last_execution_stats) == _expected_portable("project")
    assert other.last_execution_stats is other_marker


def test_threads_keep_separate_generations_and_publish_backward_to_forward_thread():
    projector, _, _ = _projector()
    barrier = threading.Barrier(2, timeout=WAIT_SECONDS)
    graphs = [{}, {}]
    main = projector.project(_value(11))
    main_record = getattr(projector, "last_execution", None)
    main_stats = projector.last_execution_stats

    def worker(index):
        try:
            operation = tuple(OPERATIONS)[index]
            latest_operation = OPERATIONS[operation]
            assert projector.last_execution is projector.last_execution_stats is None
            old_input = _value(2 + index, grad=True)
            old = getattr(projector, operation)(old_input)
            first = _forward_record(projector, 1, operation)
            graphs[index]["old"] = old
            barrier.wait()
            new_input = _value(5 + index, grad=True)
            new = getattr(projector, latest_operation)(new_input)
            second = _forward_record(projector, 2, latest_operation)
            second_stats = second.forward_stats
            graphs[index]["new"] = new
            barrier.wait()

            other = graphs[1 - index]
            other["old"].sum().backward()
            barrier.wait()
            assert first.phase == "backward_succeeded"
            assert first.backward_stats["operation"] == latest_operation
            assert _forward_record(projector, 2, latest_operation) is second
            assert projector.last_execution_stats is second_stats
            torch.testing.assert_close(old_input.grad, _value(CHORD), rtol=1e-12, atol=1e-12)
            barrier.wait()

            other["new"].sum().backward()
            barrier.wait()
            assert projector.last_execution is second and second.phase == "backward_succeeded"
            assert second.forward_stats is second_stats
            assert second.latest_stats is second.backward_stats is projector.last_execution_stats
            assert second.backward_stats["operation"] == operation
            torch.testing.assert_close(new_input.grad, _value(CHORD), rtol=1e-12, atol=1e-12)
        except BaseException:
            barrier.abort()
            raise

    _run_workers(lambda: worker(0), lambda: worker(1))
    assert _forward_record(projector, 1, "project") is main_record
    assert projector.last_execution_stats is main_stats
    torch.testing.assert_close(main, _value(11 * CHORD), rtol=1e-12, atol=1e-12)


@dataclass
class _ExpectedReport:
    generation: int
    phase: str
    forward: dict | None
    backward: dict | str | None = None


def _assert_model_reports(histories):
    for owner, reports in histories.items():
        if not reports:
            assert owner.last_execution is owner.last_execution_stats is None
            continue
        assert owner.last_execution is reports[-1][1]
        for expected, actual in reports:
            assert type(actual.generation) is int and actual.generation == expected.generation
            assert actual.owner is owner and actual.phase == expected.phase
            for predicted, observed in ((expected.forward, actual.forward_stats),
                                        (expected.backward, actual.backward_stats)):
                if predicted is None:
                    assert observed is None
                elif isinstance(predicted, str):
                    assert isinstance(observed, dict) and observed["operation"] == predicted
                else:
                    assert _stable(observed) == predicted and observed["elapsed_seconds"] >= 0
            latest = actual.backward_stats if expected.phase.startswith("backward") else actual.forward_stats
            assert actual.latest_stats is latest
        assert owner.last_execution_stats is reports[-1][1].latest_stats


def _state_machine_steps(rng):
    operations = tuple(OPERATIONS)
    old_operations = rng.sample(operations, len(operations))
    earlier = [("forward", operation, False, graph) for graph, operation in enumerate(old_operations)]
    newer = [("forward", rng.choice(operations), fails, None) for fails in (True, False)]
    rng.shuffle(newer)
    backward_failures = [True, False]
    rng.shuffle(backward_failures)
    backwards = [("backward", operation, fails, graph)
                 for graph, (operation, fails) in enumerate(zip(old_operations, backward_failures))]
    # Each graph is stale before either backward runs, and the graphs run in reverse order.
    return earlier + newer + backwards[::-1]


def test_execution_reports_follow_state_machine():
    seed = 891341
    rng = random.Random(seed)
    sequence_count, step_count = 10, 24
    kinds = ("fixed", *BOUND_KINDS)
    for sequence in range(sequence_count):
        trace = []
        try:
            fixed, _, _ = _projector()
            surface, _, _ = _projector("surface", geometry_grad=True)
            learnable, _, _ = _projector("learnable", geometry_grad=True)
            owners = dict(fixed=fixed, override=fixed, surface=surface, learnable=learnable)
            histories = {owner: [] for owner in owners.values()}
            remaining = {kind: _state_machine_steps(rng) for kind in kinds}
            graphs = {}
            _assert_model_reports(histories)
            for step in range(step_count):
                kind = rng.choice([kind for kind in kinds if remaining[kind]])
                action, operation, fails, graph = remaining[kind].pop(0)
                trace.append((kind, action, operation, "fails" if fails else "succeeds", graph))
                owner = owners[kind]
                if action == "forward":
                    options = {}
                    if kind == "override":
                        frames = _frames(tilt=PIXEL_TILT + (step + 1) / 100)
                        frames[1].requires_grad_()
                        options["trajectory"] = frames
                    apply = getattr(owner, operation)
                    generation = len(histories[owner]) + 1
                    if fails:
                        with pytest.raises(ValueError, match="trailing shape"):
                            apply(torch.empty((), dtype=torch.float64), **options)
                        report = _ExpectedReport(generation, "forward_failed", None)
                    else:
                        output = apply(_value(step + 1, grad=kind == "fixed"), **options)
                        report = _ExpectedReport(generation, "forward_succeeded", _expected_portable(operation))
                        if graph is not None:
                            graphs[kind, graph] = output, report
                    histories[owner].append((report, owner.last_execution))
                else:
                    output, report = graphs.pop((kind, graph))
                    assert report.generation < len(histories[owner])
                    if fails:
                        _backward_with_sparse_cotangent(output)
                        report.phase = "backward_failed"
                    else:
                        output.sum().backward()
                        report.phase = "backward_succeeded"
                        if kind == "fixed":
                            schedule = "spatial" if operation == "backproject" else "views"
                            report.backward = _expected_portable(OPERATIONS[operation], schedule=schedule)
                        else:
                            report.backward = "geometry_vjp"
                _assert_model_reports(histories)
            assert not graphs and all(not steps for steps in remaining.values())
        except (Exception, pytest.fail.Exception):
            print(f"seed={seed}, sequence={sequence}, operation trace={trace!r}")
            raise


def _slot_phase(slot, phase):
    assert isinstance(slot.phase, pipeline._SlotPhase)
    assert slot.phase.value == phase


def _pipeline_phase(pipe, phase):
    assert isinstance(pipe.phase, pipeline._PipelinePhase)
    assert pipe.phase.value == phase


def _reject_phase(target, action, phase, *args, name_action=False):
    with pytest.raises(RuntimeError) as error:
        getattr(target, action)(*args)
    message = str(error.value).lower().replace("-", "_").replace(" ", "_")
    assert phase in message
    if name_action:
        assert action in message


class _Event:
    def __init__(self):
        self.synchronizations = 0
        self.stream = None

    def synchronize(self):
        self.synchronizations += 1

    def query(self):
        return bool(self.synchronizations)

    def record(self, stream):
        self.stream = stream


class _Stream:
    def __init__(self, *, device):
        self.device = device
        self.synchronizations = 0

    def synchronize(self):
        self.synchronizations += 1

    def wait_stream(self, stream):
        pass


@pytest.fixture
def cpu_pipeline(monkeypatch):
    # Replace allocation and completion only. The real lifecycle methods run.
    empty = torch.empty

    def pageable(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    markers = []

    def event():
        marker = _Event()
        markers.append(marker)
        return marker

    monkeypatch.setattr(pipeline.torch, "empty", pageable)
    monkeypatch.setattr(pipeline.torch.cuda, "current_stream", lambda device: _Stream(device=device))
    monkeypatch.setattr(pipeline.torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(pipeline.torch.cuda, "Event", event)
    return markers


def test_host_slot_reserves_uploads_drains_and_rejects_illegal_transitions(cpu_pipeline):
    slot = pipeline._HostSlot(3)
    upload, download = _Event(), _Event()
    calls = []

    def drain():
        calls.append("drain")
        _slot_phase(slot, "draining")
        assert download.synchronizations == 1 and slot.event is slot.drain is None
        _reject_phase(slot, "finish", "draining", name_action=True)
        _reject_phase(slot, "reserve", "draining", name_action=True)
        _reject_phase(slot, "mark_upload", "draining", upload, name_action=True)
        _reject_phase(slot, "mark_download", "draining", download, name_action=True)
        _reject_phase(slot, "set_drain", "draining", drain, name_action=True)

    _slot_phase(slot, "idle")
    assert slot.event is slot.drain is None
    slot.finish()
    _reject_phase(slot, "mark_upload", "idle", upload, name_action=True)
    _reject_phase(slot, "mark_download", "idle", download, name_action=True)
    _reject_phase(slot, "set_drain", "idle", drain, name_action=True)

    slot.reserve()
    _slot_phase(slot, "reserved")
    _reject_phase(slot, "reserve", "reserved", name_action=True)
    _reject_phase(slot, "set_drain", "reserved", drain, name_action=True)
    _reject_phase(slot, "mark_upload", "reserved", None, name_action=True)
    _reject_phase(slot, "mark_download", "reserved", None, name_action=True)
    slot.finish()
    _slot_phase(slot, "idle")
    assert slot.event is slot.drain is None

    slot.reserve()
    slot.mark_upload(upload)
    _slot_phase(slot, "upload_pending")
    assert slot.event is upload and slot.drain is None
    _reject_phase(slot, "mark_upload", "upload_pending", upload, name_action=True)
    _reject_phase(slot, "mark_download", "upload_pending", download, name_action=True)
    _reject_phase(slot, "set_drain", "upload_pending", drain, name_action=True)
    assert upload.synchronizations == 0
    slot.reserve()
    _slot_phase(slot, "reserved")
    assert upload.synchronizations == 1 and slot.event is slot.drain is None

    slot.mark_download(download)
    _slot_phase(slot, "download_pending")
    assert slot.event is download and slot.drain is None
    slot.set_drain(drain)
    assert slot.drain is drain
    _reject_phase(slot, "set_drain", "download_pending", drain, name_action=True)
    _reject_phase(slot, "mark_download", "download_pending", download, name_action=True)
    _reject_phase(slot, "mark_upload", "download_pending", upload, name_action=True)
    assert download.synchronizations == 0 and not calls
    slot.reserve()
    _slot_phase(slot, "reserved")
    assert slot.event is slot.drain is None and calls == ["drain"]

    slot.close()
    slot.finish()
    slot.close()
    _slot_phase(slot, "closed")
    assert slot.event is slot.drain is None and calls == ["drain"]
    _reject_phase(slot, "reserve", "closed", name_action=True)
    _reject_phase(slot, "mark_upload", "closed", upload, name_action=True)
    _reject_phase(slot, "mark_download", "closed", download, name_action=True)
    _reject_phase(slot, "set_drain", "closed", drain, name_action=True)


@pytest.mark.parametrize("action, final_phase", (("finish", "idle"), ("close", "closed")))
def test_host_slot_clears_failed_drain_exactly_once(cpu_pipeline, action, final_phase):
    slot = pipeline._HostSlot(3)
    event = _Event()
    failure = _InjectedError("host drain failed")
    calls = []

    def drain():
        calls.append("drain")
        _slot_phase(slot, "draining")
        assert event.synchronizations == 1
        assert slot.event is slot.drain is None
        raise failure

    slot.reserve()
    slot.mark_download(event, drain=drain)
    assert slot.event is event and slot.drain is drain
    with pytest.raises(_InjectedError) as error:
        getattr(slot, action)()
    assert error.value is failure
    _slot_phase(slot, final_phase)
    assert slot.event is slot.drain is None

    slot.finish()
    slot.close()
    slot.close()
    _slot_phase(slot, "closed")
    assert calls == ["drain"] and event.synchronizations == 1


def _closed_device_methods(pipe, phase):
    for action, args in (
        ("empty", ((1,),)), ("reclaim_output", ()), ("slot", ()),
        ("upload_tensor", (None, None)), ("upload_store", (None, (), None)),
        ("drain_tensor", (None, None, None, ())), ("retain", (None, None, None)),
    ):
        _reject_phase(pipe, action, phase, *args)


def test_device_close_drains_in_reservation_order_and_cleans_up_after_first_error(cpu_pipeline):
    device = torch.device("cuda:0")
    pipe = pipeline._DevicePipeline(device, 3, {})
    _pipeline_phase(pipe, "open")
    order = []
    failures = [_InjectedError("first reserved drain failed"), _InjectedError("second reserved drain failed")]

    def record_drain(index, event):
        def drain():
            _pipeline_phase(pipe, "closing")
            _closed_device_methods(pipe, "closing")
            assert event.synchronizations == 1
            order.append(index)
            raise failures[index]
        return drain

    original = pipe.slot()
    _slot_phase(original, "reserved")
    upload, first, second = _Event(), _Event(), _Event()
    original.mark_upload(upload)
    first_slot = pipe.slot()
    _slot_phase(first_slot, "reserved")
    first_slot.mark_download(first, drain=record_drain(0, first))
    second_slot = pipe.slot()
    assert second_slot is original and upload.synchronizations == 1
    _slot_phase(second_slot, "reserved")
    second_slot.mark_download(second, drain=record_drain(1, second))
    retained = _Event()
    pipe.retain(retained, object(), object())
    pipe.outputs.append(retained)
    foreign, caller = _Stream(device=device), _Stream(device=device)
    pipe.output_streams[device] = (foreign, caller)

    with pytest.raises(_InjectedError) as error:
        pipe.close()
    assert error.value is failures[0] and order == [0, 1]
    _pipeline_phase(pipe, "closed")
    for slot in (first_slot, second_slot):
        _slot_phase(slot, "closed")
        assert slot.event is slot.drain is None
    assert retained.query()
    assert all(stream.synchronizations or any(marker.stream is stream and marker.query() for marker in cpu_pipeline)
               for stream in (pipe.upload, pipe.compute, pipe.download, foreign))
    assert not (pipe.pending or pipe.outputs or pipe.host or pipe.output_streams)
    _closed_device_methods(pipe, "closed")
    streams = pipe.upload, pipe.compute, pipe.download, foreign
    completions = len(cpu_pipeline), retained.synchronizations, [stream.synchronizations for stream in streams]
    pipe.close()
    assert order == [0, 1]
    assert completions == (len(cpu_pipeline), retained.synchronizations, [stream.synchronizations for stream in streams])


@pytest.mark.parametrize("shutdown", ("context", "body_error", "close"))
def test_transfer_shutdown_releases_every_pipe_and_preserves_first_relevant_error(cpu_pipeline, shutdown):
    devices = tuple(torch.device(f"cuda:{index}") for index in range(2))
    transfer = pipeline._TransferPipeline(devices, 3, {"pinned_bytes_peak": 0}, slots=1)
    _pipeline_phase(transfer, "open")
    pipes = [transfer.for_device(device) for device in devices]
    assert all(transfer.for_device(device) is pipe for device, pipe in zip(devices, pipes))
    calls = []
    failures = [_InjectedError("first pipe failed"), _InjectedError("second pipe failed")]
    body_error = ValueError("context body failed")

    def drain(index):
        _pipeline_phase(transfer, "closing")
        _reject_phase(transfer, "__enter__", "closing")
        _reject_phase(transfer, "for_device", "closing", devices[0])
        calls.append(index)
        raise failures[index]

    for index, pipe in enumerate(pipes):
        pipe.slot().mark_download(_Event(), drain=lambda index=index: drain(index))

    if shutdown == "body_error":
        with pytest.raises(ValueError) as error:
            with transfer as opened:
                assert opened is transfer
                raise body_error
        assert error.value is body_error
    else:
        with pytest.raises(_InjectedError) as error:
            if shutdown == "close":
                transfer.close()
            else:
                with transfer as opened:
                    assert opened is transfer
        assert calls and error.value is failures[calls[0]]
    assert sorted(calls) == [0, 1] and not transfer.pipes
    _pipeline_phase(transfer, "closed")
    for pipe in pipes:
        _pipeline_phase(pipe, "closed")
    _reject_phase(transfer, "__enter__", "closed")
    _reject_phase(transfer, "for_device", "closed", devices[0])

    completions = len(cpu_pipeline)
    transfer.close()
    assert sorted(calls) == [0, 1] and len(cpu_pipeline) == completions
    _pipeline_phase(transfer, "closed")
