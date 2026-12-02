"""Mapped solver recovery and checkpoint ownership on real Gloo groups."""

from contextlib import ExitStack, contextmanager
from datetime import timedelta
from enum import Enum
import json
import os
import pathlib
from pathlib import Path
import re
import shutil
import time
from unittest import mock
import weakref

import numpy as np
import pytest
import torch
import torch.distributed as dist

import diffct
from diffct import _solver_state, distribution, solvers
from tests._multiprocessing import spawn
from tests.test_execution_features import CUDA, GLOO
from tests.test_solver_api import _cgls_reference, _checkpoint
from tests.test_solver_checkpoint_edges import _matrix_problem, _numerical_calls, _real_problem
from tests.test_solver_device_scalars import _CudaReads


GROUP_TIMEOUT = 15
REJECTION_TIMEOUT = 5
STEPS = 3
CONTROLS = dict(rtol=0., atol=0.)
TOLERANCE = dict(rtol=3e-11, atol=3e-12)
STATES = {"x", "s", "p", "r", "q"}
BACK, FORWARD = "backproject_into", "project_into"
OPERATOR_SEQUENCE = [BACK] + [FORWARD, BACK] * STEPS


@contextmanager
def _patch_fs(name, replacement):
    with ExitStack() as stack:
        stack.enter_context(mock.patch(f"os.{name}", replacement))
        # Older pathlib versions cache filesystem functions on the accessor class.
        accessor = getattr(pathlib, "_NormalAccessor", None)
        if accessor is not None and hasattr(accessor, name):
            stack.enter_context(mock.patch.object(accessor, name, staticmethod(replacement)))
        yield


@contextmanager
def _parent_group(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=GROUP_TIMEOUT))
    try:
        yield
    finally:
        dist.destroy_process_group()


def _run_two(worker, root, *args):
    rendezvous = (root / "rendezvous").absolute().as_uri()
    context = spawn(worker, args=(rendezvous, str(root), *args), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=1):
            assert time.monotonic() < deadline, "two-rank solver workers exceeded 60 seconds"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def _wait_for(paths, timeout):
    deadline = time.monotonic() + timeout
    while not all(path.exists() for path in paths):
        assert time.monotonic() < deadline, f"timed out waiting for {paths}"
        time.sleep(.01)


def _finish_record(root, rank, record):
    paths = [root / f"rejection-{peer}.json" for peer in range(2)]
    temporary = paths[rank].with_suffix(".tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    temporary.replace(paths[rank])
    # Keep both ranks alive until the call returns. Early teardown hides a hang.
    _wait_for(paths, GROUP_TIMEOUT + REJECTION_TIMEOUT)
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _observe_call(call, original_error=None):
    started = time.monotonic()
    try:
        result = call()
    except Exception as error:
        return dict(error=type(error).__name__, message=str(error), returned=False, original=error is original_error,
                    elapsed=time.monotonic() - started)
    return dict(error=None, message=None, returned=True, solver_result=isinstance(result, diffct.SolverResult),
                elapsed=time.monotonic() - started)


def _assert_rejected(records, marker):
    for record in records:
        assert not record["returned"] and record["error"], records
        assert record["elapsed"] < REJECTION_TIMEOUT, records
        assert marker in record["message"], records


def _assert_group_usable(group):
    total = torch.tensor(dist.get_rank(group) + 1)
    dist.all_reduce(total, group=group)
    assert total.item() == 3


def _mapped_source(root, measurements, rank):
    path = root / f"measurements-{rank}.npy"
    np.save(path, measurements.numpy())
    return diffct.NpyStore(path, mode="r")


def _mapped_output(operator, root, label):
    return diffct.NpyStore.create(root / f"{label}.npy", operator.volume_shape, dtype=operator.dtype)


def _solve(operator, source, output, root, label, iterations=STEPS, **options):
    return diffct.cgls_into(operator, source, output, iterations, workspace=root / f"{label}-work",
                           block_elements=5, **CONTROLS, **options)


def _assert_cgls_reference(result, output, operator, matrix, global_data):
    expected, history, _ = _cgls_reference(matrix, global_data.numpy(), STEPS)
    expected = expected.reshape(operator.global_volume_shape)[operator.volume_slice]
    assert isinstance(result, diffct.SolverResult)
    assert result.iterations == STEPS and result.volume is output
    np.testing.assert_allclose(np.load(output.path), expected, **TOLERANCE)
    np.testing.assert_allclose(result.residual_history, history, **TOLERANCE)


# Each prefix counts real operator calls and scalar numerical reductions before
# the failed I/O. Integer agreement collectives do not count as numerical work.
IO_CASES = {
    "fresh-fill-x": ("write", "x", 0, 0),
    "fresh-fill-q": ("write", "q", 0, 0),
    "fresh-copy-r": ("write", "r", 0, 0),
    "resume-copy-x": ("write", "x", 0, 0),
    "source-norm": ("read", "source", 0, 0),
    "initial-copy-p": ("write", "p", 1, 1),
    "zero-fill-s": ("write", "s", 0, 1),
    "zero-fill-p": ("write", "p", 0, 1),
    "initial-gamma-norm": ("read", "s", 1, 1),
    "denominator-norm": ("read", "q", 2, 2),
    "iterate-update-x": ("write", "x", 2, 3),
    "residual-update-r": ("write", "r", 2, 3),
    "next-gamma-norm": ("read", "s", 3, 3),
    "direction-update-p": ("write", "p", 3, 4),
    "residual-norm": ("read", "r", 3, 4),
    "iterate-flush": ("flush", "x", 3, 5),
    "final-flush": ("flush", "p", 7, 11),
}


@contextmanager
def _mapped_io_failure(operator, paths, phase, error):
    method, target, operator_count, scalar_count = IO_CASES[phase]
    original_io = getattr(diffct.NpyStore, method)
    original_norm, original_checkpoint = solvers.squared_norm, solvers.save_checkpoint
    original_reduce = dist.all_reduce
    injected, reductions, checkpoints = [], [], []
    in_norm = False

    def norm(*args, **kwargs):
        nonlocal in_norm
        in_norm = True
        try:
            return original_norm(*args, **kwargs)
        finally:
            in_norm = False

    def reduce(tensor, *args, **kwargs):
        if tensor.is_floating_point() and tensor.ndim == 0:
            reductions.append(len(calls))
        return original_reduce(tensor, *args, **kwargs)

    def checkpoint(*args, **kwargs):
        checkpoints.append(len(calls))
        return original_checkpoint(*args, **kwargs)

    def io(store, *args, **kwargs):
        if (error is not None and not injected and store.path == paths[target]
                and len(calls) == operator_count and len(reductions) == scalar_count
                and (method != "read" or in_norm)):
            injected.append(phase)
            raise error
        return original_io(store, *args, **kwargs)

    with _numerical_calls(operator) as calls, \
            mock.patch.object(diffct.NpyStore, method, io), \
            mock.patch.object(solvers, "squared_norm", norm), \
            mock.patch.object(solvers, "save_checkpoint", checkpoint), \
            mock.patch.object(dist, "all_reduce", reduce):
        yield dict(calls=calls, reductions=reductions, checkpoints=checkpoints, injected=injected)


def _mapped_io_worker(rank, rendezvous, directory, phase, error_type, failing_rank):
    with _parent_group(rank, rendezvous):
        root = Path(directory)
        _, matrix, data, operator = _real_problem("views")
        local = root / f"local-{rank}"
        local.mkdir()
        source = _mapped_source(local, data[operator.view_slice], rank)
        reference_output = _mapped_output(operator, local, "reference")
        reference = _solve(operator, source, reference_output, local, "reference")
        _assert_cgls_reference(reference, reference_output, operator, matrix, data)

        resume = None
        if phase == "resume-copy-x":
            saved = root / "saved"
            first = _mapped_output(operator, local, "first")
            _solve(operator, source, first, local, "first", 1, checkpoint_directory=saved)
            resume = _checkpoint(saved, 1, rank)

        output = _mapped_output(operator, local, "fault")
        workspace = local / "fault-work"
        paths = {name: workspace / f"{name}.npy" for name in STATES}
        paths.update(x=output.path, source=source.path)
        callbacks = []

        def callback(iteration, residual, volume):
            callbacks.append(iteration)

        marker = f"injected mapped solver I/O failure: {phase}"
        error = error_type(marker) if rank == failing_rank else None
        publication = root / "fault-checkpoints"
        iterations = 0 if phase.startswith("zero-fill") else STEPS
        dist.barrier(group=operator.process_group)
        with _mapped_io_failure(operator, paths, phase, error) as trace:
            record = _observe_call(lambda: _solve(operator, source, output, local, "fault", iterations,
                                                   resume=resume, checkpoint_directory=publication,
                                                   callback=callback))
        records = _finish_record(root, rank, dict(record, **trace, callbacks=callbacks))
        _assert_rejected(records, marker)
        assert [item["injected"] for item in records] == [
            [phase] if peer == failing_rank else [] for peer in range(2)
        ], records
        _, _, operator_count, scalar_count = IO_CASES[phase]
        expected_steps = [1, 2, 3] if phase == "final-flush" else []
        for item in records:
            assert item["calls"] == OPERATOR_SEQUENCE[:operator_count], records
            assert item["reductions"] == [0, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7][:scalar_count], records
            assert item["checkpoints"] == [step * 2 + 1 for step in expected_steps], records
            assert item["callbacks"] == expected_steps, records
        assert sorted(path.name for path in publication.glob("step-*")) == [
            f"step-{step:06d}" for step in expected_steps
        ]
        _assert_group_usable(operator.process_group)
        retry_output = _mapped_output(operator, local, "retry")
        retry = _solve(operator, source, retry_output, local, "retry")
        _assert_cgls_reference(retry, retry_output, operator, matrix, data)
        np.testing.assert_array_equal(np.load(retry_output.path), np.load(reference_output.path))
        assert retry.residual_history == reference.residual_history


@GLOO
@pytest.mark.parametrize(("phase", "failing_rank"), [
    *((phase, 0) for phase in IO_CASES),
    ("iterate-update-x", 1),
])
def test_two_rank_mapped_io_failure_stops_at_phase_and_allows_healthy_retry(tmp_path, phase, failing_rank):
    error_type = {"denominator-norm": PermissionError, "iterate-update-x": RuntimeError,
                  "direction-update-p": ValueError}.get(phase, OSError)
    _run_two(_mapped_io_worker, tmp_path, phase, error_type, failing_rank)


def test_single_rank_mapped_io_propagates_original_error_without_collectives(tmp_path):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "fault")
    error = OSError("single-rank iterate flush failed")

    with mock.patch.object(dist, "all_reduce", side_effect=AssertionError("unexpected all_reduce")), \
            mock.patch.object(dist, "all_gather_object", side_effect=AssertionError("unexpected all_gather_object")):
        with mock.patch.object(output, "flush", side_effect=error):
            with pytest.raises(OSError) as caught:
                _solve(operator, source, output, tmp_path, "fault")
        assert caught.value is error
        fresh_output = _mapped_output(operator, tmp_path, "fresh")
        fresh = _solve(operator, source, fresh_output, tmp_path, "fresh")
    _assert_cgls_reference(fresh, fresh_output, operator, operator.matrix.numpy(), data)


@pytest.mark.cuda
@CUDA
def test_single_rank_mapped_cgls_adds_no_cuda_readback_for_device_output(tmp_path):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = torch.empty(operator.volume_shape, dtype=operator.dtype, device="cuda")
    with _CudaReads() as trace:
        result = _solve(operator, source, output, tmp_path, "cuda-output")
    assert not trace.events, trace.events
    assert result.iterations == STEPS and result.volume is output
    expected, history, _ = _cgls_reference(operator.matrix.numpy(), data.numpy(), STEPS)
    np.testing.assert_allclose(output.cpu().numpy().ravel(), expected, **TOLERANCE)
    np.testing.assert_allclose(result.residual_history, history, **TOLERANCE)


def _resident_resume_worker(rank, rendezvous, directory, solver_name, state, failing_rank):
    with _parent_group(rank, rendezvous):
        root = Path(directory)
        _, _, data, operator = _real_problem("views")
        solver = getattr(diffct, solver_name)
        local = data[operator.view_slice].clone()
        options = dict(CONTROLS, weight=0.) if solver_name == "tv_reconstruction" else CONTROLS
        full = solver(operator, local, STEPS, **options)
        solver(operator, local, 1, checkpoint_directory=root / "saved", **options)
        saved = _checkpoint(root / "saved", 1, rank)
        load, read = solvers.load_checkpoint, diffct.NpyStore.read
        loaded, injected = False, []
        marker = f"injected resident resume read failure: {solver_name}/{state}"

        def load_then_arm(*args, **kwargs):
            nonlocal loaded
            result = load(*args, **kwargs)
            loaded = True
            return result

        def fail_read(store, selected):
            if rank == failing_rank and loaded and store.path == saved / f"{state}.npy":
                injected.append(state)
                raise OSError(marker)
            return read(store, selected)

        dist.barrier(group=operator.process_group)
        with _numerical_calls(operator) as calls, mock.patch.object(solvers, "load_checkpoint", load_then_arm), \
                mock.patch.object(diffct.NpyStore, "read", fail_read):
            record = _observe_call(lambda: solver(operator, local, STEPS, resume=saved, **options))
        records = _finish_record(root, rank, dict(record, calls=calls, injected=injected, loaded=loaded))
        _assert_rejected(records, marker)
        assert [item["injected"] for item in records] == [
            [state] if peer == failing_rank else [] for peer in range(2)
        ], records
        assert all(item["loaded"] and not item["calls"] for item in records), records
        _assert_group_usable(operator.process_group)
        resumed = solver(operator, local, STEPS, resume=saved, **options)
        torch.testing.assert_close(resumed.volume, full.volume, **TOLERANCE)
        np.testing.assert_allclose(resumed.residual_history, full.residual_history, **TOLERANCE)


@GLOO
@pytest.mark.parametrize(("solver_name", "state", "failing_rank"), [
    ("cgls", "q", 0), ("cgls", "q", 1), ("sirt", "column", 0),
    ("tv_reconstruction", "x", 0), ("tv_reconstruction", "step", 0),
])
def test_two_rank_resident_resume_agrees_read_failure_before_execution(tmp_path, solver_name, state, failing_rank):
    _run_two(_resident_resume_worker, tmp_path, solver_name, state, failing_rank)


def _preflight_worker(rank, rendezvous, directory, failing_rank):
    with _parent_group(rank, rendezvous):
        marker = "injected preflight OSError"
        dist.barrier()
        error = OSError(marker) if rank == failing_rank else None
        record = _observe_call(lambda: distribution.preflight(error, world_size=2))
        records = _finish_record(Path(directory), rank, record)
        _assert_rejected(records, marker)
        assert all(item["error"] == "OSError" and item["message"] == marker for item in records), records
        _assert_group_usable(None)


@GLOO
@pytest.mark.parametrize("failing_rank", [0, 1])
def test_two_rank_preflight_preserves_oserror(tmp_path, failing_rank):
    _run_two(_preflight_worker, tmp_path, failing_rank)


def _tree(path):
    entries = {}
    for entry in path.rglob("*"):
        relative = str(entry.relative_to(path))
        if entry.is_symlink():
            entries[relative] = ("symlink", os.readlink(entry))
        elif entry.is_dir():
            entries[relative] = ("directory",)
        else:
            entries[relative] = ("file", entry.read_bytes())
    return entries


class _CheckpointFaultStore(diffct.NpyStore):
    """Use a real mapped file and inject a fault at its selected storage operation."""

    def _visit(self, operation):
        if operation == self.operation:
            self.events.append(dict(operation=operation, earlier_state=self.earlier.is_file(),
                                    created_file=self.path.is_file()))
            raise self.error

    def write(self, selected, value, *, accumulate=False):
        self._visit("write")
        return super().write(selected, value, accumulate=accumulate)

    def flush(self):
        super().flush()
        self._visit("flush")

    def read(self, selected):
        self._visit("read")
        return super().read(selected)


CHECKPOINT_ERRORS = {"write": OSError, "flush": RuntimeError, "read": OSError, "publish": OSError}


@contextmanager
def _checkpoint_fault(directory, step, rank, world, operation):
    marker = f"injected checkpoint {operation} failure at step {step}"
    error, events = CHECKPOINT_ERRORS[operation](marker), []
    target_rank = 1 if world == 2 and operation == "publish" else 0
    target = _checkpoint(directory, step, rank)
    create, replace = diffct.NpyStore.create, os.replace
    first = None

    def create_store(path, shape, *, dtype):
        nonlocal first
        path = Path(path)
        if rank != target_rank or path.parent != target:
            return create(path, shape, dtype=dtype)
        if first is None:
            first = path
            return create(path, shape, dtype=dtype)
        store = create.__func__(_CheckpointFaultStore, path, shape, dtype=dtype)
        store.operation, store.error, store.events, store.earlier = operation, error, events, first
        return store

    def replace_metadata(source, destination, *args, **kwargs):
        if rank == target_rank and Path(destination) == target / "metadata.json":
            peer_published = False
            if world == 2:
                root_rank_metadata = _checkpoint(directory, step, 0) / "metadata.json"
                _wait_for([root_rank_metadata], REJECTION_TIMEOUT)
                peer_published = json.loads(root_rank_metadata.read_text(encoding="utf-8"))["iteration"] == step
            events.append(dict(operation="publish", peer_published=peer_published,
                               temporary_metadata=Path(source).is_file()))
            raise error
        return replace(source, destination, *args, **kwargs)

    if operation == "publish":
        patch = _patch_fs("replace", replace_metadata)
    else:
        patch = mock.patch.object(diffct.NpyStore, "create", create_store)
    with patch:
        yield error, events


def _assert_checkpoint_matches(actual, uninterrupted, iteration):
    document = json.loads((actual / "metadata.json").read_text(encoding="utf-8"))
    reference = json.loads((uninterrupted / "metadata.json").read_text(encoding="utf-8"))
    assert document["iteration"] == iteration
    assert set(document["states"]) == STATES
    assert {path.name for path in actual.iterdir()} == {"metadata.json", *(f"{name}.npy" for name in STATES)}
    for key in ("residual_history", "gamma", "measurement_norm"):
        np.testing.assert_allclose(document[key], reference[key], **TOLERANCE)
    assert len(document["residual_history"]) == iteration + 1
    for name in STATES:
        actual_array = np.load(actual / f"{name}.npy")
        reference_array = np.load(uninterrupted / f"{name}.npy")
        assert actual_array.shape == reference_array.shape and actual_array.dtype == reference_array.dtype
        np.testing.assert_allclose(actual_array, reference_array, **TOLERANCE)


def _checkpoint_retry_case(root, rank, world, operator, matrix, data, operation):
    local = root / f"local-{rank}"
    local.mkdir()
    source = _mapped_source(local, data[operator.view_slice], rank)
    full_directory, directory = root / "uninterrupted", root / "checkpoint"
    full_output = _mapped_output(operator, local, "full")
    full = _solve(operator, source, full_output, local, "full", checkpoint_directory=full_directory)
    _assert_cgls_reference(full, full_output, operator, matrix, data)
    first = _mapped_output(operator, local, "first")
    _solve(operator, source, first, local, "first", 1, checkpoint_directory=directory)
    saved = _checkpoint(directory, 1, rank)
    _assert_checkpoint_matches(saved, _checkpoint(full_directory, 1, rank), 1)
    preserved = _tree(saved)

    output = _mapped_output(operator, local, "fault")
    callbacks = []

    def callback(iteration, residual, volume):
        callbacks.append(iteration)

    if world == 2:
        dist.barrier(group=operator.process_group)
    with _numerical_calls(operator) as calls, _checkpoint_fault(directory, 2, rank, world, operation) as (error, events):
        record = _observe_call(lambda: _solve(operator, source, output, local, "fault", resume=saved,
                                               checkpoint_directory=directory, callback=callback), error)
    record.update(events=events, calls=calls, callbacks=callbacks)
    records = _finish_record(root, rank, record) if world == 2 else [record]
    if world == 2:
        _assert_rejected(records, str(error))
        assert all(item["error"] == "ValueError"
                   and item["message"].startswith("distributed solver agreement failed:") for item in records), records
    else:
        assert not record["returned"] and record["original"] and record["error"] == type(error).__name__, record

    assert all(item["calls"] == [FORWARD, BACK] and item["callbacks"] == [] for item in records), records
    if operation == "publish":
        expected = [dict(operation="publish", peer_published=world == 2, temporary_metadata=True)]
        assert [item["events"] for item in records] == ([[], expected] if world == 2 else [expected]), records
    else:
        expected = [dict(operation=operation, earlier_state=True, created_file=True)]
        assert [item["events"] for item in records] == ([expected, []] if world == 2 else [expected]), records
    assert sorted(path.name for path in directory.iterdir()) == ["step-000001"]
    assert _tree(saved) == preserved

    if world == 2:
        _assert_group_usable(operator.process_group)
    retry_output = _mapped_output(operator, local, "retry")
    retry = _solve(operator, source, retry_output, local, "retry", resume=saved, checkpoint_directory=directory)
    _assert_cgls_reference(retry, retry_output, operator, matrix, data)
    np.testing.assert_allclose(np.load(retry_output.path), np.load(full_output.path), **TOLERANCE)
    np.testing.assert_allclose(retry.residual_history, full.residual_history, **TOLERANCE)
    assert _tree(saved) == preserved
    for iteration in (2, 3):
        checkpoint = _checkpoint(directory, iteration, rank)
        _assert_checkpoint_matches(checkpoint, _checkpoint(full_directory, iteration, rank), iteration)
        # Re-open the committed step through the normal manifest and fingerprint checks.
        restored_output = _mapped_output(operator, local, f"restored-{iteration}")
        restored = _solve(operator, source, restored_output, local, f"restored-{iteration}", iteration,
                          resume=checkpoint)
        assert restored.iterations == iteration
        np.testing.assert_allclose(restored.residual_history, full.residual_history[:iteration + 1], **TOLERANCE)
        np.testing.assert_allclose(np.load(restored_output.path), np.load(checkpoint / "x.npy"), **TOLERANCE)


@pytest.mark.parametrize("operation", CHECKPOINT_ERRORS)
def test_single_rank_checkpoint_failure_preserves_prior_step_and_allows_same_step_retry(tmp_path, operation):
    operator, data = _matrix_problem(torch.float64)
    _checkpoint_retry_case(tmp_path, 0, 1, operator, operator.matrix.numpy(), data, operation)


def _checkpoint_retry_worker(rank, rendezvous, directory, operation):
    with _parent_group(rank, rendezvous):
        _, matrix, data, operator = _real_problem("views")
        _checkpoint_retry_case(Path(directory), rank, 2, operator, matrix, data, operation)


@GLOO
@pytest.mark.parametrize("operation", CHECKPOINT_ERRORS)
def test_two_rank_checkpoint_failure_cleans_both_ranks_and_allows_same_step_retry(tmp_path, operation):
    _run_two(_checkpoint_retry_worker, tmp_path, operation)


@pytest.mark.parametrize("nonempty_ancestor", [False, True], ids=["empty", "unrelated-new-file"])
def test_checkpoint_cleanup_removes_only_empty_owned_ancestors_bottom_up(tmp_path, nonempty_ancestor):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "fault")
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "marker").write_bytes(b"caller-owned checkpoint marker")
    outer = existing / "attempt-ancestor"
    directory = outer / "checkpoint"
    rank_directory = _checkpoint(directory, 1)
    step_directory = rank_directory.parent
    real_flush, real_rmdir = diffct.NpyStore.flush, os.rmdir
    removed = []

    def flush(store):
        if store.path == rank_directory / "s.npy":
            if nonempty_ancestor:
                (outer / "unrelated").write_bytes(b"file placed by another writer")
            raise OSError("step-one flush failed")
        return real_flush(store)

    def rmdir(path, *args, **kwargs):
        if Path(path) in (step_directory, directory, outer):
            removed.append(Path(path))
            assert not rank_directory.exists(), "ancestor removal started before rank cleanup"
        return real_rmdir(path, *args, **kwargs)

    with mock.patch.object(diffct.NpyStore, "flush", flush), _patch_fs("rmdir", rmdir):
        with pytest.raises(OSError, match="step-one flush failed"):
            _solve(operator, source, output, tmp_path, "fault", 1, checkpoint_directory=directory)
    assert removed == [step_directory, directory, outer]
    expected = {"marker": ("file", b"caller-owned checkpoint marker")}
    if nonempty_ancestor:
        expected.update({"attempt-ancestor": ("directory",),
                         str(Path("attempt-ancestor") / "unrelated"): ("file", b"file placed by another writer")})
    assert _tree(existing) == expected


def test_step_one_failure_preserves_existing_checkpoint_directory_and_marker(tmp_path):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "fault")
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    (directory / "unrelated").write_bytes(b"pre-existing marker\x00\xff")
    before = _tree(directory)
    with _checkpoint_fault(directory, 1, 0, 1, "flush") as (error, events):
        with pytest.raises(RuntimeError, match=str(error)) as caught:
            _solve(operator, source, output, tmp_path, "fault", 1, checkpoint_directory=directory)
        assert caught.value is error and events
    assert directory.is_dir() and _tree(directory) == before


@pytest.mark.parametrize("kind", ["directory", "file", "dangling-link"])
def test_single_rank_existing_checkpoint_rank_is_rejected_and_preserved(tmp_path, kind):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "fault")
    directory = tmp_path / "checkpoint"
    saved = _checkpoint(directory, 1)
    saved.parent.mkdir(parents=True)
    if kind == "directory":
        saved.mkdir()
        (saved / "sentinel").write_bytes(b"published files\x00\xff")
    elif kind == "file":
        saved.write_bytes(b"caller-owned regular file\x00\xff")
    else:
        saved.symlink_to(tmp_path / "missing-target")
    before = _tree(directory)
    with pytest.raises(ValueError, match="already exists"):
        _solve(operator, source, output, tmp_path, "fault", 1, checkpoint_directory=directory)
    assert _tree(directory) == before


def _rank_conflict_worker(rank, rendezvous, directory):
    with _parent_group(rank, rendezvous):
        root = Path(directory)
        _, _, data, operator = _real_problem("views")
        local = root / f"local-{rank}"
        local.mkdir()
        source = _mapped_source(local, data[operator.view_slice], rank)
        output = _mapped_output(operator, local, "fault")
        checkpoint = root / "checkpoint"
        attempted = _checkpoint(checkpoint, 1, rank)
        created, removed = [], []
        original_mkdir, original_rmtree = os.mkdir, shutil.rmtree

        def mkdir(path, *args, **kwargs):
            original_mkdir(path, *args, **kwargs)
            if Path(path) == attempted:
                created.append(attempted.name)

        def rmtree(path, *args, **kwargs):
            original_rmtree(path, *args, **kwargs)
            if Path(path) == attempted and not attempted.exists():
                removed.append(attempted.name)

        dist.barrier(group=operator.process_group)
        with _patch_fs("mkdir", mkdir), mock.patch.object(shutil, "rmtree", rmtree):
            record = _observe_call(lambda: _solve(operator, source, output, local, "fault", 1,
                                                   checkpoint_directory=checkpoint))
        records = _finish_record(root, rank, dict(record, created=created, removed=removed))
        _assert_rejected(records, "already exists")
        assert all(item["error"] == "ValueError" for item in records), records
        assert [item["created"] for item in records] == [[], ["rank-00001"]], records
        assert [item["removed"] for item in records] == [[], ["rank-00001"]], records
        _assert_group_usable(operator.process_group)


@GLOO
@pytest.mark.parametrize("kind", ["directory", "file"])
def test_two_rank_checkpoint_conflict_preserves_existing_rank_and_cleans_peer(tmp_path, kind):
    directory = tmp_path / "checkpoint"
    existing = _checkpoint(directory, 1)
    existing.parent.mkdir(parents=True)
    payload = b"existing rank state\x00\xff"
    if kind == "directory":
        existing.mkdir()
        (existing / "sentinel").write_bytes(payload)
    else:
        existing.write_bytes(payload)
    (directory / "unrelated").write_bytes(b"keep root file")
    before = _tree(directory)
    _run_two(_rank_conflict_worker, tmp_path)
    assert _tree(directory) == before
    if kind == "file":
        assert existing.is_file() and not existing.is_symlink() and existing.read_bytes() == payload
    assert not _checkpoint(directory, 1, 1).exists()


def _empty_checkpoint_directory_worker(rank, rendezvous, directory):
    with _parent_group(rank, rendezvous):
        root = Path(directory)
        _, _, data, operator = _real_problem("views")
        local = root / f"local-{rank}"
        local.mkdir()
        source = _mapped_source(local, data[operator.view_slice], rank)
        output = _mapped_output(operator, local, "fault")
        checkpoint = root / "checkpoint"
        original_rmdir = os.rmdir
        root_removals = []

        def rmdir(path, *args, **kwargs):
            if Path(path) == checkpoint:
                root_removals.append(rank)
            return original_rmdir(path, *args, **kwargs)

        dist.barrier(group=operator.process_group)
        with _patch_fs("rmdir", rmdir), \
                _checkpoint_fault(checkpoint, 1, rank, 2, "flush") as (error, events):
            record = _observe_call(lambda: _solve(operator, source, output, local, "fault", 1,
                                                   checkpoint_directory=checkpoint))
        records = _finish_record(root, rank, dict(record, events=events, root_removals=root_removals))
        _assert_rejected(records, str(error))
        assert [item["events"] for item in records] == [
            [dict(operation="flush", earlier_state=True, created_file=True)], []
        ], records
        assert all(item["error"] == "ValueError" and not item["root_removals"] for item in records), records
        _assert_group_usable(operator.process_group)


@GLOO
def test_two_rank_failed_checkpoint_preserves_empty_existing_directory(tmp_path):
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    _run_two(_empty_checkpoint_directory_worker, tmp_path)
    assert directory.is_dir()
    assert list(directory.iterdir()) == []


def _checkpoint_mismatch_worker(rank, rendezvous, directory, mismatch):
    with _parent_group(rank, rendezvous):
        root = Path(directory)
        _, _, _, operator = _real_problem("views")
        ancestor = root / "new-ancestor"
        checkpoint = ancestor / "checkpoint"
        iteration = 1 + rank if mismatch == "iteration" else 1
        history = [3., 1.] if iteration == 1 else [3., 1., .5]
        if mismatch == "history" and rank == 1:
            history[-1] = 2.
        states = {"x": torch.ones(operator.volume_shape, dtype=operator.dtype)}
        rank_dirs = [_checkpoint(checkpoint, 1, 0), _checkpoint(checkpoint, 2 if mismatch == "iteration" else 1, 1)]
        step_dirs = {path.parent for path in rank_dirs}
        upper_dirs = {checkpoint, ancestor}
        parent_dirs = step_dirs | upper_dirs

        mkdir, replace, rmdir, rmtree = os.mkdir, os.replace, os.rmdir, shutil.rmtree
        all_reduce, barrier = dist.all_reduce, dist.barrier
        agree = _solver_state.agreement
        creations, removals, publications, changed = [], [], [], []
        collective_index = 0

        def create_parent(path, *args, **kwargs):
            parent = Path(path)
            result = mkdir(path, *args, **kwargs)
            if parent in parent_dirs:
                creations.append(parent)
            return result

        def collective_started(peer, index):
            return root / f"collective-{peer}-{index}"

        def record_collective(async_op):
            nonlocal collective_index
            collective_index += 1
            if not async_op:
                collective_started(rank, collective_index).touch()

        def observed_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            record_collective(async_op)
            return all_reduce(tensor, op=op, group=group, async_op=async_op)

        def observed_barrier(group=None, async_op=False, device_ids=None):
            record_collective(async_op)
            return barrier(group=group, async_op=async_op, device_ids=device_ids)

        def rmdir_started(peer, target):
            return root / f"rmdir-{peer}-{target.name}"

        def wait_for_peer(shallow_dirs):
            # A matching collective can wait for this rank. An early rmdir must
            # publish its start before releasing this rank's removal.
            signals = [rmdir_started(1 - rank, target) for target in shallow_dirs]
            signals.append(collective_started(1 - rank, collective_index + 1))
            deadline = time.monotonic() + .5
            while time.monotonic() < deadline:
                if any(signal.exists() for signal in signals):
                    return
                time.sleep(.005)

        def replace_metadata(source, destination, *args, **kwargs):
            replace(source, destination, *args, **kwargs)
            if Path(destination).name == "metadata.json":
                publications.append(Path(destination).parent.name)

        def record_removal(method, remove, watched):
            def observed(path, *args, **kwargs):
                target = Path(path)
                if target not in watched:
                    return remove(path, *args, **kwargs)
                relative = str(target.relative_to(root))
                started = time.monotonic_ns()
                if method == "rmdir":
                    rmdir_started(rank, target).touch()
                    # In the iteration mismatch, delay the step on the rank
                    # whose peer can remove the checkpoint directory.
                    if target in step_dirs and (len(step_dirs) == 1 or checkpoint not in creations):
                        wait_for_peer(upper_dirs)
                elif target == rank_dirs[rank]:
                    # The other rank owns a step and can reach rmdir first.
                    delay_rank = rank == 1 if len(step_dirs) == 2 else target.parent not in creations
                    if delay_rank:
                        wait_for_peer(parent_dirs)
                try:
                    return remove(path, *args, **kwargs)
                finally:
                    ended = time.monotonic_ns()
                    removals.append(dict(path=relative, method=method, start=started, end=ended,
                                         removed=not target.exists()))

            return observed

        def disagree_after_publication(operator, error=None, token=None, **kwargs):
            if mismatch == "publication" and rank == 1 and publications and token is not None and not changed:
                token = ("different publication iteration", token)
                changed.append(True)
            return agree(operator, error, token, **kwargs)

        dist.barrier(group=operator.process_group)
        with _patch_fs("mkdir", create_parent), _patch_fs("replace", replace_metadata), \
                _patch_fs("rmdir", record_removal("rmdir", rmdir, parent_dirs)), \
                mock.patch.object(shutil, "rmtree", record_removal("rmtree", rmtree, parent_dirs.union(rank_dirs))), \
                mock.patch.object(dist, "all_reduce", observed_all_reduce), \
                mock.patch.object(dist, "barrier", observed_barrier), \
                mock.patch.object(_solver_state, "agreement", disagree_after_publication):
            record = _observe_call(lambda: _solver_state.save_checkpoint(
                operator, checkpoint, states, {}, iteration, history, 3., 5, gamma=1.,
            ))
        records = _finish_record(root, rank, dict(record, publications=publications, changed=changed,
                                                creations=[str(path.relative_to(root)) for path in creations],
                                                removals=removals))
        _assert_rejected(records, "distributed solver agreement failed:")
        assert all(item["error"] == "ValueError" for item in records), records
        if mismatch == "publication":
            assert [item["publications"] for item in records] == [["rank-00000"], ["rank-00001"]], records
            assert [item["changed"] for item in records] == [[], [True]], records
        else:
            assert all(not item["publications"] and not item["changed"] for item in records), records

        owners = {}
        for peer, item in enumerate(records):
            for path in item["creations"]:
                assert path not in owners, records
                owners[path] = peer
        assert owners.keys() == {str(path.relative_to(root)) for path in parent_dirs}, records

        events = [dict(event, rank=peer) for peer, item in enumerate(records) for event in item["removals"]]
        deeper_finished = 0
        for paths, method in ((rank_dirs, "rmtree"), (step_dirs, "rmdir"),
                              ((checkpoint,), "rmdir"), ((ancestor,), "rmdir")):
            names = sorted(str(path.relative_to(root)) for path in paths)
            at_depth = [event for event in events if event["path"] in names]
            assert sorted((event["path"], event["method"]) for event in at_depth) == [
                (name, method) for name in names
            ], events
            if method == "rmdir":
                assert all(event["rank"] == owners[event["path"]] for event in at_depth), events
            assert all(event["removed"] for event in at_depth), events
            assert deeper_finished < min(event["start"] for event in at_depth), events
            deeper_finished = max(event["end"] for event in at_depth)
        assert not ancestor.exists()
        _assert_group_usable(operator.process_group)


@GLOO
@pytest.mark.parametrize("mismatch", ["iteration", "history", "publication"])
def test_two_rank_checkpoint_agreement_mismatch_reclaims_ancestors(tmp_path, mismatch):
    _run_two(_checkpoint_mismatch_worker, tmp_path, mismatch)


@pytest.mark.parametrize("fail_staging", [False, True], ids=["publish", "cleanup"])
def test_checkpoint_releases_staging_mappings_before_publish_or_cleanup(tmp_path, fail_staging):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "mapped")
    directory = tmp_path / "checkpoint"
    target = _checkpoint(directory, 1)
    create, write, replace, rmtree = diffct.NpyStore.create, diffct.NpyStore.write, os.replace, shutil.rmtree
    mappings, boundary = {}, []
    fault_path = None

    def create_store(path, shape, *, dtype):
        nonlocal fault_path
        store = create(path, shape, dtype=dtype)
        if store.path.parent == target:
            mappings[store.path] = weakref.ref(store._array)
            if len(mappings) == 2:
                fault_path = store.path
        return store

    def write_store(store, selected, value, **kwargs):
        if fail_staging and store.path == fault_path:
            raise OSError("fault with a staging mapping open")
        return write(store, selected, value, **kwargs)

    def record_mappings(phase):
        released = [array is None or array._mmap.closed for array in (mapping() for mapping in mappings.values())]
        boundary.append((phase, released))

    def replace_metadata(source, destination, *args, **kwargs):
        if Path(destination) == target / "metadata.json":
            record_mappings("publish")
        return replace(source, destination, *args, **kwargs)

    def remove_rank(path, *args, **kwargs):
        if Path(path) == target:
            record_mappings("cleanup")
        return rmtree(path, *args, **kwargs)

    with mock.patch.object(diffct.NpyStore, "create", create_store), \
            mock.patch.object(diffct.NpyStore, "write", write_store), \
            _patch_fs("replace", replace_metadata), mock.patch.object(shutil, "rmtree", remove_rank):
        if fail_staging:
            with pytest.raises(OSError, match="fault with a staging mapping open"):
                _solve(operator, source, output, tmp_path, "mapped", 1, checkpoint_directory=directory)
        else:
            _solve(operator, source, output, tmp_path, "mapped", 1, checkpoint_directory=directory)
    assert len(boundary) == 1, boundary
    phase, released = boundary[0]
    if fail_staging:
        assert phase == "cleanup" and 2 <= len(released) <= len(STATES)
    else:
        assert phase == "publish" and len(released) == len(STATES)
    assert all(released), boundary


CHECKPOINT_PHASE_PATHS = {
    None: ("init", "staging", "stage_agree", "publishing", "publish_agree", "committed"),
    "write": ("init", "staging", "stage_agree", "cleanup", "aborted"),
    "publish": ("init", "staging", "stage_agree", "publishing", "publish_agree", "cleanup", "aborted"),
}
CHECKPOINT_PHASE_IDS = ["commit", "stage-abort", "publish-abort"]


@pytest.mark.parametrize("operation", CHECKPOINT_PHASE_PATHS, ids=CHECKPOINT_PHASE_IDS)
@pytest.mark.parametrize("as_string", [False, True], ids=["enum", "string"])
def test_checkpoint_attempt_accepts_legal_transitions(operation, as_string):
    phase_type = _solver_state._CheckpointPhase
    assert issubclass(phase_type, str) and issubclass(phase_type, Enum)
    assert {phase.value for phase in phase_type} == {name for path in CHECKPOINT_PHASE_PATHS.values() for name in path}
    attempt = _solver_state._CheckpointAttempt()
    expected = CHECKPOINT_PHASE_PATHS[operation]
    assert attempt.phase is phase_type.INIT
    for name in expected[1:]:
        phase = phase_type(name)
        attempt.transition(name if as_string else phase)
        assert attempt.phase is phase


@pytest.mark.parametrize("operation", CHECKPOINT_PHASE_PATHS, ids=CHECKPOINT_PHASE_IDS)
def test_checkpoint_attempt_follows_phase_lifecycle(tmp_path, operation):
    attempt_type = _solver_state._CheckpointAttempt
    phase_type = _solver_state._CheckpointPhase
    init, transition = attempt_type.__init__, attempt_type.transition
    attempts, visited = [], []

    def observe_init(attempt, *args, **kwargs):
        init(attempt, *args, **kwargs)
        attempts.append(attempt)
        visited.append((attempt, attempt.phase))

    def observe_transition(attempt, target):
        result = transition(attempt, target)
        visited.append((attempt, attempt.phase))
        return result

    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "mapped")
    directory = tmp_path / "checkpoint"
    with mock.patch.object(attempt_type, "__init__", observe_init), \
            mock.patch.object(attempt_type, "transition", observe_transition):
        if operation is None:
            _solve(operator, source, output, tmp_path, "mapped", 1, checkpoint_directory=directory)
        else:
            with _checkpoint_fault(directory, 1, 0, 1, operation) as (error, _):
                with pytest.raises(OSError, match=str(error)):
                    _solve(operator, source, output, tmp_path, "mapped", 1, checkpoint_directory=directory)
    assert len(attempts) == 1
    assert all(attempt is attempts[0] and isinstance(phase, phase_type) for attempt, phase in visited)
    assert [phase.value for _, phase in visited] == list(CHECKPOINT_PHASE_PATHS[operation])


@pytest.mark.parametrize(("current", "target"), [
    ("init", "publishing"),
    ("staging", "committed"),
    ("stage_agree", "aborted"),
    ("committed", "cleanup"),
    ("aborted", "staging"),
    ("staging", "staging"),
    ("cleanup", "committed"),
    ("init", "unknown-phase"),
])
def test_checkpoint_attempt_rejects_illegal_transitions_and_names_a_phase(current, target):
    phase_type = _solver_state._CheckpointPhase
    attempt = _solver_state._CheckpointAttempt()
    path = CHECKPOINT_PHASE_PATHS["write" if current in ("cleanup", "aborted") else None]
    for name in path[1:path.index(current) + 1]:
        attempt.transition(phase_type(name))
    assert attempt.phase is phase_type(current)

    if target == "unknown-phase":
        requested = target
        named_phases = (target,)
    else:
        requested = phase_type(target)
        named_phases = (current, target)
    names = "|".join(re.escape(name) for name in named_phases)
    with pytest.raises(RuntimeError, match=re.compile(rf"\b(?:{names})\b", re.IGNORECASE)):
        attempt.transition(requested)
    assert attempt.phase is phase_type(current)


def _is_checkpoint_path(path, target, dir_fd):
    path = Path(path)
    if dir_fd is None or path.is_absolute():
        return path.absolute() == target
    # shutil.rmtree can use a directory descriptor and a relative entry name.
    return path.name == target.name and os.path.samestat(os.stat(path.parent, dir_fd=dir_fd), target.parent.stat())


def _deny_checkpoint_removal(operation, target, error):
    remove = getattr(os, operation)

    def deny(path, *args, **kwargs):
        if _is_checkpoint_path(path, target, kwargs.get("dir_fd")):
            raise error
        return remove(path, *args, **kwargs)

    return _patch_fs(operation, deny)


def _record_checkpoint_abort(call, original_error=None):
    attempt_type = _solver_state._CheckpointAttempt
    transition, cleanup_parents = attempt_type.transition, _solver_state._cleanup_parent_dirs
    phases, parent_cleanup, extra_collectives = [], [], []
    in_parent_cleanup = False
    cause = {}

    def observe_transition(attempt, target):
        result = transition(attempt, target)
        phases.append(attempt.phase.value)
        return result

    def observe_parent_cleanup(*args, **kwargs):
        nonlocal in_parent_cleanup
        parent_cleanup.append(phases[-1] if phases else None)
        in_parent_cleanup = True
        try:
            return cleanup_parents(*args, **kwargs)
        finally:
            in_parent_cleanup = False

    def observe_collective(name):
        collective = getattr(dist, name)

        def observe(*args, **kwargs):
            if phases and phases[-1] in ("cleanup", "aborted") and not in_parent_cleanup:
                extra_collectives.append(name)
            return collective(*args, **kwargs)

        return observe

    def observe_cause():
        try:
            return call()
        except Exception as error:
            previous = error.__cause__
            if previous is not None:
                cause.update(type=type(previous).__name__, message=str(previous), original=previous is original_error)
            raise

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(attempt_type, "transition", observe_transition))
        stack.enter_context(mock.patch.object(_solver_state, "_cleanup_parent_dirs", observe_parent_cleanup))
        for name in ("all_reduce", "all_gather_object", "all_gather", "barrier", "broadcast", "broadcast_object_list"):
            stack.enter_context(mock.patch.object(dist, name, observe_collective(name)))
        record = _observe_call(observe_cause, original_error)
    return dict(record, cause=cause, phases=phases, parent_cleanup=parent_cleanup, extra_collectives=extra_collectives)


def _assert_checkpoint_cleanup_errors(records, original, leftovers, *, distributed):
    if distributed:
        _assert_rejected(records, original)
    for record in records:
        assert record["error"] == "RuntimeError" and "checkpoint cleanup failed" in record["message"], records
        assert original in record["message"], records
        assert record["cause"] and original in record["cause"]["message"], records
        if distributed:
            assert record["cause"]["type"] == "ValueError", records
            assert record["cause"]["message"].startswith("distributed solver agreement failed:"), records
        else:
            assert record["cause"]["original"], records
        for path, error in leftovers.items():
            assert str(path) in record["message"] and str(error) in record["message"], records
        assert record["phases"][-2:] == ["cleanup", "aborted"], records
        assert record["parent_cleanup"] == ["cleanup"], records


def _checkpoint_cleanup_retry_case(root, rank, world, operator, data, cleanup):
    local = root / f"local-{rank}"
    local.mkdir()
    source = _mapped_source(local, data[operator.view_slice], rank)
    directory = root / "checkpoint"
    saved = _checkpoint(directory, 1, rank)
    attempted = _checkpoint(directory, 2, rank)
    step = attempted.parent
    publishing_rank = world - 1
    publisher = _checkpoint(directory, 2, publishing_rank)
    leftovers = {}
    if cleanup in ("publisher", "both"):
        leftovers[publisher] = PermissionError("injected metadata.tmp unlink failure")
    if cleanup == "both":
        leftovers[_checkpoint(directory, 2, 0)] = PermissionError("injected rank-0 rmdir failure")

    def solve(label, iterations=2, **options):
        output = _mapped_output(operator, local, label)
        return _solve(operator, source, output, local, label, iterations, **options)

    solve("first", 1, checkpoint_directory=directory)
    preserved = _tree(saved.parent)
    if world == 2:
        dist.barrier()
    with ExitStack() as stack:
        original, published = stack.enter_context(_checkpoint_fault(directory, 2, rank, world, "publish"))
        if attempted in leftovers:
            operation = "unlink" if rank == publishing_rank else "rmdir"
            target = attempted / "metadata.tmp" if operation == "unlink" else attempted
            stack.enter_context(_deny_checkpoint_removal(operation, target, leftovers[attempted]))
        record = _record_checkpoint_abort(lambda: solve("fault", resume=saved, checkpoint_directory=directory),
                                          original)
    record["publication"] = published
    records = _finish_record(root, rank, record) if world == 2 else [record]
    expected_publications = [peer == publishing_rank for peer in range(world)]
    assert [bool(item["publication"]) for item in records] == expected_publications, records
    if leftovers:
        _assert_checkpoint_cleanup_errors(records, str(original), leftovers, distributed=world == 2)
        assert (publisher / "metadata.tmp").is_file()
        assert set(step.glob("rank-*")) == set(leftovers)
        assert all(path.is_dir() for path in leftovers)
    else:
        _assert_rejected(records, str(original))
        for item in records:
            assert item["error"] == "ValueError" and item["message"].startswith("distributed solver agreement failed:")
            assert item["phases"][-2:] == ["cleanup", "aborted"] and item["parent_cleanup"] == ["cleanup"]
            assert item["extra_collectives"] == [], records
        assert not step.exists()
    assert _tree(saved.parent) == preserved
    if world == 2:
        _assert_group_usable(None)

    if leftovers:
        before_retry = {path: _tree(path) for path in leftovers}
        with pytest.raises(ValueError, match="already exists"):
            solve("blocked", resume=saved, checkpoint_directory=directory)
        assert all(path.is_dir() and _tree(path) == entries for path, entries in before_retry.items())
        assert _tree(saved.parent) == preserved
        if world == 2:
            dist.barrier()
        if rank == 0:
            for path in leftovers:
                shutil.rmtree(path)
            if not any(step.iterdir()):
                step.rmdir()
        if world == 2:
            dist.barrier()

    reference_dir = root / "uninterrupted"
    full = solve("full", checkpoint_directory=reference_dir)
    resumed = solve("resumed", resume=saved, checkpoint_directory=directory)
    assert resumed.iterations == full.iterations == 2
    np.testing.assert_allclose(np.load(resumed.volume.path), np.load(full.volume.path), **TOLERANCE)
    np.testing.assert_allclose(resumed.residual_history, full.residual_history, **TOLERANCE)
    _assert_checkpoint_matches(_checkpoint(directory, 2, rank), _checkpoint(reference_dir, 2, rank), 2)
    assert _tree(saved.parent) == preserved


def test_single_rank_reports_checkpoint_cleanup_failure_and_requires_manual_removal(tmp_path):
    operator, data = _matrix_problem(torch.float64)
    _checkpoint_cleanup_retry_case(tmp_path, 0, 1, operator, data, "publisher")


def _publication_cleanup_worker(rank, rendezvous, directory, cleanup):
    with _parent_group(rank, rendezvous):
        _, _, data, operator = _real_problem("views")
        _checkpoint_cleanup_retry_case(Path(directory), rank, 2, operator, data, cleanup)


@GLOO
@pytest.mark.parametrize("cleanup", ["publisher", "both", "clean"])
def test_two_rank_checkpoint_publication_failure_reports_cleanup_and_allows_retry(tmp_path, cleanup):
    _run_two(_publication_cleanup_worker, tmp_path, cleanup)


def _conflict_cleanup_worker(rank, rendezvous, directory):
    with _parent_group(rank, rendezvous):
        root = Path(directory)
        _, _, data, operator = _real_problem("views")
        local = root / f"local-{rank}"
        local.mkdir()
        source = _mapped_source(local, data[operator.view_slice], rank)
        output = _mapped_output(operator, local, "fault")
        directory = root / "checkpoint"
        leftover = _checkpoint(directory, 1, 1)
        error = PermissionError("injected peer rank directory removal failure")
        with ExitStack() as stack:
            if rank == 1:
                stack.enter_context(_deny_checkpoint_removal("rmdir", leftover, error))
            record = _record_checkpoint_abort(
                lambda: _solve(operator, source, output, local, "fault", 1, checkpoint_directory=directory),
            )
        records = _finish_record(root, rank, record)
        _assert_checkpoint_cleanup_errors(records, "already exists", {leftover: error}, distributed=True)
        assert leftover.is_dir()
        _assert_group_usable(None)


@GLOO
def test_two_rank_checkpoint_conflict_preserves_existing_rank_when_peer_cleanup_fails(tmp_path):
    existing = _checkpoint(tmp_path / "checkpoint", 1, 0)
    existing.mkdir(parents=True)
    (existing / "sentinel").write_bytes(b"caller-owned rank\x00\xff")
    before = _tree(existing)
    _run_two(_conflict_cleanup_worker, tmp_path)
    assert existing.is_dir() and _tree(existing) == before


@pytest.mark.parametrize("after_removal", ["absent", "directory", "dangling-link"])
def test_checkpoint_cleanup_checks_whether_rank_path_remains(tmp_path, after_removal):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "fault")
    directory = tmp_path / "checkpoint"
    target = _checkpoint(directory, 1)
    rmdir = os.rmdir
    attempted = []

    def remove(path, *args, **kwargs):
        if not _is_checkpoint_path(path, target, kwargs.get("dir_fd")):
            return rmdir(path, *args, **kwargs)
        attempted.append(path)
        if after_removal == "directory":
            return
        rmdir(path, *args, **kwargs)
        if after_removal == "absent":
            raise FileNotFoundError("rank directory already removed")
        target.symlink_to(tmp_path / "missing")

    with _checkpoint_fault(directory, 1, 0, 1, "publish") as (original, _), _patch_fs("rmdir", remove):
        if after_removal == "absent":
            with pytest.raises(OSError) as caught:
                _solve(operator, source, output, tmp_path, "fault", 1, checkpoint_directory=directory)
            assert caught.value is original
        else:
            with pytest.raises(RuntimeError, match="checkpoint cleanup failed") as caught:
                _solve(operator, source, output, tmp_path, "fault", 1, checkpoint_directory=directory)
            assert caught.value.__cause__ is original
            assert str(original) in str(caught.value) and str(target) in str(caught.value)
    assert attempted
    assert target.exists() == (after_removal == "directory")
    assert target.is_dir() == (after_removal == "directory")
    assert target.is_symlink() == (after_removal == "dangling-link")


def _squared_norm_collectives_worker(rank, rendezvous, directory):
    from torch.utils._python_dispatch import TorchDispatchMode

    with _parent_group(rank, rendezvous):
        _, _, data, operator = _real_problem("views")
        local = data[operator.view_slice].clone()
        store = _mapped_source(Path(directory), local, rank)
        expected = float(data.square().sum())
        events = []
        all_reduce, gate = dist.all_reduce, _solver_state.solver_io_phase

        class ScalarReads(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten._local_scalar_dense.default:
                    events.append("scalar read")
                return func(*args, **(kwargs or {}))

        def reduce(tensor, *args, **kwargs):
            result = all_reduce(tensor, *args, **kwargs)
            events.append("float" if tensor.is_floating_point() else "control")
            return result

        @contextmanager
        def observe_gate(*args, **kwargs):
            with gate(*args, **kwargs):
                yield
            events.append("gate completed")

        with mock.patch.object(dist, "all_reduce", reduce), \
                mock.patch.object(_solver_state, "solver_io_phase", observe_gate), \
                mock.patch.object(_solver_state, "control_status", wraps=_solver_state.control_status) as status, \
                mock.patch.object(_solver_state, "preflight", wraps=_solver_state.preflight) as preflight:
            for return_tensor in (False, True):
                events.clear()
                with ScalarReads():
                    result = _solver_state.squared_norm(operator, local, "rays", 5, return_tensor=return_tensor)
                if return_tensor:
                    assert isinstance(result, torch.Tensor) and events == ["float"], events
                else:
                    assert isinstance(result, float) and events in (["float"], ["float", "scalar read"]), events
                np.testing.assert_allclose(float(result), expected, **TOLERANCE)
                status.assert_not_called()
                preflight.assert_not_called()

            events.clear()
            result = _solver_state.squared_norm(operator, store, "rays", 5)
        assert events[-2:] == ["gate completed", "float"], events
        assert "control" in events[:-2] and events.count("float") == 1, events
        np.testing.assert_allclose(result, expected, **TOLERANCE)


@GLOO
def test_two_rank_tensor_squared_norm_skips_io_gate_and_mapped_norm_keeps_it(tmp_path):
    _run_two(_squared_norm_collectives_worker, tmp_path)


def _resident_norm_collectives_worker(rank, rendezvous, directory, solver_name):
    with _parent_group(rank, rendezvous):
        _, _, data, operator = _real_problem("views")
        local = data[operator.view_slice].clone()
        all_reduce, norm, backproject = dist.all_reduce, solvers.squared_norm, operator.backproject
        events, norm_controls, cgls_windows = [], [], []
        backproject_end = None

        def reduce(tensor, *args, **kwargs):
            if not tensor.is_floating_point():
                events.append("control")
            return all_reduce(tensor, *args, **kwargs)

        def observe_backproject(*args, **kwargs):
            nonlocal backproject_end
            result = backproject(*args, **kwargs)
            backproject_end = len(events)
            return result

        def observe_norm(operator, value, kind, *args, **kwargs):
            assert isinstance(value, torch.Tensor)
            start = len(events)
            result = norm(operator, value, kind, *args, **kwargs)
            norm_controls.append(events[start:].count("control"))
            if solver_name == "cgls" and kwargs.get("return_tensor", False):
                events.append(kind)
                if kind == "rays" and backproject_end is not None:
                    cgls_windows.append(events[backproject_end:])
            return result

        options = dict(CONTROLS, weight=0.) if solver_name == "tv_reconstruction" else CONTROLS
        with mock.patch.object(dist, "all_reduce", reduce), \
                mock.patch.object(solvers, "squared_norm", observe_norm), \
                mock.patch.object(_solver_state, "squared_norm", observe_norm), \
                mock.patch.object(operator, "backproject", observe_backproject):
            result = getattr(diffct, solver_name)(operator, local, 2, **options)

        assert result.iterations == 2
        assert len(norm_controls) >= 2 and not any(norm_controls), norm_controls
        if solver_name == "cgls":
            assert cgls_windows == [["volume", "rays"]] * 2, cgls_windows


@GLOO
@pytest.mark.parametrize("solver_name", ["cgls", "sirt", "tv_reconstruction"])
def test_two_rank_resident_solver_norms_add_no_control_collectives(tmp_path, solver_name):
    _run_two(_resident_norm_collectives_worker, tmp_path, solver_name)


@contextmanager
def _trace_mapped_iterations(operator):
    iteration, all_reduce = solvers._cgls_into_iteration, dist.all_reduce
    traces, between_iterations = [], []
    current, in_operator = None, False

    def observe_iteration(*args, **kwargs):
        nonlocal current
        current = []
        traces.append(current)
        try:
            return iteration(*args, **kwargs)
        finally:
            current = None

    def observe_operator(name):
        operation = getattr(operator, name)

        def observe(*args, **kwargs):
            nonlocal in_operator
            previous = in_operator
            in_operator = True
            try:
                result = operation(*args, **kwargs)
            finally:
                in_operator = previous
            if current is not None:
                current.append(name)
            return result

        return observe

    def reduce(tensor, *args, **kwargs):
        if traces and not in_operator:
            bucket = current if current is not None else between_iterations
            bucket.append("float" if tensor.is_floating_point() else "control")
        return all_reduce(tensor, *args, **kwargs)

    with mock.patch.object(solvers, "_cgls_into_iteration", observe_iteration), \
            mock.patch.object(operator, FORWARD, observe_operator(FORWARD)), \
            mock.patch.object(operator, BACK, observe_operator(BACK)), \
            mock.patch.object(dist, "all_reduce", reduce):
        yield traces, between_iterations


def _mapped_collectives_worker(rank, rendezvous, directory):
    with _parent_group(rank, rendezvous):
        _, matrix, data, operator = _real_problem("views")
        root = Path(directory)
        local = root / f"local-{rank}"
        local.mkdir()
        source = _mapped_source(local, data[operator.view_slice], rank)
        output = _mapped_output(operator, local, "healthy")
        with _trace_mapped_iterations(operator) as (traces, _):
            result = _solve(operator, source, output, local, "healthy", 2)

        assert result.iterations == len(traces) == 2 and result.volume is output
        assert all(trace.count("control") <= 5 for trace in traces), traces
        expected, history, _ = _cgls_reference(matrix, data.numpy(), 2)
        expected = expected.reshape(operator.global_volume_shape)[operator.volume_slice]
        np.testing.assert_allclose(np.load(output.path), expected, **TOLERANCE)
        np.testing.assert_allclose(result.residual_history, history, **TOLERANCE)


@GLOO
def test_two_rank_mapped_cgls_iteration_uses_at_most_five_control_reductions(tmp_path):
    _run_two(_mapped_collectives_worker, tmp_path)


def _mapped_coalesced_gate_worker(rank, rendezvous, directory, failure_phase):
    with _parent_group(rank, rendezvous):
        _, _, data, operator = _real_problem("views")
        root = Path(directory)
        local = root / f"local-{rank}"
        local.mkdir()
        source = _mapped_source(local, data[operator.view_slice], rank)
        output = _mapped_output(operator, local, "fault")
        checkpoint = root / "checkpoint"
        operation, state = ("write", "p") if failure_phase == "direction-update-p" else ("read", "r")
        target = local / "fault-work" / f"{state}.npy"
        io, flush = getattr(diffct.NpyStore, operation), diffct.NpyStore.flush
        injected, later_flushes, callbacks = [], [], []
        marker = f"injected {failure_phase} I/O failure"

        def observe_io(store, *args, **kwargs):
            if rank == 1 and store.path == target and traces and BACK in traces[0] and not injected:
                injected.append(failure_phase)
                raise OSError(marker)
            return io(store, *args, **kwargs)

        def observe_flush(store, *args, **kwargs):
            if store.path == output.path and traces and BACK in traces[0]:
                later_flushes.append(True)
            return flush(store, *args, **kwargs)

        def callback(iteration, residual, volume):
            callbacks.append(iteration)

        with _trace_mapped_iterations(operator) as (traces, after_failure), \
                mock.patch.object(diffct.NpyStore, operation, observe_io), \
                mock.patch.object(diffct.NpyStore, "flush", observe_flush), \
                mock.patch.object(solvers, "save_checkpoint", wraps=solvers.save_checkpoint) as save:
            record = _observe_call(lambda: _solve(operator, source, output, local, "fault", 2,
                                                   checkpoint_directory=checkpoint, callback=callback))
        records = _finish_record(root, rank, dict(record, traces=traces, injected=injected,
                                                after_failure=after_failure,
                                                flushes=later_flushes, saves=save.call_count, callbacks=callbacks))
        _assert_rejected(records, marker)
        assert [item["injected"] for item in records] == [[], [failure_phase]], records
        for item in records:
            assert len(item["traces"]) == 1 and item["traces"][0].count("float") == 2, records
            assert "float" not in item["after_failure"], records
            assert not (item["flushes"] or item["saves"] or item["callbacks"]), records
        _assert_group_usable(None)


@GLOO
@pytest.mark.parametrize("failure_phase", ["direction-update-p", "residual-norm"])
def test_two_rank_mapped_cgls_agrees_local_failures_before_residual_reduction(tmp_path, failure_phase):
    _run_two(_mapped_coalesced_gate_worker, tmp_path, failure_phase)


POST_CLEANUP_PERMISSION_ERROR = "injected post-cleanup parent inaccessible"


@contextmanager
def _deny_checkpoint_lookup_after_removal(target, error):
    rmtree = shutil.rmtree
    target_name = str(target)
    removed = False
    denied_lookups = []

    def remove(path, *args, **kwargs):
        nonlocal removed
        result = rmtree(path, *args, **kwargs)
        if path in (target, target_name):
            removed = True
        return result

    def deny_lookup(operation):
        lookup = getattr(os, operation)

        def lookup_after_removal(path, *args, **kwargs):
            if removed and path in (target, target_name):
                denied_lookups.append(operation)
                raise error
            return lookup(path, *args, **kwargs)

        return lookup_after_removal

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(shutil, "rmtree", remove))
        for operation in ("stat", "lstat"):
            stack.enter_context(_patch_fs(operation, deny_lookup(operation)))
        yield denied_lookups


def test_single_rank_checkpoint_reports_post_cleanup_permission_error(tmp_path):
    operator, data = _matrix_problem(torch.float64)
    source = _mapped_source(tmp_path, data, 0)
    output = _mapped_output(operator, tmp_path, "fault")
    directory = tmp_path / "checkpoint"
    target = _checkpoint(directory, 1, 0)
    error = PermissionError(POST_CLEANUP_PERMISSION_ERROR)

    with _checkpoint_fault(directory, 1, 0, 1, "publish") as (original, published), \
            _deny_checkpoint_lookup_after_removal(target, error) as denied_lookups:
        record = _record_checkpoint_abort(
            lambda: _solve(operator, source, output, tmp_path, "fault", 1, checkpoint_directory=directory),
            original,
        )

    _assert_checkpoint_cleanup_errors([record], str(original), {target: error}, distributed=False)
    assert published and denied_lookups
    with pytest.raises(FileNotFoundError):
        target.lstat()


def _post_cleanup_permission_error_worker(rank, rendezvous, directory):
    with _parent_group(rank, rendezvous):
        root = Path(directory)
        _, _, data, operator = _real_problem("views")
        local = root / f"local-{rank}"
        local.mkdir()
        source = _mapped_source(local, data[operator.view_slice], rank)
        output = _mapped_output(operator, local, "fault")
        checkpoint = root / "checkpoint"
        rank_one_dir = _checkpoint(checkpoint, 1, 1)
        error = PermissionError(POST_CLEANUP_PERMISSION_ERROR)
        denied_lookups = []

        with ExitStack() as stack:
            original, published = stack.enter_context(_checkpoint_fault(checkpoint, 1, rank, 2, "publish"))
            if rank == 1:
                denied_lookups = stack.enter_context(_deny_checkpoint_lookup_after_removal(rank_one_dir, error))
            record = _record_checkpoint_abort(
                lambda: _solve(operator, source, output, local, "fault", 1, checkpoint_directory=checkpoint),
                original,
            )

        records = _finish_record(root, rank, dict(record, published=published, denied_lookups=denied_lookups))
        _assert_checkpoint_cleanup_errors(records, str(original), {rank_one_dir: error}, distributed=True)
        assert [bool(item["published"]) for item in records] == [False, True], records
        assert [bool(item["denied_lookups"]) for item in records] == [False, True], records
        with pytest.raises(FileNotFoundError):
            _checkpoint(checkpoint, 1, rank).lstat()
        _assert_group_usable(None)


@GLOO
def test_two_rank_checkpoint_reports_post_cleanup_permission_error_and_keeps_group_usable(tmp_path):
    _run_two(_post_cleanup_permission_error_worker, tmp_path)
