"""Exercise rank-local user failures through the portable CT APIs."""

import json
import time
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from diffct import (ParameterizedSurface, Projector, TensorStore,
                    circular_trajectory_2d_fan, circular_trajectory_3d, fbp_into, fdk_into)
from tests._multiprocessing import spawn


GROUP_TIMEOUT = 15
REJECTION_LIMIT = 5
SENTINEL = -37.0
PARTITIONS = ("views", "space")
ANALYTICAL_OPERATIONS = ("fbp_into", "fdk_into")
VALIDATION_CLASSES = (TypeError, ValueError, RuntimeError, PermissionError, FileNotFoundError, OSError)


class SamplerFailure(Exception):
    pass


class _Fault:
    def __init__(self):
        self.error = None
        self.raised = 0

    def __call__(self):
        if self.error is not None:
            self.raised += 1
            raise self.error


class _UserStore(TensorStore):
    def __init__(self, tensor, fault, member):
        super().__init__(tensor)
        self.fault = fault
        self.member = member
        self.reads = 0
        self.writes = 0

    def _check(self, member):
        if self.member == member:
            self.fault()

    @property
    def shape(self):
        self._check("shape")
        return super().shape

    @property
    def dtype(self):
        self._check("dtype")
        return super().dtype

    @property
    def device(self):
        self._check("device")
        return super().device

    @property
    def path(self):
        self._check("path")
        return None

    @property
    def writable(self):
        self._check("writable")
        return self._writable

    @writable.setter
    def writable(self, value):
        self._writable = value

    @property
    def read(self):
        self._check("read attribute")
        return self._read_block

    def _read_block(self, slices):
        self.reads += 1
        self._check("read block")
        return super().read(slices)

    @property
    def write(self):
        self._check("write attribute")
        return self._write_block

    def _write_block(self, slices, value, *, accumulate=False):
        self._check("write block")
        super().write(slices, value, accumulate=accumulate)
        self.writes += 1

    @property
    def flush(self):
        self._check("flush attribute")
        return self._flush_output

    def _flush_output(self):
        self._check("flush call")
        super().flush()


def _surface(kind, fault, *, trainable=False, gradient_only=False):
    if kind == "legacy":
        def surface(u, v):
            fault()
            return torch.stack((u, v, 0.13 * u.square()), dim=-1)

        return surface, None

    parameter = torch.tensor(0.07, dtype=torch.float64, device="cpu", requires_grad=trainable)

    def sampler(u, v, view_indices, coefficient):
        # The data adjoint samples without recording gradients. The surface gradient needs a graph.
        if not gradient_only or torch.is_grad_enabled():
            fault()
        return torch.stack((u + coefficient * u.square(), v, 0.13 * u.square()), dim=-1)

    return ParameterizedSurface(sampler, (parameter,)), parameter


def _projector(surface=None, partition="views", *, distributed=False):
    angles = torch.tensor([0.29, 1.24, 2.52, 3.80], dtype=torch.float64, device="cpu")
    trajectory = circular_trajectory_2d_fan(angles, 9.0, 15.0)
    return Projector(trajectory, (4, 3), (3,), beam="fan", detector_surface=surface,
                     backend="torch", precision="float64", distributed=distributed,
                     partition=partition, volume_chunk_shape=(2, 3),
                     view_chunk_size=2, detector_chunk_shape=(2,))


def _store_operation(operation, partition="views", *, distributed=False):
    if operation not in ANALYTICAL_OPERATIONS:
        operator = _projector(partition=partition, distributed=distributed)
        return operator, getattr(operator, operation)

    angles = torch.tensor([0.29, 1.86, 3.43, 5.00], dtype=torch.float64, device="cpu")
    if operation == "fbp_into":
        beam, reconstruct = "fan", fbp_into
        trajectory = circular_trajectory_2d_fan(angles, 9.0, 15.0)
        volume_shape, detector_shape = (4, 3), (7,)
        beam_options = {"beam": beam}
    else:
        beam, reconstruct = "cone", fdk_into
        trajectory = circular_trajectory_3d(angles, 9.0, 15.0)
        volume_shape, detector_shape = (4, 3, 2), (7, 7)
        beam_options = {}

    options = dict(backend="torch", precision="float64", view_chunk_size=2,
                   volume_chunk_shape=(2, *volume_shape[1:]),
                   distributed=distributed, partition=partition)
    # Use public ownership shapes to allocate the local sinogram and volume stores.
    owner = Projector(trajectory, volume_shape, detector_shape, beam=beam, **options)
    return owner, partial(reconstruct, trajectory=trajectory, volume_shape=volume_shape,
                          angles=angles, **options, **beam_options)


def _data(operator, operation, seed):
    is_project = operation.startswith("project")
    input_shape = operator.volume_shape if is_project else operator.projection_shape
    output_shape = operator.projection_shape if is_project else operator.volume_shape
    generator = torch.Generator(device="cpu").manual_seed(seed)
    value = torch.randn(input_shape, generator=generator, dtype=operator.dtype, device="cpu")
    output = torch.full(output_shape, SENTINEL, dtype=operator.dtype, device="cpu")
    return value, output


def _call(operator, operation, value, output):
    function = getattr(operator, operation)
    if operation.endswith("_into"):
        assert function(value, output) is output
        return output
    return function(value)


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@contextmanager
def _observe_numerics():
    work = []

    def has_float_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.is_floating_point()
        if isinstance(value, (tuple, list)):
            return any(has_float_tensor(item) for item in value)
        return False

    def observe(label, function):
        def observed(*args, **kwargs):
            if has_float_tensor(args) or has_float_tensor(tuple(kwargs.values())):
                work.append(label)
            return function(*args, **kwargs)

        return observed

    with ExitStack() as patches:
        for name in ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter",
                     "reduce_scatter_tensor", "broadcast"):
            patches.enter_context(patch.object(dist, name, observe(name, getattr(dist, name))))
        yield work


def _run_two(worker, tmp_path, *args):
    assert dist.is_available() and dist.is_gloo_available(), "admission tests require Gloo"
    rendezvous = (tmp_path / "rendezvous").absolute().as_uri()
    context = spawn(_gloo_worker, args=(rendezvous, str(tmp_path), worker, args), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=1):
            assert time.monotonic() < deadline, "admission workers exceeded 60 seconds"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def _gloo_worker(rank, rendezvous, directory, worker, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=GROUP_TIMEOUT))
    try:
        worker(rank, Path(directory), *args)
    finally:
        dist.destroy_process_group()


def _assert_collective_rejection(rank, directory, request, fault, original, *, validation):
    fault.error = original if rank == 0 else None
    with (_observe_numerics() if validation and rank == 1 else nullcontext([])) as work:
        started = time.monotonic()
        try:
            request()
        except Exception as err:
            record = dict(error=type(err).__name__, message=str(err),
                          same_class=type(err) is type(original),
                          original_or_cause=err is original or err.__cause__ is original)
        else:
            record = dict(error=None)
        elapsed = time.monotonic() - started
    fault.error = None
    record.update(elapsed=elapsed, work=work, raised=fault.raised)
    paths = [directory / f"rank-{peer}.json" for peer in range(2)]
    pending = paths[rank].with_suffix(".tmp")
    pending.write_text(json.dumps(record), encoding="utf-8")
    pending.replace(paths[rank])
    # Keep both ranks alive until their API calls return or hit the Gloo deadline.
    deadline = time.monotonic() + GROUP_TIMEOUT + REJECTION_LIMIT
    while not all(path.exists() for path in paths):
        assert time.monotonic() < deadline, "peer did not complete its bounded admission attempt"
        time.sleep(0.01)

    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert records[0]["raised"] > 0 and records[1]["raised"] == 0, records
    for observed in records:
        assert observed["elapsed"] < REJECTION_LIMIT, records
        assert observed["error"] is not None, records
        assert str(original) in observed["message"], records
        if validation and type(original) in VALIDATION_CLASSES:
            assert observed["same_class"], records
    assert records[0]["original_or_cause"], records
    if validation:
        assert not records[1]["work"], records

    value = torch.tensor(rank + 1, dtype=torch.int64, device="cpu")
    dist.all_reduce(value)
    assert value.item() == 3


def _surface_worker(rank, directory, partition, kind, operation, error_type):
    fault = _Fault()
    surface, _ = _surface(kind, fault)
    make_operator = partial(_projector, surface, partition, distributed=True)
    original = error_type(f"rank 0 {kind} surface failed in {operation}")
    if operation == "construct":
        _assert_collective_rejection(rank, directory, make_operator, fault, original, validation=True)
        operator = make_operator()
        operation = "project"
    else:
        operator = make_operator()
        value, output = _data(operator, operation, 211)
        _assert_collective_rejection(rank, directory, partial(_call, operator, operation, value, output),
                                     fault, original, validation=True)
        assert (output == SENTINEL).all()

    fresh_surface, _ = _surface(kind, _Fault())
    fresh = _projector(fresh_surface, partition, distributed=True)
    value, output = _data(operator, operation, 215)
    actual = _call(operator, operation, value, output)
    expected = _call(fresh, operation, value.clone(), torch.empty_like(output))
    _assert_same_bits(actual, expected)


@pytest.mark.parametrize("partition", PARTITIONS)
@pytest.mark.parametrize("kind,operation,error_type", [
    ("legacy", "construct", KeyError),
    ("parameterized", "construct", OSError),
    ("legacy", "project", ZeroDivisionError),
    ("parameterized", "project", SamplerFailure),
    ("legacy", "backproject", OSError),
    ("parameterized", "backproject", KeyError),
    ("legacy", "project_into", SamplerFailure),
    ("parameterized", "project_into", ZeroDivisionError),
    ("legacy", "backproject_into", AttributeError),
    ("parameterized", "backproject_into", FileNotFoundError),
])
def test_surface_exceptions_reject_every_rank_and_allow_recovery(tmp_path, partition, kind,
                                                                operation, error_type):
    _run_two(_surface_worker, tmp_path, partition, kind, operation, error_type)


def _store_worker(rank, directory, partition, operation, side, member, error_type, validation):
    operator, call = _store_operation(operation, partition, distributed=True)
    fault = _Fault()
    value, output = _data(operator, operation, 421)
    source = _UserStore(value, fault, member if side == "input" else None)
    sink = _UserStore(output, fault, member if side == "output" else None)
    original = error_type(f"rank 0 {side} store failed at {member} in {operation}")
    _assert_collective_rejection(rank, directory, partial(call, source, sink), fault, original,
                                 validation=validation)
    if validation:
        assert source.reads == 0 and sink.writes == 0 and (output == SENTINEL).all()

    fresh, fresh_call = _store_operation(operation, partition, distributed=True)
    next_value, next_output = _data(fresh, operation, 431)
    value.copy_(next_value)
    output.fill_(-SENTINEL)
    writes_before_retry = sink.writes
    assert call(source, sink) is sink
    assert sink.writes > writes_before_retry
    assert fresh_call(next_value, next_output) is next_output
    _assert_same_bits(output, next_output)


@pytest.mark.parametrize("partition", PARTITIONS)
@pytest.mark.parametrize("operation,side,member,error_type", [
    ("project_into", "input", "shape", KeyError),
    ("project_into", "output", "dtype", OSError),
    ("project_into", "input", "device", OSError),
    ("backproject_into", "output", "path", FileNotFoundError),
    ("backproject_into", "input", "read attribute", SamplerFailure),
    ("project_into", "input", "shape", TypeError),
    ("project_into", "output", "dtype", ValueError),
    ("backproject_into", "output", "write attribute", RuntimeError),
    ("backproject_into", "output", "writable", PermissionError),
    ("project_into", "output", "flush attribute", SamplerFailure),
])
def test_store_attribute_exceptions_reject_every_rank_before_io(tmp_path, partition, operation, side,
                                                               member, error_type):
    _run_two(_store_worker, tmp_path, partition, operation, side, member, error_type, True)


@pytest.mark.parametrize("partition", PARTITIONS)
@pytest.mark.parametrize("operation", ANALYTICAL_OPERATIONS)
@pytest.mark.parametrize("side,member,error_type", [
    ("input", "shape", KeyError),
    ("output", "writable", ZeroDivisionError),
])
def test_analytical_store_validation_rejects_every_rank_and_allows_recovery(
        tmp_path, partition, operation, side, member, error_type):
    _run_two(_store_worker, tmp_path, partition, operation, side, member, error_type, True)


@pytest.mark.parametrize("partition,operation,side,member,error_type", [
    ("space", "project_into", "input", "read block", OSError),
    ("views", "backproject_into", "input", "read block", OSError),
    ("views", "backproject_into", "input", "read block", AttributeError),
    ("space", "project_into", "output", "write block", SamplerFailure),
    ("views", "backproject_into", "output", "flush call", ZeroDivisionError),
    ("views", "fbp_into", "input", "read block", SamplerFailure),
    ("views", "fdk_into", "output", "write block", ZeroDivisionError),
])
def test_store_io_exceptions_reject_every_rank_and_allow_recovery(
        tmp_path, partition, operation, side, member, error_type):
    _run_two(_store_worker, tmp_path, partition, operation, side, member, error_type, False)


def _training_loss(operator, operation, seed):
    value, _ = _data(operator, operation, seed)
    value.requires_grad_()
    result = getattr(operator, operation)(value)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    weights = torch.randn(result.shape, generator=generator, dtype=result.dtype, device="cpu")
    replicas = operator.space_world_size if operation == "project" else operator.view_world_size
    return (result * weights).sum() / replicas, value, result.detach()


def _backward_worker(rank, directory, partition, operation, error_type, gradient_only):
    fault = _Fault()
    surface, parameter = _surface("parameterized", fault, trainable=True, gradient_only=gradient_only)
    operator = _projector(surface, partition, distributed=True)
    loss, _, _ = _training_loss(operator, operation, 617)
    phase = "surface gradient" if gradient_only else "data adjoint"
    original = error_type(f"rank 0 sampler failed in {operation} backward {phase}")
    _assert_collective_rejection(rank, directory, loss.backward, fault, original, validation=False)

    fresh_surface, fresh_parameter = _surface("parameterized", _Fault(), trainable=True)
    fresh = _projector(fresh_surface, partition, distributed=True)
    parameter.grad = None
    actual_loss, actual_value, actual_result = _training_loss(operator, operation, 619)
    expected_loss, expected_value, expected_result = _training_loss(fresh, operation, 619)
    actual_loss.backward()
    expected_loss.backward()
    assert torch.isfinite(fresh_parameter.grad) and fresh_parameter.grad.abs() > 0
    _assert_same_bits(actual_result, expected_result)
    _assert_same_bits(actual_value.grad, expected_value.grad)
    _assert_same_bits(parameter.grad.reshape(1), fresh_parameter.grad.reshape(1))


@pytest.mark.parametrize("partition", PARTITIONS)
@pytest.mark.parametrize("operation,error_type", [("project", SamplerFailure), ("backproject", OSError)])
@pytest.mark.parametrize("gradient_only", [False, True], ids=["data-adjoint", "surface-gradient"])
def test_trainable_sampler_exceptions_reject_every_rank_in_backward(
        tmp_path, partition, operation, error_type, gradient_only):
    _run_two(_backward_worker, tmp_path, partition, operation, error_type, gradient_only)


def _single_process_request(phase, fault):
    if phase == "constructor":
        surface, _ = _surface("legacy", fault)
        return partial(_projector, surface)
    if phase == "sampler":
        surface, _ = _surface("parameterized", fault)
        operator = _projector(surface)
        value, _ = _data(operator, "project", 721)
        return partial(operator.project, value)
    if phase == "backward":
        surface, _ = _surface("parameterized", fault, trainable=True)
        operator = _projector(surface)
        loss, _, _ = _training_loss(operator, "backproject", 727)
        return loss.backward
    operation = phase if phase in ANALYTICAL_OPERATIONS else "backproject_into"
    operator, call = _store_operation(operation)
    value, output = _data(operator, operation, 733)
    if phase == "fbp_into":
        return partial(call, _UserStore(value, fault, "shape"), output)
    if phase == "fdk_into":
        return partial(call, value, _UserStore(output, fault, "writable"))
    if phase == "store read":
        return partial(call, _UserStore(value, fault, "read block"), output)
    return partial(call, _UserStore(value, fault, "read attribute"), output)


@pytest.mark.parametrize("phase,error_type", [
    ("constructor", KeyError), ("sampler", OSError),
    ("store", ZeroDivisionError), ("backward", SamplerFailure),
    ("constructor", ValueError), ("store", PermissionError),
    ("store read", AttributeError), ("store read", SamplerFailure),
    ("fbp_into", ValueError), ("fdk_into", OSError),
])
def test_single_process_raises_original_exception_instance(phase, error_type):
    fault = _Fault()
    request = _single_process_request(phase, fault)
    original = error_type(f"caller exception in {phase}")
    fault.error = original
    with pytest.raises(error_type) as caught:
        request()
    assert type(caught.value) is error_type and caught.value is original


@pytest.mark.parametrize("phase", ["constructor", "sampler", "store", "store read", "backward",
                                   *ANALYTICAL_OPERATIONS])
@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_single_process_does_not_convert_base_exceptions(phase, error_type):
    fault = _Fault()
    request = _single_process_request(phase, fault)
    original = error_type(f"caller interruption in {phase}")
    fault.error = original
    with pytest.raises(error_type) as caught:
        request()
    assert caught.value is original


@pytest.mark.parametrize("kind", ["legacy", "parameterized"])
def test_healthy_axis_aligned_surface_matches_exact_row_sums(kind):
    def flat(u, v):
        return torch.stack((u, v, torch.zeros_like(u)), dim=-1)

    def sampler(u, v, view_indices):
        return flat(u, v)

    surface = flat if kind == "legacy" else ParameterizedSurface(sampler)
    trajectory = tuple(torch.tensor(frame, dtype=torch.float64, device="cpu").repeat(2, 1)
                       for frame in ([1., 0.], [0., 0.], [0., 1.]))
    operator = Projector(trajectory, (4, 3), (4,), beam="parallel", detector_surface=surface,
                         backend="torch", precision="float64", volume_chunk_shape=(2, 2),
                         view_chunk_size=1, detector_chunk_shape=(2,))
    generator = torch.Generator(device="cpu").manual_seed(941)
    for operation in ("project", "project_into", "backproject", "backproject_into"):
        is_project = operation.startswith("project")
        input_shape = operator.volume_shape if is_project else operator.projection_shape
        value = torch.randint(1, 10, input_shape, generator=generator, device="cpu").to(operator.dtype)
        if is_project:
            expected = value.sum(dim=1).expand(operator.projection_shape)
        else:
            expected = value.sum(dim=0).unsqueeze(1).expand(operator.volume_shape)
        actual = _call(operator, operation, value, torch.full_like(expected, SENTINEL))
        _assert_same_bits(actual, expected)
