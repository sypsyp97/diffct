"""Example CGLS resume binds the physical scan and measurement contents."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import diffct
from diffct.geometry import circular_trajectory_2d_parallel


BLOCK_ELEMENTS = 7


@pytest.fixture(scope="module")
def example_cgls_into():
    path = Path(__file__).absolute().parents[1] / "examples" / "_block_cgls.py"
    spec = importlib.util.spec_from_file_location("_diffct_audit_example_cgls", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.cgls_into


def _surface(u, v, view_indices, offset):
    return torch.stack((u + offset, v, torch.zeros_like(u)), dim=-1)


@pytest.fixture
def scan(monkeypatch):
    truth = torch.tensor([[.21, .53, .42, .12], [.93, .38, .77, .44], [.36, .51, .18, .64]])

    def make_operator(*, start_angle=.13, detector_offset=.19, surface=None):
        trajectory = circular_trajectory_2d_parallel(5, start_angle=start_angle, device="cpu")
        if surface is None:
            surface = diffct.ParameterizedSurface(_surface, (torch.tensor(detector_offset),))
        operator = diffct.Projector(trajectory, truth.shape, (5,), beam="parallel", backend="torch",
                                     detector_spacing=.8, voxel_spacing=.73, detector_surface=surface,
                                     view_chunk_size=2, volume_chunk_shape=(2, 2), detector_chunk_shape=(3,))
        # The example probes the native CUDA planner for its capacity report.
        # Omit that report input so the portable projector can run on CPU.
        monkeypatch.setattr(operator, "_execution_plan", lambda *args, **kwargs: None)
        return operator

    operator = make_operator()
    return make_operator, operator, truth, operator.project(truth)


def _save_second_step(solve, operator, data, tmp_path):
    checkpoints = tmp_path / "checkpoints"
    output = torch.empty(operator.volume_shape)
    result = solve(operator, data, output, 2, workspace=tmp_path / "first-work",
                   block_elements=BLOCK_ELEMENTS, checkpoint_directory=checkpoints)
    assert result is output
    saved = checkpoints / "step-000002" / "rank-00000"
    assert (saved / "metadata.json").is_file()
    return saved


def _assert_rejected_before_io(solve, operator, data, saved, tmp_path, monkeypatch, *, match):
    output_path = tmp_path / "output.npy"
    np.save(output_path, np.full(operator.volume_shape, 83., dtype=np.float32))
    before = output_path.read_bytes()
    output = diffct.NpyStore(output_path)
    workspace = tmp_path / "resume-work"
    mkdir, created, writes = Path.mkdir, [], []
    original_write = output.write

    def track_mkdir(path, *args, **kwargs):
        if path.absolute() == workspace.absolute():
            created.append(path)
        return mkdir(path, *args, **kwargs)

    def track_write(*args, **kwargs):
        writes.append(True)
        return original_write(*args, **kwargs)

    with monkeypatch.context() as observe:
        observe.setattr(Path, "mkdir", track_mkdir)
        observe.setattr(output, "write", track_write)
        with pytest.raises(ValueError, match=match):
            solve(operator, data, output, 4, workspace=workspace,
                  block_elements=BLOCK_ELEMENTS, resume=saved)

    assert not created and not workspace.exists()
    assert not writes and output_path.read_bytes() == before


@pytest.mark.parametrize("index", [(0, 0), (2, 2), (-1, -1)], ids=["first-value", "interior-value", "last-value"])
def test_example_resume_rejects_one_changed_measurement_before_writing(
    index, example_cgls_into, scan, tmp_path, monkeypatch,
):
    _, operator, _, data = scan
    data = data.double() + .125
    original_path, changed_path = tmp_path / "original.npy", tmp_path / "changed.npy"
    np.save(original_path, data.numpy())
    source = diffct.NpyStore(original_path, mode="r")
    saved = _save_second_step(example_cgls_into, operator, source, tmp_path)
    changed = data.clone()
    changed[index] = torch.nextafter(data[index], data.new_tensor(float("inf")))
    assert torch.count_nonzero(changed != data).item() == 1
    np.save(changed_path, changed.numpy())
    changed_source = diffct.NpyStore(changed_path, mode="r")
    assert changed_source.shape == source.shape and changed_source.dtype == source.dtype

    _assert_rejected_before_io(example_cgls_into, operator, changed_source, saved, tmp_path, monkeypatch,
                               match=r"(?i)measurement")


def test_example_resume_rejects_one_float32_ulp_change_before_writing(example_cgls_into, scan, tmp_path, monkeypatch):
    _, operator, _, data = scan
    original = data.to(torch.float32).numpy()
    changed = original.copy()
    index = (2, 2)
    changed[index] = np.nextafter(original[index], np.float32(np.inf))
    assert changed.shape == original.shape and changed.dtype == original.dtype == np.float32
    assert np.count_nonzero(changed != original) == 1
    saved = _save_second_step(example_cgls_into, operator, torch.from_numpy(original), tmp_path)

    _assert_rejected_before_io(example_cgls_into, operator, torch.from_numpy(changed), saved, tmp_path,
                               monkeypatch, match=r"(?i)measurement")


@pytest.mark.parametrize("change", ["trajectory", "detector-offset"])
def test_example_resume_rejects_same_shape_geometry_changes_before_writing(
    change, example_cgls_into, scan, tmp_path, monkeypatch,
):
    make_operator, operator, truth, data = scan
    saved = _save_second_step(example_cgls_into, operator, data, tmp_path)
    changed = make_operator(start_angle=.33) if change == "trajectory" else make_operator(detector_offset=-.16)
    assert changed.projection_shape == operator.projection_shape
    assert changed.volume_shape == operator.volume_shape
    assert torch.linalg.vector_norm(changed.project(truth) - data) > .01

    _assert_rejected_before_io(example_cgls_into, changed, data, saved, tmp_path, monkeypatch,
                               match=r"(?i)geometry")


def test_example_resume_rejects_changed_samples_from_the_same_surface_callable_before_writing(
    example_cgls_into, scan, tmp_path, monkeypatch,
):
    make_operator, _, truth, _ = scan
    offset = torch.tensor(.19)

    def surface(u, v):
        return torch.stack((u + offset, v, torch.zeros_like(u)), dim=-1)

    operator = make_operator(surface=surface)
    data = operator.project(truth)
    saved = _save_second_step(example_cgls_into, operator, data, tmp_path)

    # Keep the same callable and empty explicit parameter list. Only its sampled offsets change.
    offset.fill_(-.16)
    assert torch.linalg.vector_norm(operator.project(truth) - data) > .01
    _assert_rejected_before_io(example_cgls_into, operator, data, saved, tmp_path, monkeypatch,
                               match=r"(?i)geometry")


def test_example_resume_accepts_equal_values_in_another_file_and_geometry_instance(example_cgls_into, scan, tmp_path):
    make_operator, operator, _, data = scan
    first_path, second_path = tmp_path / "first.npy", tmp_path / "second.npy"
    np.save(first_path, data.numpy())
    np.save(second_path, data.numpy())
    first_source = diffct.NpyStore(first_path, mode="r")
    second_source = diffct.NpyStore(second_path, mode="r")
    full_output, resumed_output = (torch.empty(operator.volume_shape) for _ in range(2))

    full = example_cgls_into(operator, first_source, full_output, 4, workspace=tmp_path / "full-work",
                             block_elements=BLOCK_ELEMENTS)
    saved = _save_second_step(example_cgls_into, operator, first_source, tmp_path)
    resumed = example_cgls_into(make_operator(), second_source, resumed_output, 4, workspace=tmp_path / "resume-work",
                                block_elements=BLOCK_ELEMENTS, resume=saved)

    assert full is full_output and resumed is resumed_output
    torch.testing.assert_close(resumed_output, full_output, rtol=0, atol=0)


def _write_legacy_checkpoint(directory, operator, data):
    """Write the unbound version 1 format with a directly computed CGLS step."""
    first_direction = operator.backproject(data)
    q = operator.project(first_direction)
    initial_gamma = first_direction.double().square().sum().item()
    alpha = initial_gamma / q.double().square().sum().item()
    x = alpha * first_direction
    r = data - alpha * q
    s = operator.backproject(r)
    gamma = s.double().square().sum().item()
    p = s + (gamma / initial_gamma) * first_direction
    directory.mkdir()
    for name, array in {"x": x, "r": r, "s": s, "p": p, "q": q}.items():
        np.save(directory / f"{name}.npy", array.numpy(), allow_pickle=False)
    metadata = dict(schema_version=1, iteration=1, gamma=gamma,
                    global_volume_shape=list(operator.global_volume_shape),
                    local_volume_shape=list(operator.volume_shape),
                    volume_slice=[[part.start, part.stop] for part in operator.volume_slice],
                    partition=operator.partition, rank=operator.rank, world_size=operator.world_size,
                    beam=operator.beam, voxel_spacing=operator.voxel_spacing,
                    detector_spacing=list(operator.detector_spacing), detector_shape=list(operator.detector_shape),
                    projection_shape=list(operator.projection_shape), dtype="float32")
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_example_resume_rejects_legacy_unbound_checkpoint(example_cgls_into, scan, tmp_path):
    _, operator, _, data = scan
    saved = tmp_path / "legacy-checkpoint"
    _write_legacy_checkpoint(saved, operator, data)

    with pytest.raises(ValueError):
        example_cgls_into(operator, data, torch.empty(operator.volume_shape), 4,
                          workspace=tmp_path / "resume-work", block_elements=BLOCK_ELEMENTS, resume=saved)


class _MeasuredInput:
    device = torch.device("cpu")
    writable = False

    def __init__(self, tensor):
        self._data = tensor.clone()
        self.shape = tuple(tensor.shape)
        self.dtype = tensor.dtype
        self.reads = torch.zeros(self.shape, dtype=torch.int64)

    def read(self, slices):
        block = self._data[slices]
        assert block.numel() <= BLOCK_ELEMENTS
        self.reads[slices] += 1
        return block.clone()

    def write(self, slices, value, *, accumulate=False):
        raise AssertionError("the measurement store is read only")

    def flush(self):
        pass


def test_example_binding_reads_at_most_one_extra_bounded_measurement_pass(example_cgls_into, scan, tmp_path, monkeypatch):
    _, operator, _, data = scan
    original_read = diffct.NpyStore.read

    def bounded_read(store, slices):
        block = original_read(store, slices)
        assert block.numel() <= BLOCK_ELEMENTS
        return block

    monkeypatch.setattr(diffct.NpyStore, "read", bounded_read)
    assert data.numel() > BLOCK_ELEMENTS
    plain_input, checkpoint_input, resume_input, combined_input = (_MeasuredInput(data) for _ in range(4))
    output = torch.empty(operator.volume_shape)
    example_cgls_into(operator, plain_input, output, 4, workspace=tmp_path / "plain-work",
                      block_elements=BLOCK_ELEMENTS)
    assert torch.all(plain_input.reads == 1)

    saved = _save_second_step(example_cgls_into, operator, checkpoint_input, tmp_path)
    assert torch.all((checkpoint_input.reads >= 1) & (checkpoint_input.reads <= 2))

    example_cgls_into(operator, resume_input, output, 4, workspace=tmp_path / "resume-work",
                      block_elements=BLOCK_ELEMENTS, resume=saved)
    assert torch.all(resume_input.reads == 1), "resume must read every measurement exactly once"

    example_cgls_into(operator, combined_input, output, 4, workspace=tmp_path / "combined-work",
                      block_elements=BLOCK_ELEMENTS, resume=saved, checkpoint_directory=tmp_path / "next-checkpoints")
    assert torch.all(combined_input.reads == 1), "resume with checkpointing must still use one verification pass"


def test_example_binding_reads_tensor_measurements_in_bounded_blocks(example_cgls_into, scan, tmp_path, monkeypatch):
    _, operator, _, data = scan
    assert data.numel() > BLOCK_ELEMENTS
    reads = []

    def observe(block, operation):
        elements = block.numel()
        assert elements <= BLOCK_ELEMENTS, f"{operation} accessed {elements} measurement values"
        reads.append(elements)

    class ObservedTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, function, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            if function.__name__ in {"__array__", "numpy", "tolist"}:
                observe(args[0], function.__name__)
            result = super().__torch_function__(function, types, args, kwargs)
            if isinstance(result, cls):
                # Metadata views share storage. A new storage materializes values.
                for source in (*args, *kwargs.values()):
                    if (isinstance(source, cls)
                            and result.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()):
                        observe(result, function.__name__)
                        break
            return result

    original_read = diffct.TensorStore.read

    def bounded_read(store, slices):
        block = original_read(store, slices)
        if isinstance(store.tensor, ObservedTensor):
            observe(block, "TensorStore.read")
        return block

    monkeypatch.setattr(diffct.TensorStore, "read", bounded_read)
    measurements = data.as_subclass(ObservedTensor)
    saved = _save_second_step(example_cgls_into, operator, measurements, tmp_path)
    assert reads
    reads.clear()

    # The target equals the saved step, so no numerical step uses the measurements.
    output = torch.empty(operator.volume_shape)
    example_cgls_into(operator, measurements, output, 2, workspace=tmp_path / "resume-work",
                      block_elements=BLOCK_ELEMENTS, resume=saved)
    assert reads, "resume must read the tensor measurements to verify the binding"


def _check_small_block_resume(directory, block_elements):
    from tests.test_block_cgls import _example

    solve = _example("_block_cgls").cgls_into
    volume_shape = (2, 2, 3)

    def make_operator():
        trajectory = diffct.circular_trajectory_3d_parallel(3, start_angle=.13, device="cpu")
        # Keep projector reads within the solver limit even at one element.
        return diffct.Projector(
            trajectory, volume_shape, (3, 3), beam="parallel3d", backend="torch",
            precision="fast", detector_spacing=.8, voxel_spacing=.73,
            view_chunk_size=1, volume_chunk_shape=(1, 1, 1), detector_chunk_shape=(1, 1),
        )

    operator = make_operator()
    truth = torch.arange(1, 13, dtype=torch.float32).reshape(volume_shape) / 13
    measurements = operator.project(truth).numpy()
    assert block_elements < len(volume_shape)
    first_path, second_path = directory / "original.npy", directory / "copy.npy"
    np.save(first_path, measurements)
    np.save(second_path, measurements)
    source = diffct.NpyStore(first_path, mode="r")
    copied_source = diffct.NpyStore(second_path, mode="r")
    reads = {path: np.zeros(measurements.shape, dtype=np.int64) for path in (source.path, copied_source.path)}
    original_read = diffct.NpyStore.read

    def bounded_read(store, slices):
        block = original_read(store, slices)
        assert block.numel() <= block_elements, (
            f"{store.path} read {block.numel()} values with block_elements={block_elements}"
        )
        if store.path in reads:
            reads[store.path][slices] += 1
        return block

    full_path, resumed_path = directory / "full.npy", directory / "resumed.npy"
    full = diffct.NpyStore.create(full_path, volume_shape)
    partial = diffct.NpyStore.create(directory / "partial.npy", volume_shape)
    resumed = diffct.NpyStore.create(resumed_path, volume_shape)
    checkpoints = directory / "checkpoints"
    saved = checkpoints / "step-000001" / "rank-00000"
    with pytest.MonkeyPatch.context() as observe:
        # The example's capacity report calls the native planner on CPU too.
        observe.setattr(diffct.Projector, "_execution_plan", lambda *args, **kwargs: None)
        observe.setattr(diffct.NpyStore, "read", bounded_read)
        assert solve(operator, source, full, 3, workspace=directory / "full-work",
                     block_elements=block_elements) is full
        np.testing.assert_array_equal(reads[source.path], 1)
        reads[source.path].fill(0)

        assert solve(operator, source, partial, 1, workspace=directory / "first-work",
                     block_elements=block_elements, checkpoint_directory=checkpoints) is partial
        assert np.all((reads[source.path] >= 1) & (reads[source.path] <= 2))
        assert (saved / "metadata.json").is_file()

        assert solve(make_operator(), copied_source, resumed, 3, workspace=directory / "resume-work",
                     block_elements=block_elements, resume=saved) is resumed
        np.testing.assert_array_equal(reads[copied_source.path], 1)

    full_values = np.load(full_path, allow_pickle=False)
    resumed_values = np.load(resumed_path, allow_pickle=False)
    assert np.isfinite(full_values).all()
    np.testing.assert_array_equal(resumed_values, full_values)
    assert not np.array_equal(resumed_values, np.load(saved / "x.npy", allow_pickle=False))


@pytest.mark.parametrize("block_elements", [1, 2])
def test_example_resume_with_blocks_smaller_than_volume_rank(block_elements, tmp_path):
    workload = (
        "import sys; from pathlib import Path; "
        "from tests.test_audit_example_resume_binding import _check_small_block_resume; "
        "_check_small_block_resume(Path(sys.argv[1]), int(sys.argv[2]))"
    )
    try:
        child = subprocess.run(
            [sys.executable, "-c", workload, str(tmp_path), str(block_elements)],
            cwd=Path(__file__).absolute().parents[1],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True, text=True, timeout=60,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"CGLS checkpoint and resume with block_elements={block_elements} exceeded 60 seconds")
    assert child.returncode == 0, child.stdout + child.stderr
