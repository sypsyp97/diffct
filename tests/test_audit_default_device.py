"""CPU CGLS storage stays usable with a meta default device."""

import pytest
import torch

from diffct import NpyStore, Projector, TensorStore, circular_trajectory_2d_fan
from diffct.solvers import cgls_into


def _storage(kind, path, contents):
    if kind == "tensor":
        return contents.clone()
    if kind == "tensor-store":
        return TensorStore(contents.clone())
    store = NpyStore.create(path, contents.shape, dtype=contents.dtype)
    store.write((slice(None),) * contents.ndim, contents)
    store.flush()
    return store


def _contents(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, NpyStore):
        output = NpyStore(output.path, mode="r")
    return output.read((slice(None),) * len(output.shape))


@pytest.mark.parametrize("kind", ["tensor", "tensor-store", "npy-store"])
@pytest.mark.parametrize("iterations", [0, 2])
def test_cpu_cgls_into_matches_reference_under_meta_default(tmp_path, kind, iterations):
    angles = torch.tensor([0.21, 0.94, 1.77, 2.43, 3.11], dtype=torch.float64, device="cpu")
    trajectory = circular_trajectory_2d_fan(angles, 9.0, 15.0)
    operator = Projector(trajectory, (4, 3), (5,), beam="fan", backend="torch", precision="float64",
                         volume_chunk_shape=(2, 3), view_chunk_size=2, detector_chunk_shape=(3,))
    generator = torch.Generator(device="cpu").manual_seed(971)
    measurements = torch.randn(operator.projection_shape, generator=generator, dtype=operator.dtype, device="cpu")
    reference_source = _storage(kind, tmp_path / "reference-source.npy", measurements)
    actual_source = _storage(kind, tmp_path / "meta-source.npy", measurements)
    reference_output = _storage(kind, tmp_path / "reference-output.npy", torch.full(
        operator.volume_shape, 31.0, dtype=operator.dtype, device="cpu",
    ))
    actual_output = _storage(kind, tmp_path / "meta-output.npy", torch.full(
        operator.volume_shape, -29.0, dtype=operator.dtype, device="cpu",
    ))

    previous_device = torch.get_default_device()
    try:
        torch.set_default_device(None)
        expected = cgls_into(operator, reference_source, reference_output, iterations,
                             workspace=tmp_path / "reference-work", block_elements=5, rtol=0.0, atol=0.0)
        torch.set_default_device("meta")
        actual = cgls_into(operator, actual_source, actual_output, iterations,
                           workspace=tmp_path / "meta-work", block_elements=5, rtol=0.0, atol=0.0)
    finally:
        torch.set_default_device(None if previous_device == torch.device("cpu") else previous_device)

    assert actual.volume is actual_output
    assert actual.iterations == expected.iterations == iterations
    assert len(actual.residual_history) == iterations + 1
    assert actual.residual_history == expected.residual_history
    assert actual.residual_history[0] == pytest.approx(measurements.norm().item(), rel=1e-14)
    result, reference = _contents(actual_output), _contents(reference_output)
    assert result.device.type == "cpu"
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    if iterations == 0:
        assert torch.count_nonzero(result).item() == 0
    else:
        assert torch.count_nonzero(reference).item() > 0
