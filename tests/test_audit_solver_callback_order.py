"""Callback order, residuals, and resumable state through the solver API."""

from datetime import timedelta
import json
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.distributed as dist

import diffct
from diffct.geometry import circular_trajectory_2d_parallel
from tests.test_execution_features import _tv_oracle
from tests.test_solver_api import _MatrixOperator, _checkpoint
from tests.test_solver_collective_failures import _run_two


SOLVERS = {"sirt": dict(relaxation=.55), "tv_reconstruction": dict(weight=.11, lr=.037)}
TOLERANCE = dict(rtol=3e-5, atol=3e-6)


def _solve(name, operator, data, iterations, **options):
    settings = dict(rtol=0., atol=0.) | SOLVERS[name] | options
    return getattr(diffct, name)(operator, data, iterations, **settings)


def _matrix_projection(matrix, volume, data):
    return (matrix @ volume.detach().flatten()).reshape_as(data)


def _norm(residual):
    return torch.linalg.vector_norm(residual.double()).item()


def _change_volume(iteration, volume):
    volume.mul_(1. - .06 * iteration).add_(.025 * iteration)


@pytest.fixture
def matrix_problem():
    operator = _MatrixOperator()
    truth = torch.tensor([[.31, .75, 1.10], [.20, .15, .90]])
    data = (operator.matrix @ truth.flatten()).reshape(operator.projection_shape)
    return operator, data, truth


@pytest.mark.parametrize("name", SOLVERS)
def test_callback_runs_before_checkpoint_and_history_uses_the_mutated_volume(name, matrix_problem, tmp_path):
    operator, data, _ = matrix_problem
    directory = tmp_path / "checkpoints"
    publication, callback_norms, expected_callback_norms, volumes, steps = [], [], [], [], []

    def callback(iteration, residual, volume):
        steps.append(iteration)
        publication.append((
            (_checkpoint(directory, iteration - 1) / "metadata.json").is_file(),
            (_checkpoint(directory, iteration) / "metadata.json").is_file(),
        ))
        callback_norms.append(residual)
        expected_callback_norms.append(_norm(data - _matrix_projection(operator.matrix, volume, data)))
        _change_volume(iteration, volume)
        volumes.append(volume.clone())

    result = _solve(name, operator, data, 3, callback=callback, checkpoint_directory=directory)
    assert steps == [1, 2, 3]
    assert publication == [(False, False), (True, False), (True, False)]
    np.testing.assert_allclose(callback_norms, expected_callback_norms, **TOLERANCE)
    expected_history = [_norm(data), *(
        _norm(data - _matrix_projection(operator.matrix, volume, data)) for volume in volumes
    )]
    np.testing.assert_allclose(result.residual_history, expected_history, **TOLERANCE)
    torch.testing.assert_close(result.volume, volumes[-1], rtol=0, atol=0)
    for iteration, volume in enumerate(volumes, 1):
        saved = _checkpoint(directory, iteration)
        restored = _solve(name, operator, data, iteration, resume=saved)
        assert restored.iterations == iteration
        torch.testing.assert_close(restored.volume, volume, rtol=0, atol=0)
        assert restored.residual_history == result.residual_history[:iteration + 1]


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("make_exact", [True, False], ids=["reach-tolerance", "leave-tolerance"])
def test_convergence_uses_the_post_callback_residual(name, make_exact, matrix_problem):
    operator, data, truth = matrix_problem
    tolerance = 1e-6
    if not make_exact:
        one_step = _solve(name, operator, data, 1)
        before = _norm(data - _matrix_projection(operator.matrix, one_step.volume, data))
        assert before < _norm(data)
        tolerance = (before + _norm(data)) / 2
    steps = []

    def callback(iteration, residual, volume):
        steps.append(iteration)
        if iteration == 1:
            if make_exact:
                assert residual > tolerance
                volume.copy_(truth)
            else:
                assert residual < tolerance
                volume.zero_()

    result = _solve(name, operator, data, 2, callback=callback, atol=tolerance)
    if make_exact:
        assert steps == [1] and result.iterations == 1
        assert result.converged and result.reason == "residual tolerance reached"
        assert result.residual_history[-1] <= tolerance
        torch.testing.assert_close(result.volume, truth, rtol=0, atol=0)
    else:
        assert steps == [1, 2] and result.iterations == 2
        np.testing.assert_allclose(result.residual_history[1], _norm(data), **TOLERANCE)


@pytest.mark.parametrize("name", SOLVERS)
def test_post_callback_convergence_requires_the_relative_tolerance(name, matrix_problem):
    operator, data, truth = matrix_problem
    measurement_norm = _norm(data)
    atol, rtol = measurement_norm / 16, .125
    threshold = atol + rtol * measurement_norm
    target = truth * .84375
    expected = _norm(data - _matrix_projection(operator.matrix, target, data))
    assert max(atol, rtol * measurement_norm) < expected < threshold

    steps = []

    def callback(iteration, residual, volume):
        steps.append(iteration)
        if iteration == 1:
            assert residual > threshold
            volume.copy_(target)

    result = _solve(name, operator, data, 3, callback=callback, atol=atol, rtol=rtol)
    assert steps == [1] and result.iterations == 1
    assert result.converged and result.reason == "residual tolerance reached"
    torch.testing.assert_close(result.volume, target, rtol=0, atol=0)
    np.testing.assert_allclose(result.residual_history, [measurement_norm, expected], **TOLERANCE)


@pytest.mark.parametrize("name", SOLVERS)
def test_operator_only_callback_changes_history_and_reaches_tolerance(name, matrix_problem):
    operator, data, _ = matrix_problem
    tolerance = 1e-5
    volumes = []

    def callback(iteration, residual, volume):
        volumes.append(volume.clone())
        if iteration == 1:
            projection = _matrix_projection(operator.matrix, volume, data)
            assert _norm(data - projection) > tolerance
            operator.matrix.mul_((data / projection).flatten().unsqueeze(1))

    result = _solve(name, operator, data, 3, callback=callback, atol=tolerance)
    expected = _norm(data - _matrix_projection(operator.matrix, volumes[0], data))
    assert expected <= tolerance
    np.testing.assert_allclose(result.residual_history[1], expected, **TOLERANCE)
    assert len(volumes) == result.iterations == 1
    assert result.converged and result.reason == "residual tolerance reached"
    torch.testing.assert_close(result.volume, volumes[0], rtol=0, atol=0)


@pytest.mark.parametrize("name", SOLVERS)
def test_callback_false_at_an_exact_solution_checkpoints_the_returned_state(name, matrix_problem, tmp_path):
    operator, data, truth = matrix_problem
    tolerance = 1e-6

    def callback(iteration, residual, volume):
        assert residual > tolerance
        volume.copy_(truth)
        return False

    result = _solve(name, operator, data, 3, callback=callback, atol=tolerance, checkpoint_directory=tmp_path)
    assert result.iterations == 1
    assert result.reason == "callback stopped"
    torch.testing.assert_close(result.volume, truth, rtol=0, atol=0)
    expected = _norm(data - _matrix_projection(operator.matrix, result.volume, data))
    assert expected <= tolerance
    np.testing.assert_allclose(result.residual_history, [_norm(data), expected], **TOLERANCE)
    restored = _solve(name, operator, data, 1, atol=tolerance, resume=_checkpoint(tmp_path, 1))
    assert restored.iterations == result.iterations
    torch.testing.assert_close(restored.volume, result.volume, rtol=0, atol=0)
    assert restored.residual_history == result.residual_history


@pytest.mark.parametrize("name", SOLVERS)
def test_callback_false_checkpoints_the_changed_nonzero_residual(name, matrix_problem, tmp_path):
    operator, data, truth = matrix_problem
    target = truth * .875
    before = []

    def callback(iteration, residual, volume):
        before.append(_norm(data - _matrix_projection(operator.matrix, volume, data)))
        volume.copy_(target)
        return False

    result = _solve(name, operator, data, 3, callback=callback, checkpoint_directory=tmp_path)
    assert result.iterations == 1 and len(before) == 1
    assert result.reason == "callback stopped"
    torch.testing.assert_close(result.volume, target, rtol=0, atol=0)
    expected = _norm(data - _matrix_projection(operator.matrix, result.volume, data))
    assert 0 < expected < before[0]
    np.testing.assert_allclose(result.residual_history, [_norm(data), expected], **TOLERANCE)

    restored = _solve(name, operator, data, 1, resume=_checkpoint(tmp_path, 1))
    assert restored.iterations == result.iterations
    torch.testing.assert_close(restored.volume, result.volume, rtol=0, atol=0)
    assert restored.residual_history == result.residual_history


@pytest.mark.parametrize("name", SOLVERS)
def test_raising_callback_leaves_only_the_previous_step_resumable(name, matrix_problem, tmp_path):
    operator, data, _ = matrix_problem
    saved_volumes = []

    class CallbackError(Exception):
        pass

    def callback(iteration, residual, volume):
        _change_volume(iteration, volume)
        if iteration == 2:
            raise CallbackError("callback failed at step two")
        saved_volumes.append(volume.clone())

    with pytest.raises(CallbackError, match="callback failed at step two"):
        _solve(name, operator, data, 3, callback=callback, checkpoint_directory=tmp_path)

    assert not (_checkpoint(tmp_path, 2) / "metadata.json").exists()
    assert len(saved_volumes) == 1
    restored = _solve(name, operator, data, 1, resume=_checkpoint(tmp_path, 1))
    assert restored.iterations == 1
    torch.testing.assert_close(restored.volume, saved_volumes[0], rtol=0, atol=0)
    expected = _norm(data - _matrix_projection(operator.matrix, saved_volumes[0], data))
    np.testing.assert_allclose(restored.residual_history, [_norm(data), expected], **TOLERANCE)


@pytest.mark.parametrize("name", SOLVERS)
def test_mutating_callback_has_the_same_trajectory_after_resume(name, matrix_problem, tmp_path):
    operator, data, _ = matrix_problem
    observed = {"full": [], "split": []}

    def record(run):
        def callback(iteration, residual, volume):
            _change_volume(iteration, volume)
            observed[run].append((iteration, volume.clone()))
        return callback

    full = _solve(name, operator, data, 5, callback=record("full"))
    partial = _solve(name, operator, data, 2, callback=record("split"), checkpoint_directory=tmp_path)
    resumed = _solve(name, operator, data, 5, callback=record("split"), resume=_checkpoint(tmp_path, 2))

    assert partial.iterations == 2 and resumed.iterations == full.iterations == 5
    assert [step for step, _ in observed["full"]] == [1, 2, 3, 4, 5]
    assert [step for step, _ in observed["split"]] == [1, 2, 3, 4, 5]
    for (_, uninterrupted), (_, split) in zip(observed["full"], observed["split"]):
        torch.testing.assert_close(split, uninterrupted, **TOLERANCE)
    torch.testing.assert_close(resumed.volume, full.volume, **TOLERANCE)
    np.testing.assert_allclose(resumed.residual_history, full.residual_history, **TOLERANCE)


@pytest.mark.parametrize("name", SOLVERS)
def test_callback_preserves_sirt_normalizers_and_tv_adam_moments(name, matrix_problem):
    operator, data, _ = matrix_problem
    matrix = operator.matrix.clone()
    x = torch.zeros(operator.volume_shape)
    observed, expected = [], []

    def callback(iteration, residual, volume):
        _change_volume(iteration, volume)
        operator.matrix.mul_(1. + .1 * iteration)
        observed.append(volume.clone())

    if name == "sirt":
        row_sum, column_sum = matrix.sum(1), matrix.sum(0)
        for iteration in range(1, 4):
            residual = data.flatten() - matrix @ x.flatten()
            update = matrix.T @ (residual / row_sum) / column_sum
            x = (x + .55 * update.reshape_as(x)).clamp_min(0)
            _change_volume(iteration, x)
            matrix.mul_(1. + .1 * iteration)
            expected.append(x.clone())
    else:
        x.requires_grad_()
        adam = torch.optim.Adam([x], lr=.037)
        for iteration in range(1, 4):
            adam.zero_grad()
            residual = matrix @ x.flatten() - data.flatten()
            loss = .5 * residual.square().mean() + .11 * _tv_oracle(x, operator.voxel_spacing)
            loss.backward()
            adam.step()
            with torch.no_grad():
                x.clamp_(min=0)
                _change_volume(iteration, x)
                matrix.mul_(1. + .1 * iteration)
                expected.append(x.detach().clone())

    result = _solve(name, operator, data, 3, callback=callback)
    assert len(observed) == len(expected) == result.iterations == 3
    for actual, reference in zip(observed, expected):
        torch.testing.assert_close(actual, reference, **TOLERANCE)
    np.testing.assert_allclose(result.residual_history[-1],
                               _norm(data - _matrix_projection(matrix, expected[-1], data)), **TOLERANCE)


def _operator_call_counts(name, operator, data, iterations, **settings):
    with (
        mock.patch.object(operator, "project", wraps=operator.project) as project,
        mock.patch.object(operator, "project_into", wraps=operator.project_into) as project_into,
        mock.patch.object(operator, "backproject", wraps=operator.backproject) as backproject,
        mock.patch.object(operator, "backproject_into", wraps=operator.backproject_into) as backproject_into,
    ):
        result = _solve(name, operator, data, iterations, **settings)
    assert result.iterations == iterations
    return project.call_count + project_into.call_count, backproject.call_count + backproject_into.call_count


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("mode", ["no-callback", "observing-callback", "mutating-callback"])
def test_callback_preserves_operator_call_budget(name, mode, matrix_problem):
    _, data, _ = matrix_problem
    callbacks = {
        "no-callback": None,
        "observing-callback": lambda iteration, residual, volume: None,
        "mutating-callback": lambda iteration, residual, volume: _change_volume(iteration, volume),
    }
    callback = callbacks[mode]
    projections_per_step = 1 if callback is None else 2
    setup_calls = int(name == "sirt")  # The SIRT row and column normalizers.
    previous_projections = previous_backprojections = 0
    for iteration in range(1, 4):
        projections, backprojections = _operator_call_counts(
            name, _MatrixOperator(), data, iteration, callback=callback,
        )
        setup = setup_calls if iteration == 1 else 0
        calls = projections - previous_projections, backprojections - previous_backprojections
        assert calls == (projections_per_step + setup, 1 + setup), f"operator calls at iteration {iteration}"
        previous_projections, previous_backprojections = projections, backprojections


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("with_callback", [False, True], ids=["no-callback", "mutating-callback"])
def test_resume_preserves_operator_call_budget_for_each_iteration(name, with_callback, matrix_problem, tmp_path):
    operator, data, _ = matrix_problem

    def mutate(iteration, residual, volume):
        _change_volume(iteration, volume)

    callback = mutate if with_callback else None
    partial = _solve(name, operator, data, 2, callback=callback, checkpoint_directory=tmp_path)
    assert partial.iterations == 2
    saved = _checkpoint(tmp_path, 2)

    # Adjacent targets isolate a step without inserting a callback into the no-callback run.
    expected_projections = ((2, 3), (2,), (2,)) if with_callback else ((2,), (1,), (1,))
    previous_projections = previous_backprojections = 0
    for iteration, allowed in enumerate(expected_projections, start=3):
        projections, backprojections = _operator_call_counts(
            name, operator, data, iteration, resume=saved, callback=callback,
        )
        assert projections - previous_projections in allowed, f"projection count at iteration {iteration}"
        assert backprojections - previous_backprojections == 1, f"backprojection count at iteration {iteration}"
        previous_projections, previous_backprojections = projections, backprojections


@pytest.mark.parametrize("name", SOLVERS)
def test_without_callback_matches_an_exact_identity_projection_reference(name):
    operator = _MatrixOperator()
    voxels = math.prod(operator.volume_shape)
    operator.matrix.zero_()
    operator.matrix[:voxels].fill_diagonal_(1.)
    data = torch.zeros(operator.projection_shape)
    data.flatten()[:voxels].fill_(.75)
    expected = torch.zeros(operator.volume_shape)
    history = [math.sqrt(voxels * .75 ** 2)]

    if name == "tv_reconstruction":
        expected.requires_grad_()
        adam = torch.optim.Adam([expected], lr=.037)
    for step in range(1, 4):
        if name == "sirt":
            expected.fill_(.75 * (1. - 2. ** -step))
        else:
            expected.grad = (expected.detach() - .75) / data.numel()
            adam.step()
        error = (.75 - expected.detach()[0, 0]).item()
        history.append(math.sqrt(voxels * error ** 2))

    settings = dict(relaxation=.5) if name == "sirt" else dict(weight=0.)
    actual = _solve(name, operator, data, 3, **settings)
    assert actual.iterations == 3
    assert torch.equal(actual.volume.view(torch.int32), expected.detach().view(torch.int32))
    assert actual.residual_history == history


def test_tv_without_callback_matches_a_general_matrix_adam_recurrence():
    operator = _MatrixOperator(dtype=torch.float64)
    matrix = operator.matrix.numpy()
    truth = np.array([.31, .75, 1.10, .20, .15, .90])
    measurements = matrix @ truth
    initial = np.array([[.08, .17, .12], [.16, .11, .21]])
    x = initial.copy()
    spacing = operator.voxel_spacing
    weight, lr = .11, .037
    beta1, beta2 = .9, .999
    first_moment = np.zeros_like(x)
    second_moment = np.zeros_like(x)
    residual = matrix @ x.ravel() - measurements
    history = [np.linalg.norm(residual)]

    for iteration in range(1, 5):
        dy, dx = np.diff(x, axis=0) / spacing, np.diff(x, axis=1) / spacing
        magnitude = np.sqrt(np.pad(dy, ((0, 1), (0, 0))) ** 2 + np.pad(dx, ((0, 0), (0, 1))) ** 2 + 1e-6)
        vertical_flux = dy / magnitude[:-1, :] / spacing
        horizontal_flux = dx / magnitude[:, :-1] / spacing
        tv_gradient = np.zeros_like(x)
        tv_gradient[:-1, :] -= vertical_flux
        tv_gradient[1:, :] += vertical_flux
        tv_gradient[:, :-1] -= horizontal_flux
        tv_gradient[:, 1:] += horizontal_flux
        gradient = (matrix.T @ residual).reshape(x.shape) / measurements.size + weight * tv_gradient / x.size

        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = beta2 * second_moment + (1 - beta2) * gradient ** 2
        corrected_first = first_moment / (1 - beta1 ** iteration)
        corrected_second = second_moment / (1 - beta2 ** iteration)
        x = np.maximum(0., x - lr * corrected_first / (np.sqrt(corrected_second) + 1e-8))
        residual = matrix @ x.ravel() - measurements
        history.append(np.linalg.norm(residual))

    data = torch.from_numpy(measurements.reshape(operator.projection_shape))
    actual = _solve("tv_reconstruction", operator, data, 4, weight=weight, lr=lr, x0=torch.from_numpy(initial))
    assert actual.iterations == 4
    np.testing.assert_allclose(actual.volume.numpy(), x, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(actual.residual_history, history, rtol=2e-12, atol=2e-13)


@pytest.mark.parametrize("name", ["cgls", "cgls_into"])
def test_cgls_still_publishes_checkpoint_before_rejecting_callback_mutation(name, matrix_problem, tmp_path):
    operator, data, _ = matrix_problem
    directory = tmp_path / "checkpoints"
    observed = []

    def solve(iterations, label, **options):
        settings = dict(rtol=0., atol=0., **options)
        if name == "cgls":
            return diffct.cgls(operator, data, iterations, **settings)
        output = torch.empty(operator.volume_shape)
        return diffct.cgls_into(operator, data, output, iterations, workspace=tmp_path / label,
                                block_elements=5, **settings)

    def callback(iteration, residual, volume):
        assert (_checkpoint(directory, iteration) / "metadata.json").is_file()
        observed.append(volume.clone())
        volume[0, 0].add_(.25)

    with pytest.raises(ValueError, match="(?i)read.only"):
        solve(3, "rejected", callback=callback, checkpoint_directory=directory)

    assert len(observed) == 1
    assert not (_checkpoint(directory, 2) / "metadata.json").exists()
    saved = _checkpoint(directory, 1)
    restored = solve(1, "restored", resume=saved)
    torch.testing.assert_close(restored.volume, observed[0], rtol=0, atol=0)
    full = solve(3, "full")
    resumed = solve(3, "resumed", resume=saved)
    assert resumed.iterations == full.iterations == 3
    torch.testing.assert_close(resumed.volume, full.volume, rtol=0, atol=0)
    assert resumed.residual_history == full.residual_history


def _gloo_problem(*, distributed=False):
    trajectory = circular_trajectory_2d_parallel(5, start_angle=.13, device="cpu", dtype=torch.float64)
    projector = diffct.Projector(trajectory, (4, 3), (5,), beam="parallel", backend="torch",
                                 precision="float64", voxel_spacing=.73, detector_spacing=.91,
                                 view_chunk_size=2, volume_chunk_shape=(2, 2),
                                 distributed=distributed, partition="views")
    truth = torch.linspace(.1, 1.4, 12, dtype=torch.float64).reshape(4, 3)
    return projector, truth


def _gloo_callback_worker(rank, rendezvous, directory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        operator, truth = _gloo_problem(distributed=True)
        local_data = operator.project(truth)
        histories = {}
        for name in SOLVERS:
            steps = []

            def callback(iteration, residual, volume):
                steps.append(iteration)
                _change_volume(iteration, volume)

            result = _solve(name, operator, local_data, 3, callback=callback)
            assert steps == [1, 2, 3] and result.iterations == 3
            histories[name] = result.residual_history
        (Path(directory) / f"rank-{rank}.json").write_text(json.dumps(histories), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_two_gloo_ranks_share_the_full_problem_post_callback_residuals(tmp_path):
    rank_zero, rank_one = _run_two(_gloo_callback_worker, tmp_path)
    operator, truth = _gloo_problem()
    data = operator.project(truth)
    for name in SOLVERS:
        direct_history = [_norm(data)]

        def callback(iteration, residual, volume):
            _change_volume(iteration, volume)
            direct_history.append(_norm(data - operator.project(volume)))

        reference = _solve(name, operator, data, 3, callback=callback)
        assert reference.iterations == 3
        assert rank_zero[name] == rank_one[name]
        np.testing.assert_allclose(rank_zero[name], reference.residual_history, rtol=3e-11, atol=3e-12)
        np.testing.assert_allclose(rank_zero[name], direct_history, rtol=3e-11, atol=3e-12)
