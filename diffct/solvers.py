"""Numerical iterative reconstruction with residual controls and restart state."""

from dataclasses import dataclass
import math
from pathlib import Path

import torch

from .pipeline import _fragments
from .storage import NpyStore, TensorStore
from .streaming import _validate_stores
from ._solver_state import (
    agreement, callback_stop, callbacks_enabled, copy_blocks, count, fill_blocks, finite,
    load_checkpoint, save_checkpoint, scalar_sum, signature, solver_io_phase, squared_norm,
    update_blocks,
)
from ._solver_tv import total_variation


@dataclass
class SolverResult:
    volume: object
    iterations: int
    residual_history: list[float]
    converged: bool
    reason: str


def _controls(iterations, rtol, atol, callback, checkpoint_directory, resume):
    iterations = count(iterations, "iterations")
    rtol, atol = finite(rtol, "rtol"), finite(atol, "atol")
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable")
    for directory in (checkpoint_directory, resume):
        if directory is not None:
            Path(directory)
    return iterations, rtol, atol


def _request(operator, measurements, iterations, x0, rtol, atol, callback,
             checkpoint_directory, resume, settings):
    error, controls = None, None
    try:
        controls = _controls(iterations, rtol, atol, callback, checkpoint_directory, resume)
        if not isinstance(measurements, torch.Tensor) or not torch.is_floating_point(measurements):
            raise TypeError("measurements must be a real floating-point tensor")
        if tuple(measurements.shape) != tuple(operator.projection_shape) or not torch.isfinite(measurements).all():
            raise ValueError("measurements must be finite and match projection_shape")
        if x0 is not None and (not isinstance(x0, torch.Tensor) or not torch.is_floating_point(x0)
                               or tuple(x0.shape) != tuple(operator.volume_shape) or not torch.isfinite(x0).all()):
            raise ValueError("x0 must be a finite tensor matching volume_shape")
        for name, value in settings.items():
            if name == "nonnegative":
                if not isinstance(value, bool):
                    raise TypeError("nonnegative must be a boolean")
            else:
                finite(value, name, positive=name in ("relaxation", "lr"))
    except (ValueError, TypeError, OSError) as caught:
        error = caught
    agreement(operator, error, (controls, settings, x0 is not None,
                                resume is not None, checkpoint_directory is not None),
              cache_key="solver request")
    return (*controls, callbacks_enabled(operator, callback))


def _initial(operator, data, x0):
    dtype = getattr(operator, "dtype", data.dtype)
    return (torch.zeros(operator.volume_shape, device=data.device, dtype=dtype)
            if x0 is None else x0.detach().to(device=data.device, dtype=dtype).clone())


def _read_tensor(store, device):
    return store.read(tuple(slice(0, size) for size in store.shape)).to(device=device)


def _status(residual, threshold, stopped=False):
    if stopped:
        return False, "callback stopped"
    if residual <= threshold:
        return True, "residual tolerance reached"
    return False, "iteration limit reached"


def _cgls_status(residual, threshold, stopped, solved, breakdown):
    converged, reason = _status(residual, threshold, stopped)
    if solved and not converged:
        # A zero normal-equation residual means the iterate solves least squares.
        return True, "normal equations satisfied"
    if breakdown and not converged:
        reason = "normal equation breakdown"
    return converged, reason


def _checkpoint_metadata(operator, source, algorithm, settings, elements, compute_dtype,
                         checkpoint_directory, resume):
    if checkpoint_directory is None and resume is None:
        return None
    return signature(operator, source, algorithm, settings, elements, compute_dtype=compute_dtype)


def _load_resumed_tensors(operator, resume, metadata, iterations, names, device, *, cpu_names=()):
    saved, stores = load_checkpoint(operator, resume, metadata, iterations, 1048576, names)
    with solver_io_phase(operator):
        tensors = {
            name: _read_tensor(stores[name], "cpu" if name in cpu_names else device)
            for name in names
        }
    return saved, tensors


def _after_iteration(operator, checkpoint_directory, states, metadata, completed, history, norm,
                     elements, callbacks, callback, iterate, *, readonly=False, **scalars):
    if checkpoint_directory is not None:
        save_checkpoint(operator, checkpoint_directory, states, metadata, completed, history,
                        norm, elements, **scalars)
    if callbacks:
        return callback_stop(operator, callback, completed, history[-1], iterate,
                             readonly=readonly, block_elements=elements)
    return False


def _finish_iteration(operator, callbacks, callback, completed, history, volume, residual_of):
    """Run the callback, then record the residual of the iterate the next step uses."""
    residual, stopped = residual_of(), False
    if callbacks:
        before = math.sqrt(squared_norm(operator, residual, "rays"))
        stopped = callback_stop(operator, callback, completed, before, volume)
        # The callback may change the iterate or the operator in place.
        residual = residual_of()
    history.append(math.sqrt(squared_norm(operator, residual, "rays")))
    return residual, stopped


def _init_cgls(operator, data, x0, iterations, rtol, atol):
    x = _initial(operator, data, x0)
    residual = data.clone() if x0 is None else data - operator.project(x)
    norm = math.sqrt(squared_norm(operator, data, "rays"))
    history = [norm if x0 is None else math.sqrt(squared_norm(operator, residual, "rays"))]
    adjoint = (operator.backproject(residual) if iterations and history[0] > atol + rtol * norm
               else torch.zeros_like(x))
    states = dict(x=x, s=adjoint, p=adjoint.clone(), r=residual, q=torch.zeros_like(data))
    gamma = squared_norm(operator, adjoint, "volume")
    return states, 0, history, norm, gamma


@torch.no_grad()
def cgls(operator, measurements, iterations=30, *, x0=None, rtol=1e-6, atol=0.,
         callback=None, checkpoint_directory=None, resume=None):
    """CGLS with a total iteration target, including resumed iterations.

    Callbacks observe a read-only iterate. Changed contents or device raise ValueError
    before another numerical call or a successful return. Callbacks must also
    leave the operator and measurements unchanged.
    """
    iterations, rtol, atol, callbacks = _request(operator, measurements, iterations, x0, rtol, atol,
                                                 callback, checkpoint_directory, resume, {})
    data = measurements.detach().to(dtype=getattr(operator, "dtype", measurements.dtype))
    metadata = _checkpoint_metadata(operator, measurements, "cgls", {}, 1048576, data.dtype,
                                    checkpoint_directory, resume)
    if resume is not None:
        saved, states = _load_resumed_tensors(
            operator, resume, metadata, iterations, ("x", "s", "p", "r", "q"), data.device,
        )
        completed, history, norm, gamma = (
            saved["iteration"], list(saved["residual_history"]), saved["measurement_norm"], saved["gamma"],
        )
    else:
        states, completed, history, norm, gamma = _init_cgls(operator, data, x0, iterations, rtol, atol)
    threshold = atol + rtol * norm
    stopped, solved, breakdown = False, False, False
    while completed < iterations and history[-1] > threshold:
        if gamma == 0:
            solved = True
            break
        states["q"] = operator.project(states["p"])
        denominator = squared_norm(operator, states["q"], "rays")
        if denominator == 0:
            breakdown = True
            break
        alpha = gamma / denominator
        states["x"].add_(states["p"], alpha=alpha)
        states["r"].sub_(states["q"], alpha=alpha)
        states["s"] = operator.backproject(states["r"])
        next_gamma = squared_norm(operator, states["s"], "volume", return_tensor=True)
        residual_norm = squared_norm(operator, states["r"], "rays", return_tensor=True)
        # Both reductions retain the same FP64 block/collective order. Read
        # their results together; denominator breakdown is still checked first.
        next_gamma, residual_norm = torch.stack((next_gamma, residual_norm.to(next_gamma.device))).cpu().tolist()
        states["p"].mul_(next_gamma / gamma).add_(states["s"])
        gamma = next_gamma
        completed += 1
        history.append(math.sqrt(residual_norm))
        stopped = _after_iteration(
            operator, checkpoint_directory, states, metadata, completed, history, norm,
            1048576, callbacks, callback, states["x"], readonly=True, gamma=gamma,
        )
        if stopped:
            break
    converged, reason = _cgls_status(history[-1], threshold, stopped, solved, breakdown)
    return SolverResult(states["x"].detach(), completed, history, converged, reason)


def _init_sirt(operator, data, x0, iterations, rtol, atol):
    states = dict(x=_initial(operator, data, x0))
    norm = math.sqrt(squared_norm(operator, data, "rays"))
    residual = data if x0 is None else data - operator.project(states["x"])
    history = [norm if x0 is None else math.sqrt(squared_norm(operator, residual, "rays"))]
    if iterations and history[0] > atol + rtol * norm:
        row = operator.project(torch.ones_like(states["x"]))
        column = operator.backproject(torch.ones_like(data))
        states["row"] = torch.where(row > 0, row.reciprocal(), 0.)
        states["column"] = torch.where(column > 0, column.reciprocal(), 0.)
    return states, 0, history, norm, residual


@torch.no_grad()
def sirt(operator, measurements, iterations=100, *, x0=None, rtol=1e-6, atol=0.,
         callback=None, checkpoint_directory=None, resume=None, relaxation=1., nonnegative=True):
    """Row/column-normalized SIRT, with optional nonnegative iterates."""
    settings = dict(relaxation=relaxation, nonnegative=nonnegative)
    iterations, rtol, atol, callbacks = _request(operator, measurements, iterations, x0, rtol, atol,
                                                 callback, checkpoint_directory, resume, settings)
    data = measurements.detach().to(dtype=getattr(operator, "dtype", measurements.dtype))
    metadata = _checkpoint_metadata(operator, measurements, "sirt", settings, 1048576, data.dtype,
                                    checkpoint_directory, resume)
    if resume is not None:
        saved, states = _load_resumed_tensors(
            operator, resume, metadata, iterations, ("x", "row", "column"), data.device,
        )
        completed, history, norm = saved["iteration"], list(saved["residual_history"]), saved["measurement_norm"]
        residual = None
    else:
        states, completed, history, norm, residual = _init_sirt(operator, data, x0, iterations, rtol, atol)
    threshold, stopped = atol + rtol * norm, False
    while completed < iterations and history[-1] > threshold:
        if residual is None:
            residual = data - operator.project(states["x"])
        states["x"].add_(states["column"] * operator.backproject(states["row"] * residual), alpha=relaxation)
        if nonnegative:
            states["x"].clamp_(min=0)
        completed += 1
        residual, stopped = _finish_iteration(
            operator, callbacks, callback, completed, history, states["x"],
            lambda: data - operator.project(states["x"]),
        )
        if checkpoint_directory is not None:
            save_checkpoint(operator, checkpoint_directory, states, metadata, completed, history,
                            norm, 1048576)
        if stopped:
            break
    converged, reason = _status(history[-1], threshold, stopped)
    return SolverResult(states["x"].detach(), completed, history, converged, reason)


def _init_tv(operator, data, x0, lr):
    x = _initial(operator, data, x0).requires_grad_()
    optimizer = torch.optim.Adam([x], lr=lr)
    norm = math.sqrt(squared_norm(operator, data, "rays"))
    residual = -data if x0 is None else operator.project(x) - data
    history = [norm if x0 is None else math.sqrt(squared_norm(operator, residual, "rays"))]
    return x, optimizer, 0, history, norm, residual


@torch.no_grad()
def tv_reconstruction(operator, measurements, iterations=100, weight=1., lr=.1, *,
                      x0=None, rtol=1e-6, atol=0., callback=None,
                      checkpoint_directory=None, resume=None):
    """Adam on half the global mean squared data error plus physical mean TV."""
    settings = dict(weight=weight, lr=lr)
    iterations, rtol, atol, callbacks = _request(operator, measurements, iterations, x0, rtol, atol,
                                                 callback, checkpoint_directory, resume, settings)
    data = measurements.detach().to(dtype=getattr(operator, "dtype", measurements.dtype))
    metadata = _checkpoint_metadata(operator, measurements, "tv_reconstruction", settings, 1048576, data.dtype,
                                    checkpoint_directory, resume)
    if resume is not None:
        saved, resumed = _load_resumed_tensors(
            operator, resume, metadata, iterations, ("x", "exp_avg", "exp_avg_sq", "step"),
            data.device, cpu_names=("step",),
        )
        x = resumed.pop("x").requires_grad_()
        optimizer = torch.optim.Adam([x], lr=lr)
        resumed["step"] = resumed["step"].reshape(())
        optimizer.state[x] = resumed
        completed, history, norm = saved["iteration"], list(saved["residual_history"]), saved["measurement_norm"]
        residual = None
    else:
        x, optimizer, completed, history, norm, residual = _init_tv(operator, data, x0, lr)
    threshold, stopped = atol + rtol * norm, False
    ray_count = scalar_sum(operator, data.numel(), "rays")
    while completed < iterations and history[-1] > threshold:
        if residual is None:
            residual = operator.project(x) - data
        gradient = operator.backproject(residual) / max(ray_count, 1)
        if weight:
            with torch.enable_grad():
                tv = total_variation(x, operator=operator, voxel_spacing=operator.voxel_spacing)
                tv_gradient, = torch.autograd.grad(tv, x)
            gradient = gradient + weight * tv_gradient
        optimizer.zero_grad()
        x.grad = gradient.to(x)
        optimizer.step()
        x.clamp_(min=0)
        completed += 1
        residual, stopped = _finish_iteration(
            operator, callbacks, callback, completed, history, x.detach(),
            lambda: operator.project(x) - data,
        )
        if checkpoint_directory is not None:
            states = {**optimizer.state[x], "x": x, "step": optimizer.state[x]["step"].reshape(1)}
            save_checkpoint(operator, checkpoint_directory, states, metadata, completed, history,
                            norm, 1048576)
        if stopped:
            break
    converged, reason = _status(history[-1], threshold, stopped)
    return SolverResult(x.detach(), completed, history, converged, reason)


def _validate_cgls_into_request(operator, measurements, output, iterations, workspace,
                                block_elements, rtol, atol, callback,
                                checkpoint_directory, resume):
    error, controls, source, x, directory = None, None, None, None, None
    try:
        controls = _controls(iterations, rtol, atol, callback, checkpoint_directory, resume)
        block_elements = count(block_elements, "block_elements", positive=True)
        numerical = measurements.detach() if isinstance(measurements, torch.Tensor) else measurements
        source, x = _validate_stores(operator, numerical, output, False)
        for selected in _fragments(tuple(source.shape), block_elements):
            if not torch.isfinite(source.read(selected)).all():
                raise ValueError("measurements must be finite")
        directory = Path(workspace).resolve()
        if directory.exists():
            raise ValueError("workspace must be a new directory")
    except Exception as caught:
        error = caught
    agreement(operator, error, (controls, block_elements,
                                resume is not None, checkpoint_directory is not None),
              cache_key="solver request")
    return (*controls, block_elements, source, x, directory)


def _create_workspace_stores(operator, directory, x):
    error, states = None, None
    try:
        directory.mkdir(parents=True)
        states = dict(x=x)
        for name in ("s", "p", "r", "q"):
            shape = operator.volume_shape if name in ("s", "p") else operator.projection_shape
            states[name] = NpyStore.create(directory / f"{name}.npy", shape, dtype=x.dtype)
    except Exception as caught:
        error = caught
    # Workspace admission must succeed everywhere before any rank can zero
    # caller output, copy a resumed state, or enter a numerical collective.
    agreement(operator, error)
    return states


def _init_cgls_into_state(operator, source, states, previous, iterations, rtol, atol, block_elements):
    if previous is not None:
        saved, stores = previous
        with solver_io_phase(operator):
            for name, store in states.items():
                copy_blocks(stores[name], store, block_elements)
        return (saved["iteration"], list(saved["residual_history"]),
                saved["measurement_norm"], saved["gamma"])
    with solver_io_phase(operator):
        fill_blocks(states["x"], block_elements)
        fill_blocks(states["q"], block_elements)
        copy_blocks(source, states["r"], block_elements)
    norm = math.sqrt(squared_norm(operator, source, "rays", block_elements))
    if iterations and norm > atol + rtol * norm:
        operator.backproject_into(states["r"], states["s"])
        with solver_io_phase(operator):
            copy_blocks(states["s"], states["p"], block_elements)
    else:
        with solver_io_phase(operator):
            fill_blocks(states["s"], block_elements)
            fill_blocks(states["p"], block_elements)
    gamma = squared_norm(operator, states["s"], "volume", block_elements)
    return 0, [norm], norm, gamma


def _cgls_into_iteration(operator, states, gamma, block_elements):
    if gamma == 0:
        return "solved", gamma, None
    operator.project_into(states["p"], states["q"])
    denominator = squared_norm(operator, states["q"], "rays", block_elements)
    if denominator == 0:
        return "breakdown", gamma, None
    alpha = gamma / denominator
    with solver_io_phase(operator):
        update_blocks(states["x"], states["p"], alpha, block_elements)
        update_blocks(states["r"], states["q"], -alpha, block_elements)
    operator.backproject_into(states["r"], states["s"])
    next_gamma = squared_norm(operator, states["s"], "volume", block_elements)
    residual = math.sqrt(squared_norm(
        operator, states["r"], "rays", block_elements,
        before=lambda: update_blocks(states["p"], states["s"], 1., block_elements, next_gamma / gamma),
    ))
    with solver_io_phase(operator):
        states["x"].flush()
    return "ok", next_gamma, residual


@torch.no_grad()
def cgls_into(operator, measurements, output, iterations, *, workspace,
              block_elements=1048576, rtol=1e-6, atol=0., callback=None,
              checkpoint_directory=None, resume=None):
    """CGLS into caller storage with mapped state and bounded block operations.

    ``workspace`` must be a new directory. Every state update, norm,
    fingerprint and checkpoint copy contains at most ``block_elements`` values.
    The result retains the exact output object supplied by the caller.
    Callbacks observe read-only output contents and device; changes raise ValueError.
    The check uses bounded reads and does not roll back caller storage.
    """
    iterations, rtol, atol, block_elements, source, x, directory = _validate_cgls_into_request(
        operator, measurements, output, iterations, workspace, block_elements, rtol, atol,
        callback, checkpoint_directory, resume,
    )
    callbacks = callbacks_enabled(operator, callback)
    metadata = _checkpoint_metadata(operator, source, "cgls_into", {}, block_elements, x.dtype,
                                    checkpoint_directory, resume)
    previous = (load_checkpoint(operator, resume, metadata, iterations, block_elements, ("x", "s", "p", "r", "q"))
                if resume is not None else None)
    states = _create_workspace_stores(operator, directory, x)
    completed, history, norm, gamma = _init_cgls_into_state(
        operator, source, states, previous, iterations, rtol, atol, block_elements,
    )
    threshold, stopped, solved, breakdown = atol + rtol * norm, False, False, False
    while completed < iterations and history[-1] > threshold:
        outcome, gamma, residual = _cgls_into_iteration(operator, states, gamma, block_elements)
        if outcome != "ok":
            solved, breakdown = outcome == "solved", outcome == "breakdown"
            break
        completed += 1
        history.append(residual)
        stopped = _after_iteration(
            operator, checkpoint_directory, states, metadata, completed, history, norm,
            block_elements, callbacks, callback, output, readonly=True, gamma=gamma,
        )
        if stopped:
            break
    with solver_io_phase(operator):
        for store in states.values():
            store.flush()
    converged, reason = _cgls_status(history[-1], threshold, stopped, solved, breakdown)
    return SolverResult(output, completed, history, converged, reason)
