"""Numerical CGLS with mapped working state and rectangular block updates."""

import hashlib
import json
import math
import numbers
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from diffct import NpyStore, TensorStore
from diffct.backends import ReferenceProjector
from diffct.chunking import _allocation_bytes, _native_segments, _reservation_bytes
from diffct.pipeline import _fragments
from diffct.streaming import _validate_stores


def _count(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")
    return int(value)


def _copy_blocks(source, target, elements):
    for selected in _fragments(tuple(target.shape), elements):
        value = source.read(selected)
        if torch.device(getattr(target, "device", "cpu")).type == "cpu":
            value = value.to(device="cpu")
        value = value.to(dtype=torch.float32)
        target.write(selected, value)


def _fill_blocks(target, elements):
    for selected in _fragments(tuple(target.shape), elements):
        shape = tuple(item.stop - item.start for item in selected)
        target.write(selected, torch.zeros(shape, dtype=torch.float32, device="cpu"))


def _update_blocks(target, source, factor, elements, *, scale=1.0):
    for selected in _fragments(tuple(target.shape), elements):
        value = target.read(selected).to(device="cpu", dtype=torch.float32)
        value.mul_(scale).add_(source.read(selected).to(device="cpu", dtype=torch.float32), alpha=factor)
        target.write(selected, value)


def _norm(operator, store, kind, elements):
    """FP64 blocks and one globally owned scalar; never convert a whole state."""
    partition = getattr(operator, "partition", "views")
    replicated = (kind == "volume") == (partition == "views")
    device = torch.device(getattr(store, "device", "cpu"))
    value = torch.zeros((), dtype=torch.float64, device=device)
    if not replicated or operator.rank == 0:
        for selected in _fragments(tuple(store.shape), elements):
            original = store.read(selected)
            block = original.to(device=device, dtype=torch.float64)
            if block is original:
                block = block.clone()
            value.add_(block.square_().sum())
            del block, original
    if operator.world_size > 1:
        group = operator.process_group
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend(group) == "nccl" else "cpu"
        value = value.to(device=device)
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=group)
    return value.item()


def _state_reservation_bytes(buffer_sizes, device):
    """Pinned state bound for stable, monotone standard-native allocation."""
    if not buffer_sizes or torch.cuda.get_allocator_backend() != "native":
        return _reservation_bytes(buffer_sizes) if buffer_sizes else 0
    caller = torch.cuda.current_stream(device).cuda_stream
    idle = [segment for segment in _native_segments(device)
            if segment["stream"] == caller
            and all(block["state"] == "inactive" for block in segment["blocks"])]
    mib, reservation = 1024 ** 2, 0
    for pool in ("small", "large"):
        requests = [size for size in buffer_sizes if size > 0 and (size <= mib) == (pool == "small")]
        if not requests:
            continue
        fresh = _reservation_bytes(requests)
        cached = [segment["total_size"] for segment in idle
                  if segment["segment_type"] == pool and segment["total_size"] >= min(requests)]
        if not cached:
            reservation += fresh
            continue
        capacities = ([2 * mib] if pool == "small" else
                      [20 * mib if size < 10 * mib else (size + 2 * mib - 1) // (2 * mib) * (2 * mib)
                       for size in requests]) + cached
        lower, upper = min(capacities), max(capacities)
        count = len(requests)
        if lower > max(requests):
            # Before another segment pins, every preceding one holds more
            # than lower - max(requests); the last holds at least min(requests).
            count = min(count, 1 + (sum(requests) - min(requests)) // (lower - max(requests)))
        reservation += max(fresh, count * upper)
    return reservation


def _solver_capacity(operator, measurements, block_elements, output_device, *, state_device=None):
    volume = math.prod(operator.volume_shape)
    rays = math.prod(operator.projection_shape)
    state_buffers = ((_allocation_bytes(volume),) * 3 + (_allocation_bytes(rays),) * 2
                     if torch.cuda.is_available() else (4 * volume,) * 3 + (4 * rays,) * 2)
    states = sum(state_buffers)
    state_device = torch.device(output_device if state_device is None else state_device)
    dot_elements = min(block_elements, max(volume, rays))
    nccl = operator.world_size > 1 and dist.get_backend(operator.process_group) == "nccl"
    # One block, its persistent accumulator and its reduction scalar. NCCL
    # may additionally stage that scalar onto the process's collective device.
    dot_buffers = ((_allocation_bytes(2 * dot_elements),) + (_allocation_bytes(2),) * (2 + int(nccl))
                   if state_device.type == "cuda" else (_allocation_bytes(2),) if nccl else ())
    dot_cuda = sum(dot_buffers)
    cuda_states = states if state_device.type == "cuda" else 0
    persistent_buffers = state_buffers if state_device.type == "cuda" else ()
    cuda_buffers = persistent_buffers + dot_buffers
    state_reservation = _state_reservation_bytes(persistent_buffers, state_device)
    # States stay pinned across calls; closed pipelines and norm scratch occupy
    # separate phases and cannot rely on packing into those pinned segments.
    reservation = state_reservation + (_reservation_bytes(dot_buffers) if dot_buffers else 0)
    plan = None
    if hasattr(operator, "_execution_plan"):
        plan = operator._execution_plan(measurements, False, SimpleNamespace(device=output_device))
    pipeline = plan.estimated_gpu_bytes if plan is not None else 0
    if plan is not None:
        # Admission covers every fitting order which the bounded pilot may pick.
        from diffct import ParameterizedSurface
        from diffct.surfaces import _GeometrySpec
        surface = operator.detector_surface
        spec = _GeometrySpec("sampled", surface.sampler) if isinstance(surface, ParameterizedSurface) else _GeometrySpec("points") if surface is not None else None
        candidates = [(candidate, is_project) for is_project in (False, True)
                      for candidate in operator._candidate_plans(plan, is_project, spec)]
        pipeline = max((candidate.estimated_gpu_bytes for candidate, _ in candidates), default=pipeline)
        for candidate, is_project in candidates:
            buffers = operator._plan_buffers(candidate, is_project, spec)
            reservation = max(reservation, state_reservation + _reservation_bytes(buffers))
    return dict(
        requested_volume_state_bytes=12 * volume,
        requested_ray_state_bytes=8 * rays,
        required_cuda_state_bytes=states,
        estimated_cuda_state_bytes=cuda_states,
        fp64_dot_scratch_bytes=8 * dot_elements + 16 + 8 * int(nccl),
        fp64_dot_scratch_device=str(state_device),
        estimated_cuda_dot_scratch_bytes=dot_cuda,
        estimated_pipeline_and_geometry_bytes=pipeline,
        gpu_budget_bytes=plan.gpu_budget_bytes if plan is not None else None,
        estimated_gpu_bytes=cuda_states + pipeline + dot_cuda,
        largest_cuda_allocation_bytes=max(cuda_buffers, default=0),
        allocation_limit=plan.allocation_limit if plan is not None else (1 << 63) - 1,
        reservation_budget_bytes=plan.reservation_budget_bytes if plan is not None else (1 << 63) - 1,
        estimated_reserved_bytes=reservation,
    )


def _measurement_digest(source, elements):
    """SHA-256 of the exact measurement values, reading at most ``elements`` values at a time."""
    digest = hashlib.sha256(json.dumps((list(source.shape), str(source.dtype))).encode())
    for selected in _fragments(tuple(source.shape), elements):
        digest.update(source.read(selected).detach().to(device="cpu").numpy().tobytes())
    return digest.hexdigest()


def _geometry_digest(operator, elements):
    """SHA-256 of the physical rays that the operator traces, one view and pixel batch at a time."""
    reference = ReferenceProjector(operator, validate=False)
    geometry = reference._snapshot_geometry()
    description = json.dumps((operator._n_views, list(operator.detector_shape), str(operator.dtype))).encode()
    origins_digest, directions_digest = hashlib.sha256(description), hashlib.sha256(description)
    pixels_per_batch = max(1, elements // len(operator.global_volume_shape))
    for view in range(operator._n_views):
        for pixels in _fragments(tuple(operator.detector_shape), pixels_per_batch):
            origins, directions, _ = reference._rays(slice(view, view + 1), pixels, torch.device("cpu"),
                                                      validate=True, geometry=geometry)
            # Separate streams keep row-major ray order for any block size.
            origins_digest.update(origins.detach().contiguous().numpy().tobytes())
            directions_digest.update(directions.detach().contiguous().numpy().tobytes())
    return [origins_digest.hexdigest(), directions_digest.hexdigest()]


def _checkpoint_metadata(operator, source, elements):
    # Schema 2 binds measurement values and rays; resume rejects schema 1.
    return dict(
        schema_version=2, global_volume_shape=list(operator.global_volume_shape),
        local_volume_shape=list(operator.volume_shape),
        volume_slice=[[part.start, part.stop] for part in operator.volume_slice],
        partition=operator.partition, rank=operator.rank, world_size=operator.world_size,
        beam=operator.beam, voxel_spacing=operator.voxel_spacing,
        detector_spacing=list(operator.detector_spacing), detector_shape=list(operator.detector_shape),
        projection_shape=list(operator.projection_shape), dtype="float32",
        measurements=_measurement_digest(source, elements), geometry=_geometry_digest(operator, elements),
    )


def _bound_metadata(operator, source, elements, checkpoint_directory, resume):
    """Checkpoint metadata, or None when the call neither writes nor resumes a checkpoint."""
    if checkpoint_directory is not None or resume is not None:
        return _checkpoint_metadata(operator, source, elements)
    return None


def _check_saved_metadata(saved, metadata):
    if any(saved.get(name) != value for name, value in metadata.items()
           if name not in ("measurements", "geometry")):
        raise ValueError("checkpoint resume metadata does not match partition, ownership, shape, dtype or scan")
    if saved.get("measurements") != metadata["measurements"]:
        raise ValueError("checkpoint measurements do not match the supplied measurement values")
    if saved.get("geometry") != metadata["geometry"]:
        raise ValueError("checkpoint geometry does not match the supplied trajectory or detector surface")


def _saved_states(directory, metadata):
    states = {name: NpyStore(directory / f"{name}.npy", mode="r") for name in ("x", "s", "p", "r", "q")}
    for name, store in states.items():
        shape = metadata["local_volume_shape"] if name in ("x", "s", "p") else metadata["projection_shape"]
        if tuple(store.shape) != tuple(shape) or store.dtype != torch.float32:
            raise ValueError("checkpoint state shape or dtype does not match resume metadata")
    return states


def _resume_states(directory, metadata, iterations):
    directory = Path(directory).resolve()
    with (directory / "metadata.json").open(encoding="utf-8") as file:
        saved = json.load(file)
    _check_saved_metadata(saved, metadata)
    completed = _count(saved.get("iteration"), "checkpoint iteration")
    gamma = saved.get("gamma")
    if not isinstance(gamma, (float, int)) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("checkpoint gamma must be finite and nonnegative")
    if completed > iterations:
        raise ValueError("target iterations are below the completed resume iteration")
    return completed, float(gamma), _saved_states(directory, metadata)


def _checkpoint(directory, states, metadata, iteration, gamma, elements):
    step = Path(directory).resolve() / f"step-{iteration:06d}"
    step.mkdir(parents=True, exist_ok=True)
    rank = step / f"rank-{metadata['rank']:05d}"
    rank.mkdir()
    for name, source in states.items():
        target = NpyStore.create(rank / f"{name}.npy", source.shape)
        _copy_blocks(source, target, elements)
        target.flush()
    document = dict(metadata, iteration=iteration, gamma=gamma)
    temporary = rank / "metadata.tmp"
    with temporary.open("x", encoding="utf-8") as file:
        json.dump(document, file)
    temporary.replace(rank / "metadata.json")


@torch.no_grad()
def cgls_into(operator, measurements, output, iterations, *, workspace,
              block_elements=1048576, checkpoint_directory=None, resume=None):
    """Reconstruct into supplied storage, using a new directory for s/p/r/q.

    Reads, updates, FP64 norms and checkpoint copies contain at most
    ``block_elements`` values. Checkpoints store each rank's owned volume and
    rays. ``iterations`` is the total target, including resumed iterations;
    resume requires the same geometry and measurements supplied by the caller.
    The example assigns a tensor-free capacity report to ``last_solver_stats``.
    """
    iterations = _count(iterations, "iterations")
    block_elements = _count(block_elements, "block_elements", positive=True)
    source, x = _validate_stores(operator, measurements, output, False)
    metadata = _bound_metadata(operator, source, block_elements, checkpoint_directory, resume)
    saved = _resume_states(resume, metadata, iterations) if resume is not None else None
    directory = Path(workspace).resolve()
    if directory.exists():
        raise ValueError("workspace must be a new owned directory")
    report = _solver_capacity(operator, source, block_elements, torch.device(getattr(x, "device", "cpu")), state_device="cpu")
    report["state_backend"] = "disk" if isinstance(x, NpyStore) else "disk+" + str(torch.device(getattr(x, "device", "cpu"))) + "-output"
    operator.last_solver_stats = report
    directory.mkdir(parents=True)
    states = {"x": x}
    for name in ("s", "p", "r", "q"):
        shape = operator.volume_shape if name in ("s", "p") else operator.projection_shape
        states[name] = NpyStore.create(directory / f"{name}.npy", shape)
    if saved is not None:
        completed, gamma, previous = saved
        for name, target in states.items():
            _copy_blocks(previous[name], target, block_elements)
    else:
        completed = 0
        _fill_blocks(x, block_elements)
        _fill_blocks(states["q"], block_elements)
        if iterations == 0:
            for name in ("s", "p", "r"):
                _fill_blocks(states[name], block_elements)
            gamma = 0.0
        else:
            _copy_blocks(source, states["r"], block_elements)
            operator.backproject_into(states["r"], states["s"])
            _copy_blocks(states["s"], states["p"], block_elements)
            gamma = _norm(operator, states["s"], "volume", block_elements)
    for iteration in range(completed, iterations):
        if gamma == 0:
            break
        operator.project_into(states["p"], states["q"])
        qq = _norm(operator, states["q"], "rays", block_elements)
        if qq == 0:
            break
        alpha = gamma / qq
        _update_blocks(x, states["p"], alpha, block_elements)
        _update_blocks(states["r"], states["q"], -alpha, block_elements)
        operator.backproject_into(states["r"], states["s"])
        next_gamma = _norm(operator, states["s"], "volume", block_elements)
        _update_blocks(states["p"], states["s"], 1.0, block_elements, scale=next_gamma / gamma)
        gamma = next_gamma
        if checkpoint_directory is not None:
            _checkpoint(checkpoint_directory, states, metadata, iteration + 1, gamma, block_elements)
    for store in states.values():
        store.flush()
    return output
