"""Bounded solver state, owned reductions and complete checkpoint publication."""

from contextlib import contextmanager, suppress
from enum import Enum
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import shutil

import torch
import torch.distributed as dist

from .pipeline import _fragments
from .storage import NpyStore, TensorStore
from .distribution import control_status, preflight
from .utils import _work_dtype


def count(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")
    return int(value)


def finite(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def agreement(operator, error=None, token=None, *, cache_key=None):
    """Every rank rejects a bad request before numerical execution starts."""
    world = getattr(operator, "world_size", 1)
    if world == 1:
        if error is not None:
            raise error
        return
    error = None if error is None else ValueError("distributed solver agreement failed: " + str(error))
    mismatch = "distributed solver agreement failed: inconsistent checkpoint iteration or controls"
    partition = getattr(operator, "_partition", None)
    if partition is not None:
        partition.preflight(error, token, cache_key=cache_key, mismatch=mismatch)
    else:
        preflight(error, token, process_group=operator.process_group, world_size=world,
                  mismatch=mismatch)


@contextmanager
def solver_io_phase(operator):
    """Agree local solver I/O failures across ranks before the next collective."""
    world = getattr(operator, "world_size", 1)
    if world == 1:
        yield
        return
    error = None
    try:
        yield
    except Exception as caught:
        error = caught
    partition = getattr(operator, "_partition", None)
    if partition is not None:
        partition.preflight(error)
    else:
        preflight(error, process_group=operator.process_group, world_size=world)


def owns_values(operator, kind):
    """Select one copy of each physical ray or voxel for scalar reductions."""
    partition = getattr(operator, "partition", "views")
    rank = getattr(operator, "rank", 0)
    return (getattr(operator, "view_rank", 0) == 0 if kind == "volume"
            else getattr(operator, "space_rank", 0) == 0) if partition == "hybrid" else (
        rank == 0 if (kind == "volume") == (partition == "views") else True
    )


def scalar_sum(operator, value, kind, *, return_tensor=False):
    """Count physical rays/voxels once, optionally retaining the reduction tensor."""
    world = getattr(operator, "world_size", 1)
    result_device = value.device if isinstance(value, torch.Tensor) else torch.device("cpu")
    value = value if owns_values(operator, kind) else 0.
    if world > 1:
        group = operator.process_group
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend(group) == "nccl" else torch.device("cpu")
        accumulator = torch.as_tensor(value, dtype=torch.float64, device=device).clone()
        dist.all_reduce(accumulator, group=group)
        return accumulator if return_tensor else accumulator.item()
    if return_tensor:
        return torch.as_tensor(value, dtype=_work_dtype(result_device), device=result_device)
    return float(value)


def _accumulate_scaled_block(peak, total, block):
    if not block.numel():
        return peak, total
    block_peak = block.detach().abs().amax()
    safe = torch.where(block_peak > 0, block_peak, torch.ones_like(block_peak))
    combined = torch.maximum(peak, block_peak)
    guard = torch.where(combined > 0, combined, torch.ones_like(combined))
    updated = (total * (peak / guard).square()
               + (block.detach() / safe).square().sum() * (block_peak / guard).square())
    return combined, updated


def _scaled_squared_norm(store, elements, device):
    # FP32 devices (MPS): squares of large measurements overflow and tiny
    # geometries underflow, so every block is rescaled by its peak and the
    # running sum follows the largest peak seen. All block math stays on the
    # device; the two closing scalar reads fit the per-iteration reduction
    # budget, and their product leaves FP32 before it can overflow.
    peak = torch.zeros((), device=device, dtype=torch.float32)
    total = torch.zeros((), device=device, dtype=torch.float32)
    for selected in _fragments(tuple(store.shape), elements):
        peak, total = _accumulate_scaled_block(peak, total, store.read(selected))
    return peak.item() ** 2 * total.item()


def _local_squared_norm(operator, value, kind, elements=1048576):
    store = TensorStore(value) if isinstance(value, torch.Tensor) else value
    # Scale every block by its own peak before squaring and track the
    # running maximum on the device: unscaled FP32 squares overflow for
    # large measurements and underflow for tiny geometries.
    device = getattr(store, "device", torch.device("cpu"))
    if _work_dtype(device) == torch.float64:
        local = torch.zeros((), dtype=torch.float64, device=device)
        if owns_values(operator, kind):
            for selected in _fragments(tuple(store.shape), elements):
                # Clone even an FP64 view: norms must never alter caller measurements.
                block = store.read(selected).to(dtype=torch.float64).clone()
                # Preserve the block reductions and their sequential FP64 order.
                local.add_(block.square_().sum().to(device=local.device))
        return local
    return _scaled_squared_norm(store, elements, device) if owns_values(operator, kind) else 0.0


def squared_norm(operator, value, kind, elements=1048576, *, return_tensor=False, before=None):
    if isinstance(value, torch.Tensor) and before is None:
        local = _local_squared_norm(operator, value, kind, elements)
    else:
        with solver_io_phase(operator):
            if before is not None:
                before()
            local = _local_squared_norm(operator, value, kind, elements)
    return scalar_sum(operator, local, kind, return_tensor=return_tensor)


def copy_blocks(source, target, elements):
    for selected in _fragments(tuple(target.shape), elements):
        target.write(selected, source.read(selected).to(device=getattr(target, "device", "cpu"), dtype=target.dtype))


def fill_blocks(target, elements):
    for selected in _fragments(tuple(target.shape), elements):
        shape = tuple(part.stop - part.start for part in selected)
        # An explicit device keeps a caller's torch.set_default_device out of solver state.
        target.write(selected, torch.zeros(shape, dtype=target.dtype, device=getattr(target, "device", "cpu")))


def update_blocks(target, source, factor, elements, scale=1.):
    device = getattr(target, "device", "cpu")
    for selected in _fragments(tuple(target.shape), elements):
        block = target.read(selected).to(device=device, dtype=target.dtype).clone()
        block.mul_(scale).add_(source.read(selected).to(device=device, dtype=target.dtype), alpha=factor)
        target.write(selected, block)


def fingerprint(value, elements):
    store = TensorStore(value.detach()) if isinstance(value, torch.Tensor) else value
    digest = hashlib.sha256(json.dumps((tuple(store.shape), str(store.dtype))).encode())
    for selected in _fragments(tuple(store.shape), elements):
        block = store.read(selected).detach().to(device="cpu").contiguous()
        # Hash storage bytes without requiring NumPy support for the original
        # floating dtype (for example bfloat16). This view allocates no payload.
        digest.update(block.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


# Prime modulus: 16-bit word products and reduced block sums fit int64.
_MODULUS = 2 ** 31 - 1


def _logical_positions(shape, selected, device):
    position = torch.zeros(tuple(part.stop - part.start for part in selected),
                           dtype=torch.int64, device=device)
    for axis, part in enumerate(selected):
        index = torch.arange(part.start, part.stop, dtype=torch.int64, device=device)
        index.mul_(math.prod(shape[axis + 1:]))
        position.add_(index.view([-1 if other == axis else 1 for other in range(len(shape))]))
        del index
    return position.reshape(-1)


def _block_syndromes(block, position, size):
    integer = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[block.element_size()]
    flat = torch.empty(block.numel(), dtype=block.dtype, device=block.device)
    flat.copy_(block.reshape(-1))
    bits = flat.view(integer).to(dtype=torch.int64)
    del flat
    for shift in range(0, block.element_size() * 8, 16):
        word = (bits >> shift).bitwise_and_(65535)
        yield word.sum().remainder_(_MODULUS)
        divisor = 1
        while divisor <= size:
            digit = position.div(divisor, rounding_mode="floor").remainder_(_MODULUS)
            yield digit.mul_(word).remainder_(_MODULUS).sum().remainder_(_MODULUS)
            del digit
            divisor *= _MODULUS
        del word


def _checksum_block_elements(shape, dtype, elements):
    size, digits = math.prod(shape), 1
    while size >= _MODULUS:
        size //= _MODULUS
        digits += 1
    lanes = max(1, torch.empty((), dtype=dtype).element_size() // 2)
    # Count all buffers conservatively as int64 slots: five block buffers plus
    # before/old/new scalar syndromes and reduction scratch. Tiny budgets need
    # an unavoidable constant workspace even with one-element blocks.
    scalars = 3 * lanes * (1 + digits) + 4
    return max(1, (elements - scalars) // 5)


def _checksum(value, elements):
    """Separate distance-three codes for each 16-bit lane of logical elements.

    Each lane has at most two changed words when at most two elements change.
    Its sum and position-weighted sum cannot both cancel modulo the prime.
    Position digits distinguish even iterates larger than the modulus. Only
    scalar syndromes survive a block; no iterate snapshot or host copy is kept.
    """
    store = TensorStore(value.detach()) if isinstance(value, torch.Tensor) else value
    shape, total = tuple(store.shape), ()
    for selected in _fragments(shape, _checksum_block_elements(shape, store.dtype, elements)):
        block = store.read(selected).detach()
        position = _logical_positions(shape, selected, block.device)
        sums = _block_syndromes(block, position, math.prod(shape))
        total = tuple((old + new).remainder_(_MODULUS) for old, new in zip(total, sums)) if total else tuple(sums)
        del block, position, sums
    return total


def _checksum_changed(before, after):
    changed = False
    for old, new in zip(before, after):
        changed = (old != new) | changed
    return bool(changed)


def _layout(value):
    return getattr(value, "device", None), value.dtype, tuple(value.shape)


def _effective_surface(operator, frames, elements):
    """Hash the actual physical pixel rays, without materializing a volume."""
    surface = getattr(operator, "detector_surface", None)
    if surface is None:
        return None
    from .backends import ReferenceProjector
    from .surfaces import ParameterizedSurface, _detector_grids

    dimensions = len(operator.global_volume_shape)
    if elements < max(3, dimensions):
        raise ValueError("block_elements cannot hold one physical detector pixel")
    if isinstance(surface, ParameterizedSurface):
        if any(value.device.type != "cpu" and value.numel() > elements for value in surface.parameters):
            raise ValueError("surface parameters cannot be staged within block_elements")
        geometry = (*frames, *surface.parameters)
    else:
        # Legacy callbacks require complete grids. Their documented output can
        # contain every view, so admit that snapshot only when it fits the
        # bound; a smaller arbitrary callback invocation may change its meaning.
        if operator._n_views * math.prod(operator.detector_shape) * 3 > elements:
            raise ValueError("legacy surface fingerprint exceeds block_elements; use ParameterizedSurface")
        pixels = tuple(slice(0, size) for size in operator.detector_shape)
        u, v = _detector_grids(operator.detector_shape, operator.detector_spacing, pixels)
        offsets = surface(u, v)
        if not isinstance(offsets, torch.Tensor) or not torch.is_floating_point(offsets):
            raise TypeError("detector_surface must return floating-point offsets")
        if tuple(offsets.shape) not in ((*operator.detector_shape, 3),
                                       (operator._n_views, *operator.detector_shape, 3)):
            raise ValueError("legacy detector surface must match the complete pixel grids")
        geometry = (*frames, offsets)
    reference = getattr(operator, "_reference", None)
    if reference is None:
        reference = ReferenceProjector(operator, validate=False)
    description = json.dumps((operator._n_views, operator.detector_shape, str(operator.dtype))).encode()
    origins_digest, directions_digest = hashlib.sha256(description), hashlib.sha256(description)
    for view in range(operator._n_views):
        for pixels in _fragments(operator.detector_shape, elements // max(3, dimensions)):
            origins, directions, _ = reference._rays(slice(view, view + 1), pixels,
                                                      torch.device("cpu"), validate=True, geometry=geometry)
            # Separate streams preserve row-major ray ordering across different
            # block sizes; changing a memory ceiling does not change the hash.
            origins_digest.update(origins.detach().contiguous().numpy().tobytes())
            directions_digest.update(directions.detach().contiguous().numpy().tobytes())
    return [origins_digest.hexdigest(), directions_digest.hexdigest()]


def _signature_local(operator, source, algorithm, settings, elements, compute_dtype):
    frames = getattr(operator, "_learnable", ()) or getattr(operator, "_trajectory", ())
    geometry = tuple(fingerprint(value, elements) for value in frames)
    surface = getattr(operator, "detector_surface", None)
    surface_values = (() if surface is None else getattr(surface, "parameters", ()))
    if isinstance(surface, torch.Tensor):
        surface_values = (surface,)
    return dict(
        schema_version=1, algorithm=algorithm, settings=settings,
        rank=getattr(operator, "rank", 0), world_size=getattr(operator, "world_size", 1),
        partition=getattr(operator, "partition", "views"),
        partition_grid=getattr(operator, "partition_grid", None),
        global_volume_shape=list(operator.global_volume_shape), volume_shape=list(operator.volume_shape),
        volume_slice=[[part.start, part.stop] for part in operator.volume_slice],
        projection_shape=list(operator.projection_shape),
        view_slice=[operator.view_slice.start, operator.view_slice.stop],
        beam=operator.beam, voxel_spacing=operator.voxel_spacing,
        detector_spacing=list(operator.detector_spacing), detector_shape=list(operator.detector_shape),
        input_dtype=str(source.dtype), geometry=list(geometry),
        surface=[fingerprint(value, elements) for value in surface_values],
        effective_surface=_effective_surface(operator, frames, elements),
        compute_dtype=str(compute_dtype), precision=getattr(operator, "precision", None),
        backend=getattr(operator, "backend", None),
        measurements=fingerprint(source, elements),
    )


def signature(operator, source, algorithm, settings, elements, *, compute_dtype=None):
    error, metadata = None, None
    try:
        dtype = getattr(operator, "dtype", source.dtype) if compute_dtype is None else compute_dtype
        metadata = _signature_local(operator, source, algorithm, settings, elements, dtype)
    except Exception as caught:
        error = caught
    agreement(operator, error)
    if getattr(operator, "world_size", 1) > 1:
        records = [None] * operator.world_size
        dist.all_gather_object(records, metadata, group=operator.process_group)
        local_fields = {"rank", "volume_shape", "volume_slice", "projection_shape", "view_slice", "measurements"}
        scans = [{key: value for key, value in record.items() if key not in local_fields} for record in records]
        if any(scan != scans[0] for scan in scans):
            raise ValueError("distributed checkpoint scan and compute configuration must agree")
        replicas = {}
        for record in records:
            views = tuple(record["view_slice"])
            digest = record["measurements"]
            if views in replicas and replicas[views] != digest:
                raise ValueError("distributed checkpoint measurement replicas must agree")
            replicas[views] = digest
    return metadata


def load_checkpoint(operator, directory, expected, iterations, elements, names):
    error, saved, states = None, None, None
    try:
        directory = Path(directory).resolve()
        saved = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("checkpoint metadata must be an object")
        # JSON canonicalization also normalizes tuple-valued physical spacing.
        canonical = json.loads(json.dumps(expected))
        if any(saved.get(key) != value for key, value in canonical.items()):
            raise ValueError("checkpoint scan, data, ownership, dtype or algorithm settings do not match")
        completed = count(saved.get("iteration"), "checkpoint iteration")
        history = saved.get("residual_history")
        if completed > iterations or not isinstance(history, list) or len(history) != completed + 1:
            raise ValueError("checkpoint iteration or residual history is invalid")
        for value in history:
            finite(value, "checkpoint residual")
        finite(saved.get("measurement_norm"), "checkpoint measurement norm")
        if expected["algorithm"] in ("cgls", "cgls_into"):
            finite(saved.get("gamma"), "checkpoint gamma")
        manifest = saved.get("states", {})
        if not isinstance(manifest, dict):
            raise ValueError("checkpoint states must be an object")
        if set(manifest) != set(names):
            raise ValueError("checkpoint does not contain the complete solver state")
        states = {}
        for name in names:
            specification = manifest[name]
            if not isinstance(specification, dict):
                raise ValueError("checkpoint state specification must be an object")
            store = NpyStore(directory / f"{name}.npy", mode="r")
            shape = operator.projection_shape if name in ("r", "q", "row") else operator.volume_shape
            if name == "step":
                shape = (1,)
            if tuple(store.shape) != tuple(shape) or list(store.shape) != specification.get("shape") or str(store.dtype) != specification.get("dtype"):
                raise ValueError("checkpoint solver state shape or dtype does not match")
            if fingerprint(store, elements) != specification.get("fingerprint"):
                raise ValueError("checkpoint solver state fingerprint does not match")
            states[name] = store
    except (ValueError, TypeError, OSError, EOFError, KeyError) as caught:
        error = caught
    token = None if error is not None else (saved["iteration"], saved["residual_history"], saved.get("gamma"), saved["measurement_norm"])
    agreement(operator, error, token)
    return saved, states


class _CheckpointPhase(str, Enum):
    INIT = "init"
    STAGING = "staging"
    STAGE_AGREE = "stage_agree"
    PUBLISHING = "publishing"
    PUBLISH_AGREE = "publish_agree"
    COMMITTED = "committed"
    CLEANUP = "cleanup"
    ABORTED = "aborted"

    def __str__(self):
        return self.value


_CHECKPOINT_TRANSITIONS = {
    _CheckpointPhase.INIT: (_CheckpointPhase.STAGING,),
    _CheckpointPhase.STAGING: (_CheckpointPhase.STAGE_AGREE,),
    _CheckpointPhase.STAGE_AGREE: (_CheckpointPhase.PUBLISHING, _CheckpointPhase.CLEANUP),
    _CheckpointPhase.PUBLISHING: (_CheckpointPhase.PUBLISH_AGREE,),
    _CheckpointPhase.PUBLISH_AGREE: (_CheckpointPhase.COMMITTED, _CheckpointPhase.CLEANUP),
    _CheckpointPhase.CLEANUP: (_CheckpointPhase.ABORTED,),
    _CheckpointPhase.COMMITTED: (),
    _CheckpointPhase.ABORTED: (),
}


def _close_npy_store(store):
    array = getattr(store, "_array", None)
    if array is None:
        return
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()
    store._array = None


def _mkdir_tracked(step, created=None):
    """Create missing directories up to ``step``, recording only newly created paths."""
    if created is None:
        created = []
    missing = []
    current = step
    depth = 0
    while current != current.parent and not current.exists():
        missing.append((depth, current))
        current = current.parent
        depth += 1
    for level, path in reversed(missing):
        try:
            path.mkdir()
        except FileExistsError:
            if not path.is_dir():
                raise
        else:
            created.append((level, path))
    return created


def _cleanup_parent_dirs(created_dirs, world, group, *, local_cleanup_failed=False):
    """Remove attempt-created empty parent directories bottom-up using rmdir only."""
    levels = max((depth + 1 for depth, _ in created_dirs), default=0)
    any_cleanup_failed = bool(local_cleanup_failed)
    if world > 1:
        levels, failed = control_status(
            (levels, int(any_cleanup_failed)), process_group=group, world_size=world,
        )
        any_cleanup_failed = bool(failed)
    by_depth = dict(created_dirs)
    for depth in range(levels):
        if depth in by_depth:
            with suppress(OSError):
                by_depth[depth].rmdir()
        if world > 1:
            control_status((0,), process_group=group, world_size=world)
    return any_cleanup_failed


def _format_cleanup_error(caught):
    detail = str(caught)
    if (isinstance(caught, OSError) and caught.errno is None
            and caught.strerror is None and caught.args):
        message = str(caught.args[0])
        if message and message not in detail:
            detail = f"{message} ({detail})"
    return f"{type(caught).__name__}: {detail}"


def _cleanup_rank_dir(rank_dir, rank):
    try:
        shutil.rmtree(rank_dir)
    except FileNotFoundError:
        pass
    except Exception as caught:
        return rank, str(rank_dir), _format_cleanup_error(caught)
    try:
        os.lstat(rank_dir)
    except FileNotFoundError:
        return None
    except Exception as caught:
        return rank, str(rank_dir), _format_cleanup_error(caught)
    return rank, str(rank_dir), "rank directory still exists after cleanup"


class _CheckpointAttempt:
    """Explicit lifecycle state machine for one collective checkpoint save."""

    def __init__(self, operator=None, directory=None, iteration=None):
        self.phase = _CheckpointPhase.INIT
        self.operator = operator
        self.directory = directory
        self.iteration = iteration
        self.created_dirs = []
        self.rank_dir = None
        self.created_rank = False
        self.manifest = {}

    def transition(self, target):
        try:
            target_phase = _CheckpointPhase(target)
        except ValueError as error:
            raise RuntimeError(
                f"illegal checkpoint phase {target!r} from {self.phase.value!r}"
            ) from error
        if target_phase not in _CHECKPOINT_TRANSITIONS[self.phase]:
            raise RuntimeError(
                f"illegal checkpoint transition from {self.phase.value!r} to {target_phase.value!r}"
            )
        self.phase = target_phase
        return self.phase

    def stage(self, states, elements):
        self.transition(_CheckpointPhase.STAGING)
        try:
            step = Path(self.directory).resolve() / f"step-{self.iteration:06d}"
            _mkdir_tracked(step, self.created_dirs)
            rank = step / f"rank-{getattr(self.operator, 'rank', 0):05d}"
            self.rank_dir = rank
            if rank.exists() or rank.is_symlink():
                # Replacing a published step in place could destroy it on a
                # failed write, and ranks cannot roll back together.
                raise ValueError(f"checkpoint {rank} already exists; use a new checkpoint_directory "
                                 "or pass resume= to continue from it")
            rank.mkdir()
            self.created_rank = True
            for name, source in states.items():
                source = TensorStore(source.detach()) if isinstance(source, torch.Tensor) else source
                target = NpyStore.create(rank / f"{name}.npy", source.shape, dtype=source.dtype)
                try:
                    copy_blocks(source, target, elements)
                    target.flush()
                    digest = fingerprint(target, elements)
                finally:
                    _close_npy_store(target)
                self.manifest[name] = dict(shape=list(source.shape), dtype=str(source.dtype), fingerprint=digest)
        except Exception as caught:
            return caught
        return None

    def _abort(self, agreed_error):
        cleanup_report = self.cleanup()
        if cleanup_report is not None:
            raise RuntimeError(
                f"{agreed_error}; checkpoint cleanup failed, leftover checkpoint path(s): {cleanup_report}"
            ) from agreed_error

    def agree_stage(self, error, history):
        # All owned states on every rank are written and flushed before any rank
        # atomically publishes the metadata marking a completed iteration.
        self.transition(_CheckpointPhase.STAGE_AGREE)
        try:
            agreement(self.operator, error, (self.iteration, history))
        except Exception as agreed_error:
            self._abort(agreed_error)
            raise

    def publish(self, metadata, history, measurement_norm, scalars):
        self.transition(_CheckpointPhase.PUBLISHING)
        try:
            document = dict(metadata, iteration=self.iteration, residual_history=history,
                            measurement_norm=measurement_norm, states=self.manifest, **scalars)
            temporary = self.rank_dir / "metadata.tmp"
            with temporary.open("x", encoding="utf-8") as file:
                json.dump(document, file)
                file.flush()
            temporary.replace(self.rank_dir / "metadata.json")
        except Exception as caught:
            return caught
        return None

    def agree_publish(self, error):
        # A failed metadata write/rename must stop every rank before another
        # projection or callback can enter a numerical collective.
        self.transition(_CheckpointPhase.PUBLISH_AGREE)
        try:
            agreement(self.operator, error, self.iteration)
        except Exception as agreed_error:
            self._abort(agreed_error)
            raise
        self.commit()

    def commit(self):
        self.transition(_CheckpointPhase.COMMITTED)

    def cleanup(self):
        self.transition(_CheckpointPhase.CLEANUP)
        rank = getattr(self.operator, "rank", 0)
        world = getattr(self.operator, "world_size", 1)
        group = getattr(self.operator, "process_group", None)
        local_failure = (
            _cleanup_rank_dir(self.rank_dir, rank)
            if self.created_rank and self.rank_dir is not None else None
        )
        any_failed = _cleanup_parent_dirs(
            self.created_dirs, world, group, local_cleanup_failed=local_failure is not None,
        )
        self.transition(_CheckpointPhase.ABORTED)
        if not any_failed:
            return None
        if world == 1:
            failures = [local_failure]
        else:
            failures = [None] * world
            dist.all_gather_object(failures, local_failure, group=group)
        return "; ".join(
            f"rank {failed_rank} ({path}): {detail}"
            for entry in failures if entry is not None
            for failed_rank, path, detail in (entry,)
        )


def save_checkpoint(operator, directory, states, metadata, iteration, history, measurement_norm, elements, **scalars):
    attempt = _CheckpointAttempt(operator, directory, iteration)
    stage_error = attempt.stage(states, elements)
    attempt.agree_stage(stage_error, history)
    publish_error = attempt.publish(metadata, history, measurement_norm, scalars)
    attempt.agree_publish(publish_error)


def callbacks_enabled(operator, callback):
    """Check callback presence once, including callbacks on only some ranks."""
    return bool(control_status((int(callback is not None),),
                               process_group=getattr(operator, "process_group", None),
                               world_size=getattr(operator, "world_size", 1))[0])


def callback_stop(operator, callback, iteration, residual, volume, *, readonly=False,
                  block_elements=1048576):
    error, stop = None, False
    try:
        if callback is not None:
            if readonly:
                layout, before = _layout(volume), _checksum(volume, block_elements)
            stop = callback(iteration, residual, volume) is False
            # Layout is host metadata; the storage comparison reads back one flag.
            if readonly and (_layout(volume) != layout or (
                    _checksum_changed(before, _checksum(volume, block_elements)))):
                raise ValueError("CGLS callback iterate is read-only")
    except Exception as caught:
        error = caught
    failed, stop = control_status((int(error is not None), int(stop)),
                                  process_group=getattr(operator, "process_group", None),
                                  world_size=getattr(operator, "world_size", 1))
    if failed:
        agreement(operator, error)
    return bool(stop)
