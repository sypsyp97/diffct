"""High-level operators for arbitrary CT trajectories."""

import math
import numbers
from copy import copy
from dataclasses import replace
import time
import warnings

import torch

from .constants import _native_spacing
from .chunking import (_ChunkPlan, _allocation_bytes, _host_geometry_bytes, _largest_buffer_bytes, _memory_budget,
                       _memory_lower_bounds, _pipeline_buffers, _pipeline_bytes, _pixel_tiles,
                       _reservation_budget, _reservation_bytes, _tiles, _working_set_bytes)
from . import pipeline as _pipeline
from .storage import TensorStore
from .streaming import _validate_stores
from .surfaces import ParameterizedSurface, _GeometrySpec, _sample_geometry, _sample_offsets
from .surface_gradients import surface_batch_vjp
from .utils import (
    TorchCUDABridge,
    _ExecutionStats,
    _LastExecution,
    _active_execution_record,
    _add_snapshot_d2h_bytes,
    _cast_work,
    _consume_snapshot_d2h_bytes,
    _execution_backward,
    _execution_forward,
    _get_numba_external_stream_for,
    _raise_geometry_errors,
    _reset_snapshot_d2h_bytes,
    _work_dtype,
)
from .backends import (_GEOMETRY_FORWARD_DERIVATIVE, ReferenceProjector, _NumericalFailure, _flat_admission_batches,
                       _forward_tangent, select_backend, voxel_spacing_tuple)
from .distribution import Partition
from .projectors import (
    _BEAMS_3D,
    _backproject_into,
    _geometry_vjp,
    _prepare_volume,
    _project_into,
    _surface_backproject,
    _surface_project,
    ConeBackprojectorFunction,
    ConeProjectorFunction,
    FanBackprojectorFunction,
    FanProjectorFunction,
    ParallelBackprojectorFunction,
    ParallelProjectorFunction,
)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} dimensions must be positive integers")
    if value <= 0:
        raise ValueError(f"{name} dimensions must be positive integers")
    return int(value)


def _shape(value, rank, name):
    if not isinstance(value, (tuple, list)) or len(value) != rank:
        raise TypeError(f"{name} must have {rank} dimensions")
    return tuple(_positive_int(dim, name) for dim in value)


def _positive_float(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a positive finite scalar")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return value


def _detector_spacing(value, beam):
    if beam not in ("cone", "parallel3d"):
        if isinstance(value, (tuple, list)):
            raise TypeError("2D detector_spacing must be a scalar")
        return (_positive_float(value, "detector_spacing"),)
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise TypeError(f"{beam} detector_spacing must be a scalar or pair")
        return tuple(_positive_float(item, "detector_spacing") for item in value)
    pitch = _positive_float(value, "detector_spacing")
    return (pitch, pitch)


def _reject_trajectory_tangents(trajectory):
    # Projector stores detached frames, which would drop forward-mode tangents.
    if isinstance(trajectory, (tuple, list)) and any(
            isinstance(value, torch.Tensor) and _forward_tangent(value) is not None
            for value in trajectory):
        raise RuntimeError(_GEOMETRY_FORWARD_DERIVATIVE)


def _validate_trajectory(trajectory, beam, *, detector_surface=False, clone=True):
    dimensions = 3 if beam in ("cone", "parallel3d") else 2
    count = 4 if dimensions == 3 else 3
    if not isinstance(trajectory, (tuple, list)) or len(trajectory) != count:
        raise TypeError(f"{beam} trajectory must contain {count} tensors")

    geometry, checks = [], []
    n_views = None
    for component in trajectory:
        try:
            if not isinstance(component, torch.Tensor):
                raise TypeError("trajectory components must be tensors")
            if component.ndim != 2 or component.shape[1] != dimensions:
                raise ValueError(f"trajectory tensors must have shape (views, {dimensions})")
            if not torch.is_floating_point(component):
                raise TypeError("trajectory tensors must have floating-point dtype")
            if component.shape[0] == 0:
                raise ValueError("trajectory must contain at least one view")
            if n_views is not None and component.shape[0] != n_views:
                raise ValueError("trajectory tensors must have the same number of views")
        except (TypeError, ValueError):
            # A deferred value error of an earlier component takes precedence.
            if checks:
                _raise_geometry_errors(checks)
            raise
        n_views = component.shape[0]
        checks.append((~torch.isfinite(component).all(), "trajectory tensors must contain only finite values"))
        geometry.append(component.detach().clone() if clone else component.detach())

    device = next((value.device for value in geometry if value.is_cuda), geometry[0].device)
    axes = (geometry[0], geometry[2]) if beam == "parallel" else (
        (geometry[2], geometry[3]) if beam == "cone" else (
            (geometry[0], geometry[2], geometry[3]) if beam == "parallel3d" else (geometry[2],)
        )
    )
    for axis in axes:
        norms = torch.linalg.vector_norm(axis, dim=1)
        checks.append((~torch.isclose(norms, torch.ones_like(norms), rtol=1e-4, atol=1e-4).all(),
                       "trajectory direction axes must be unit vectors"))
    if beam in ("parallel", "cone", "parallel3d"):
        first, second = (geometry[0], geometry[2]) if beam == "parallel" else (geometry[2], geometry[3])
        dots = torch.sum(first.to(device) * second.to(device), dim=1)
        checks.append((torch.any(torch.abs(dots) > 1e-4), "trajectory direction axes must be orthogonal"))
    if beam == "parallel3d":
        direction = _cast_work(geometry[0], device)
        frame = torch.stack((direction, _cast_work(geometry[2], direction.device),
                             _cast_work(geometry[3], direction.device)), dim=-1)
        # Numerical rank rejects a tangent frame at machine roundoff without
        # imposing an application-level minimum angle of incidence.
        # Bad entries already have a finite-value error above; keep the rank
        # solver well-defined until the combined error flags reach the host.
        frame = torch.where(torch.isfinite(frame), frame, 0.)
        if frame.dtype == torch.float64:
            checks.append((torch.any(torch.linalg.matrix_rank(frame) < 3),
                           "parallel3d rays must not be tangent to the detector plane"))
        else:
            # |det| via the triple product: matrix_rank has no MPS kernel. Its
            # float32 threshold sits far above the FP64 rank tolerance, so it
            # rejects a wider band of near-tangent frames than the FP64 check.
            determinant = torch.sum(frame[..., 0] * torch.linalg.cross(frame[..., 1], frame[..., 2], dim=-1), dim=-1)
            scale = torch.linalg.vector_norm(frame, dim=-2).prod(dim=-1)
            checks.append((torch.any(determinant.abs() <= torch.finfo(determinant.dtype).eps * scale),
                           "parallel3d rays must not be tangent to the detector plane"))
    if beam in ("fan", "cone") and not detector_surface:
        source = _cast_work(geometry[0], device)
        principal = _cast_work(geometry[1], source.device) - source
        lengths = torch.linalg.vector_norm(principal, dim=1)
        checks.append((torch.any(lengths == 0), "source and detector center must differ in every view"))
        principal = principal / lengths[:, None]
        det_u = _cast_work(geometry[2], source.device)
        if beam == "fan":
            facing = principal[:, 0] * det_u[:, 1] - principal[:, 1] * det_u[:, 0]
        else:
            normal = torch.linalg.cross(det_u, _cast_work(geometry[3], source.device), dim=1)
            facing = torch.sum(principal * normal, dim=1)
        checks.append((torch.any(torch.abs(facing) < 1e-4),
                       "the detector must not be edge-on to the source in any view"))

    _raise_geometry_errors(checks)
    return tuple(geometry), n_views


def _normalize_devices(devices):
    if devices is None:
        return None
    if not isinstance(devices, (tuple, list)) or not devices:
        raise ValueError("devices must be a nonempty sequence of CUDA devices")

    normalized = []
    for value in devices:
        if isinstance(value, bool):
            raise TypeError("devices must contain CUDA devices")
        if isinstance(value, int):
            device = torch.device("cuda", value)
        else:
            try:
                device = torch.device(value)
            except (TypeError, RuntimeError) as error:
                raise TypeError("devices must contain CUDA devices") from error
        if device.type != "cuda":
            raise TypeError("devices must contain CUDA devices")
        if not torch.cuda.is_available():
            raise ValueError("CUDA devices are unavailable")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is not available")
        normalized.append(torch.device("cuda", index))
    if len(set(normalized)) != len(normalized):
        raise ValueError("devices must be unique")
    return tuple(normalized)


def _balanced_slice(n_views, rank, world_size):
    base, extra = divmod(n_views, world_size)
    start = rank * base + min(rank, extra)
    return slice(start, start + base + int(rank < extra))


# Operator modes and their adjoints. "project_reduced" sums its input over
# ranks before projecting; it is the adjoint of the replicated backprojection.
_ADJOINT_MODE = {
    "project": "backproject",
    "backproject": "project_reduced",
    "project_reduced": "backproject",
}

# Beams whose rays are infinite lines along a per-view direction (frame 0).
_PARALLEL_BEAMS = ("parallel", "parallel3d")

# Hard cap on the streamed surface staging capacity.
_SURFACE_CAPACITY_CAP = 21


class _ReducedInput(TensorStore):
    """A requested SUM, performed once per canonical resident tile, never eagerly."""
    reduced = True


def _all_reduce_copy(projector, tensor, plan=None):
    """Return a SUM over ranks of ``tensor`` (the tensor itself without ranks)."""
    if not (projector._distributed and projector.world_size > 1):
        return tensor
    if plan is not None:
        return _ReducedInput(tensor)
    reduced = tensor.detach().clone(memory_format=torch.contiguous_format)
    with torch.cuda.device(reduced.device):
        torch.distributed.all_reduce(
            reduced, op=torch.distributed.ReduceOp.SUM, group=projector._process_group
        )
    return reduced


class _ProjectorAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, projector, mode, plan, geometry_spec, participation, *geometry):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("input must be a torch.Tensor")
        ctx.projector = projector
        ctx.mode = mode
        ctx.plan = plan
        ctx.geometry_spec = geometry_spec
        ctx.input_device = tensor.device
        ctx.input_dtype = tensor.dtype
        ctx.execution = _active_execution_record()
        needs_geometry = any(component.requires_grad for component in geometry) or (
            projector._distributed and projector.world_size > 1
            and projector._geometry_trainable
        )
        ctx.save_for_backward(tensor if needs_geometry else None, *geometry)
        return projector._run(
            tensor,
            is_project=mode in ("project", "project_reduced"),
            reduce_cotangent=mode in ("project_reduced", "backproject_reduced"),
            geometry=geometry if geometry else None,
            plan=plan,
            geometry_spec=geometry_spec,
        )

    @staticmethod
    def backward(ctx, grad_output):
        # Autograd can run this on a device thread; report into the forward's execution record.
        with _execution_backward(ctx.execution):
            return _ProjectorAutograd._backward(ctx, grad_output)

    @staticmethod
    def _backward(ctx, grad_output):
        tensor, *geometry = ctx.saved_tensors
        projector = ctx.projector
        # Both branches below contain collectives. In distributed mode they run
        # on every rank, so ranks whose inputs differ in requires_grad still
        # issue the same collective sequence.
        collective = projector._distributed and projector.world_size > 1
        grad_input = None
        if ctx.needs_input_grad[0] or collective:
            # The adjoint is this Function again, so second derivatives with
            # respect to volumes and sinograms work.
            adjoint = ({"project": "backproject_reduced", "backproject": "project",
                        "backproject_reduced": "project"}[ctx.mode]
                       if projector.partition == "space" else _ADJOINT_MODE[ctx.mode])
            grad_input = _ProjectorAutograd.apply(
                grad_output, projector, adjoint, ctx.plan, ctx.geometry_spec, projector._participation(), *geometry
            ).to(device=ctx.input_device, dtype=ctx.input_dtype)
            if not ctx.needs_input_grad[0]:
                grad_input = None
        geometry_grads = (None,) * len(geometry)
        if any(ctx.needs_input_grad[6:]) or (
            collective and projector._geometry_trainable
        ):
            # Every mode is <cotangent, A_local(geometry) volume> for some pair.
            if projector.partition == "space":
                if ctx.mode == "project":
                    volume, cotangent = tensor, _all_reduce_copy(projector, grad_output, ctx.plan)
                else:
                    volume, cotangent = grad_output, tensor
                    if ctx.mode == "backproject_reduced":
                        cotangent = _all_reduce_copy(projector, cotangent, ctx.plan)
            elif ctx.mode == "project":
                volume, cotangent = tensor, grad_output
            elif ctx.mode == "project_reduced":
                volume, cotangent = _all_reduce_copy(projector, tensor, ctx.plan), grad_output
            else:
                volume, cotangent = _all_reduce_copy(projector, grad_output, ctx.plan), tensor
            grads = _GeometryGradAutograd.apply(projector, volume, cotangent, ctx.plan, ctx.geometry_spec, *geometry)
            geometry_grads = tuple(
                grad if needed else None
                for grad, needed in zip(grads, ctx.needs_input_grad[6:])
            )
        return (grad_input, None, None, None, None, None, *geometry_grads)


class _GeometryGradAutograd(torch.autograd.Function):
    """First-order geometry gradient; differentiating it again raises."""

    @staticmethod
    def forward(ctx, projector, volume, cotangent, plan, geometry_spec, *geometry):
        return projector._geometry_grad(volume, cotangent, geometry, plan, geometry_spec)

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise RuntimeError(
            "diffct does not support second derivatives with respect to the geometry"
        )


class Projector:
    """Project floating tensors along parallel, fan, cone, or parallel3d trajectories.

    A parallel trajectory is ``(ray_dir, det_origin, det_u)`` and a fan
    trajectory is ``(src_pos, det_center, det_u)``; each component has shape
    ``(views, 2)``. A cone trajectory is
    ``(src_pos, det_center, det_u, det_v)`` with components shaped
    ``(views, 3)``. A parallel3d trajectory is
    ``(ray_dir, det_center, det_u, det_v)`` with the same 3D component shapes;
    its infinite ray lines pass through detector pixels. Direction axes are unit
    vectors; parallel ``ray_dir`` and
    ``det_u`` and 3D detector ``det_u`` and ``det_v`` are orthogonal. Parallel3d
    rays can be oblique but must not be tangent to the detector plane. If no
    trajectory
    tensor requires gradients, the projector clones the geometry. Otherwise it
    keeps references, reads the current values at every call, and returns
    gradients for those tensors. Live default frames and overrides are checked
    on each call.
    ``project``, ``backproject``, ``__call__`` and their ``*_into`` variants
    accept a keyword-only ``trajectory`` replacing all frames for that call.
    It must retain the constructor's beam and view count; it is validated and
    snapshotted independently without replacing the default frames. Rebuild
    computed trajectories from trainable leaves on each optimization step.
    Second derivatives are available for volumes and sinograms, not for the
    geometry.

    ``detector_surface(u, v)`` optionally supplies local ``(u, v, n)`` offsets
    for every pixel. It receives centred physical float64 grids on CPU and
    returns a floating-point tensor shaped ``(*detector_shape, 3)`` or
    ``(views, *detector_shape, 3)``. 3D normals are ``cross(det_u, det_v)``;
    2D normals are ``(det_u_y, -det_u_x)`` with zero middle offsets. Offsets
    can be on CPU or CUDA in full-volume and streamed execution. World points
    expand on each compute device after view sharding. Native execution preserves
    the composition's dtype promotion before converting complete coordinates to
    float32. The PyTorch backend uses the selected precision.
    The callback is sampled and validated on every call,
    with first-order gradients for captured PyTorch parameters. Omitting it
    preserves the flat detector.

    ``ParameterizedSurface(sampler, parameters)`` instead samples only the
    selected global view IDs and detector rectangle. Its explicit parameters
    and trajectory values are snapshotted once per call, with batch-local
    first-order parameter gradients. ``detector_chunk_shape`` bounds pixel
    rectangles; their physical origins remain those of the full detector.

    Volumes use ``(H, W)`` for parallel and fan beams and ``(D, H, W)`` for
    cone and parallel3d beams. Sinograms use ``(views, detectors)`` or ``(views, U, V)``.
    Any leading batch/channel dimensions are preserved. ``voxel_spacing`` is
    a positive scalar or a tuple in volume tensor order: ``(y, x)`` or
    ``(z, y, x)``. Physical coordinates retain the centred global volume frame.
    Results stay on the input device. ``precision="fast"`` and ``"float32"``
    return float32; ``"float64"`` computes geometry, ray lengths and
    accumulations in float64. The selected ``backend``, ``precision`` and
    ``dtype`` are public metadata.

    ``backend="auto"`` selects the native ``"numba"`` backend for NVIDIA
    CUDA and fast precision with scalar or per-axis voxel spacing, except for hybrid
    partitions. Other configurations use portable ``"torch"`` execution on
    the input's CPU or supported PyTorch accelerator. Explicit ``"numba"``
    requires a compatible native configuration. Data ``torch.func``
    transforms use portable operations while preserving selected metadata.

    Native CPU inputs stream spatial tiles and view batches through CUDA.
    Native CUDA inputs retain the
    full-volume path when its additional working set fits every device;
    otherwise they stream too. ``volume_chunk_shape`` sets explicit spatial
    limits in tensor order; ``view_chunk_size`` sets an explicit view limit.
    Either forces native streaming. Native automatic sizing uses live free memory,
    reusable allocator cache and the observable per-process fraction ceiling,
    retaining 25% headroom. Automatic sizing compares fitting first-axis slabs
    and Cartesian blocks; view batches are at most 32 and shrink if needed. Older
    PyTorch without a public fraction getter cannot account for that ceiling.
    Concurrent external allocations can still cause an allocation error.

    For the native backend, ``schedule="auto"`` selects spatial, view or bounded two-tile window order
    using estimated full-workload time from short native pilots, with estimated
    copy bytes breaking ties. The same orders can be requested with
    ``"spatial"``, ``"views"`` or ``"window"``;
    capacity may require a serial spatial fallback. Streaming uses distinct
    upload, compute and download streams and two reusable host slots capped
    at 8 MiB each. Store reads and completed output drains are fragmented
    independently of the resident GPU tile size. ``last_execution_stats``
    reports actual copy payloads, native launches/layouts, planned capacity
    and pilot metadata; it is None before execution, after errors, and on the
    uninstrumented native full-CUDA path. Each thread reads the report of its
    own last call; backward reports go to the thread that ran the forward
    call. Portable execution reports actual
    ray/tile pairs, store I/O, transfers and collective payloads, with
    conservative automatic chunks targeting 8 MiB work arrays. Explicit
    chunk hints take priority. Reports and selection caches retain metadata.

    ``native_volume_layout=True`` makes native full-CUDA cone and parallel3d backprojections of unbatched inputs on a
    flat detector return ``(D, H, W)`` tensors with the kernels' ``(W, H, D)``-contiguous strides instead
    of contiguous copies; native projections accept such tensors without a copy. An iterative solver that
    keeps its volumes in this layout then avoids two whole-volume copies per normal-operator application
    on one device. The layout does not change the operator. Results from several local devices,
    curved detectors, batched inputs, streamed execution and the PyTorch backend still involve copies.

    Full host volumes/sinograms stay on CPU; streamed native CUDA buffers are
    bounded by the chosen tile and view batch. Caller-owned CUDA data/results
    and CUDA work inside a supplied callback are outside this memory bound.
    Native local devices launch their view batches concurrently, but each device
    receives every owned volume tile, so host transfers limit the speedup.
    Local devices split views in list order. ``partition="views"`` returns
    rank-local projections and replicated backprojections. ``partition="space"``
    assigns balanced first-axis slabs and returns replicated projections and
    owned backprojections. ``partition="hybrid"`` combines both with
    ``partition_grid=(view_ranks, space_ranks)`` and parent-group rank
    ``view_rank * space_world_size + space_rank``. ``global_volume_shape`` is the constructor shape;
    ``volume_slice`` identifies the owned global slab, and ``volume_shape``
    and ``local_volume_shape`` give its required tensor shape. Empty slabs are
    valid. Physical coordinates retain the global volume frame.
    For replicated outputs, count the loss once globally or divide each
    rank's projection loss by ``space_world_size`` or backprojection loss by
    ``view_world_size``. Geometry gradients already SUM over all parent ranks;
    do not apply an additional DDP reduction to them. Space ranks participate
    in backward even when their local input and geometry require no gradients.
    """

    last_execution = _LastExecution()
    last_execution_stats = _ExecutionStats()

    def __init__(self, trajectory, volume_shape, detector_shape, *, beam="cone",
                 detector_spacing=1.0, voxel_spacing=1.0, devices=None,
                 distributed=False, process_group=None, detector_surface=None,
                 volume_chunk_shape=None, view_chunk_size=None, detector_chunk_shape=None,
                 schedule="auto", partition="views", backend="auto", precision="fast",
                 partition_grid=None, native_volume_layout=False):
        requested_backend = backend
        self.backend = select_backend(backend, precision, voxel_spacing, partition)
        self.native_volume_layout = bool(native_volume_layout)
        self.precision = precision
        self.dtype = torch.float64 if precision == "float64" else torch.float32
        self._validate_precision(trajectory)
        self._reference = None
        self.partition = partition
        if not isinstance(partition, str) or partition not in ("views", "space", "hybrid"):
            raise ValueError("partition must be 'views', 'space', or 'hybrid'")
        self.schedule = schedule
        if not isinstance(schedule, str) or schedule not in ("auto", "spatial", "views", "window"):
            raise ValueError("schedule must be 'auto', 'spatial', 'views', or 'window'")
        self._schedule_cache = {}
        if beam not in ("parallel", "fan", "cone", "parallel3d"):
            raise ValueError("beam must be 'parallel', 'fan', 'cone', or 'parallel3d'")
        self.beam = beam
        rank = 3 if beam in ("cone", "parallel3d") else 2
        self.volume_shape = _shape(volume_shape, rank, "volume_shape")
        self.global_volume_shape = self.volume_shape
        self.local_volume_shape = self.volume_shape
        self.volume_slice = tuple(slice(0, size) for size in self.volume_shape)
        self.volume_chunk_shape = (
            None if volume_chunk_shape is None
            else _shape(volume_chunk_shape, rank, "volume_chunk_shape")
        )
        self.view_chunk_size = (
            None if view_chunk_size is None
            else _positive_int(view_chunk_size, "view_chunk_size")
        )
        if beam in ("cone", "parallel3d"):
            self.detector_shape = _shape(detector_shape, 2, "detector_shape")
        elif isinstance(detector_shape, (tuple, list)):
            self.detector_shape = _shape(detector_shape, 1, "detector_shape")
        else:
            self.detector_shape = (_positive_int(detector_shape, "detector_shape"),)
        self.detector_chunk_shape = (
            None if detector_chunk_shape is None
            else _shape(detector_chunk_shape, len(self.detector_shape), "detector_chunk_shape")
        )

        self.detector_spacing = _detector_spacing(detector_spacing, beam)
        spacing = voxel_spacing_tuple(voxel_spacing, rank)
        self.voxel_spacing = spacing if isinstance(voxel_spacing, (tuple, list)) else spacing[0]
        if self.backend == "numba" and isinstance(self.voxel_spacing, tuple):
            _native_spacing(self.voxel_spacing)
        if detector_surface is not None and not callable(detector_surface):
            raise TypeError("detector_surface must be callable or None")
        self.detector_surface = detector_surface
        _reject_trajectory_tangents(trajectory)
        self._trajectory, n_views = _validate_trajectory(
            trajectory, beam, detector_surface=detector_surface is not None
        )
        self._n_views = n_views
        self._learnable = (
            tuple(trajectory) if any(c.requires_grad for c in trajectory) else ()
        )
        self._devices = _normalize_devices(devices)
        self._distributed = distributed
        self._partition = Partition(self.global_volume_shape, n_views, distributed=distributed,
                                    process_group=process_group, partition=partition,
                                    partition_grid=partition_grid)
        for name in ("rank", "world_size", "space_rank", "view_rank", "space_world_size",
                     "view_world_size", "space_group", "view_group", "partition_grid",
                     "volume_slice", "local_volume_shape", "view_slice"):
            setattr(self, name, getattr(self._partition, name))
        self._process_group = process_group
        surface_trainable = False
        validation_error = None
        surface_metadata = None
        try:
            if isinstance(detector_surface, ParameterizedSurface):
                surface_trainable = any(parameter.requires_grad for parameter in detector_surface.parameters)
            if self.backend != "torch" and detector_surface is not None:
                geometry, spec, surface_trainable, surface_metadata = self._surface_validation_inputs()
                devices = self._devices or (torch.device("cuda", torch.cuda.current_device()),)
                # Validation budgets depend on whether geometry gradients are needed.
                self._geometry_trainable = bool(self._learnable) or surface_trainable
                self._validate_surface_geometry(geometry, spec, devices)
        except (TypeError, ValueError, RuntimeError) as error:
            validation_error = error
        self._partition.preflight(validation_error, surface_metadata)
        self._geometry_trainable = bool(self._learnable) or surface_trainable
        self._validate_geometry_range()
        self._geometry_cache = {}
        self._agree_geometry_layout()
        if self._distributed and self.world_size > 1:
            # Backward issues an extra all_reduce for geometry gradients, so
            # every rank must agree on whether the trajectory requires them.
            backend = torch.distributed.get_backend(process_group)
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if backend == "nccl" else torch.device("cpu")
            )
            flag = 1 if self._geometry_trainable else 0
            bounds = torch.tensor([flag, -flag], device=device)
            torch.distributed.all_reduce(
                bounds, op=torch.distributed.ReduceOp.MAX, group=process_group
            )
            if self.partition == "views" and bounds[0].item() != -bounds[1].item():
                raise ValueError(
                    "all ranks must agree on whether the geometry requires gradients"
                )
            self._geometry_trainable = bool(bounds[0].item())
            if self.partition == "space" and self._geometry_trainable:
                self._learnable = tuple(trajectory)
        self.volume_shape = self.local_volume_shape
        self._planning_volume_shape = (math.ceil(self.global_volume_shape[0] / self.space_world_size),
                                       *self.global_volume_shape[1:])
        self.projection_shape = (
            self.view_slice.stop - self.view_slice.start,
            *self.detector_shape,
        )
        if self.backend == "torch":
            self._reference = ReferenceProjector(self)
            if requested_backend == "auto" and torch.cuda.is_available() and torch.version.hip is None:
                reasons = [reason for applies, reason in (
                    (precision != "fast", f"precision={precision!r}"),
                    (partition == "hybrid", "partition='hybrid'"),
                ) if applies]
                if isinstance(self.voxel_spacing, tuple):
                    try:
                        _native_spacing(self.voxel_spacing)
                    except ValueError as error:
                        reasons.append(str(error))
                warnings.warn(
                    "backend='auto' selected the portable PyTorch backend, not the native CUDA backend, "
                    f"because of {', '.join(reasons)}. The portable backend can be much slower for large "
                    "problems. Pass backend='torch' to select it explicitly and silence this warning.",
                    UserWarning, stacklevel=2,
                )

    def _validate_precision(self, values):
        if self.dtype == torch.float64 and any(
                torch.device(getattr(value, "device", "cpu")).type == "mps"
                for value in values):
            raise ValueError("precision must be 'fast' or 'float32' on MPS; MPS provides no float64")

    def _validate_geometry_range(self):
        if self.dtype == torch.float32 and self.beam in ("fan", "cone") and self.detector_surface is None:
            # Both FP32 backends set up each segment from the endpoint nearer
            # the volume centre. Measure per-axis distances in voxel units.
            spacing = voxel_spacing_tuple(self.voxel_spacing, len(self.global_volume_shape))
            device = next((value.device for value in self._trajectory[:2] if value.is_cuda),
                          self._trajectory[0].device)
            work = _work_dtype(device)
            pitches = torch.tensor(spacing[::-1], device=device, dtype=work)
            distances = torch.stack([
                torch.linalg.vector_norm(
                    component.to(device=device, dtype=work) / pitches,
                    dim=1,
                )
                for component in self._trajectory[:2]
            ])
            _raise_geometry_errors([
                (torch.any(distances.min(dim=0).values > 1e6),
                    "the source or the detector center must lie within 1e6 voxels "
                    "of the volume center in every view"),
                (torch.any(distances > 1e15),
                    "the source and the detector center must lie within 1e15 voxels "
                    "of the volume center"),
            ])

    def _agreement_revision(self):
        surface = self.detector_surface
        values = (*self._learnable, *self._trajectory,
                  *(surface.parameters if isinstance(surface, ParameterizedSurface) else ()))
        # Inference tensors have no version counter. Reconfirm their metadata
        # instead of treating an unobservable in-place update as a cache hit.
        with torch._C._DisableFuncTorch():
            if any(value.is_inference() for value in values):
                return object()
            return id(surface), tuple((id(value), value._version) for value in values)

    def _agree_geometry_layout(self):
        if not (self._distributed and self.world_size > 1):
            return
        surface = self.detector_surface
        if isinstance(surface, ParameterizedSurface):
            kind = "sampled"
            parameters = tuple((tuple(value.shape), str(value.dtype)) for value in surface.parameters)
        else:
            kind, parameters = ("points" if surface is not None else "flat"), ()
        # native_volume_layout sets the element order of reduced backprojections, so ranks must agree on it.
        metadata = (self.partition, self.partition_grid, self.backend, self.precision, self.schedule,
                    self.global_volume_shape, self.beam, self.voxel_spacing,
                    self.detector_spacing, self._n_views, self.detector_shape, kind, parameters,
                    self.native_volume_layout, tuple(str(value.dtype) for value in self._trajectory))
        if self.backend == "torch":
            # Portable collectives follow the tile and ray-batch order, so
            # every rank must derive the same chunks.
            metadata += (self.volume_chunk_shape, self.view_chunk_size, self.detector_chunk_shape)
        self._partition.preflight(
            metadata=metadata, cache_key="geometry layout", revision=self._agreement_revision(),
            mismatch="distributed ranks must agree on geometry, trajectory dtypes, surface layout, "
                     "native volume layout and portable chunk hints",
        )

    def _participation(self):
        if self.backend == "torch" and self.world_size > 1 and torch.is_grad_enabled():
            return torch.zeros((), dtype=self.dtype, device="cpu", requires_grad=True)
        if self.partition == "space" and self._distributed and self.world_size > 1 and torch.is_grad_enabled():
            return torch.zeros((), dtype=torch.float32, device="cpu", requires_grad=True)
        return None

    def _volume_tiles(self, chunk_shape):
        pitches = voxel_spacing_tuple(self.voxel_spacing, len(self.volume_shape))
        offset = tuple((owned.start + local / 2 - global_size / 2) * pitch
                       for owned, local, global_size, pitch in zip(
                           self.volume_slice, self.volume_shape, self.global_volume_shape, pitches))[::-1]
        for spatial, shape, centre in _tiles(self.volume_shape, chunk_shape, self.voxel_spacing):
            yield spatial, shape, tuple(value + shift for value, shift in zip(centre, offset))

    def _geometry_for(self, device, global_slice, geometry=None):
        if geometry is not None:
            return tuple(
                component.detach()[global_slice]
                .to(device=device, dtype=torch.float32)
                .contiguous()
                for component in geometry
            )
        if self._learnable:
            # Learnable geometry changes between calls, so it is staged every time.
            return tuple(
                component.detach()[global_slice]
                .to(device=device, dtype=torch.float32)
                .contiguous()
                for component in self._learnable
            )
        key = (device.index, global_slice.start, global_slice.stop)
        stream = torch.cuda.current_stream(device)
        cached = self._geometry_cache.get(key)
        if cached is None:
            geometry = tuple(
                component[global_slice]
                .to(device=device, dtype=torch.float32, non_blocking=True)
                .contiguous()
                for component in self._trajectory
            )
            ready = torch.cuda.Event()
            ready.record(stream)
            self._geometry_cache[key] = (geometry, ready)
        else:
            geometry, ready = cached
            stream.wait_event(ready)
        for component in geometry:
            component.record_stream(stream)
        return geometry

    def _execution_plan(self, tensor, is_project, output_store=None, geometry_spec=None):
        self._validate_input(tensor, is_project)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to execute the projector")
        input_device = torch.device(getattr(tensor, "device", "cpu"))
        is_cuda = input_device.type == "cuda"
        output_device = torch.device(getattr(output_store, "device", input_device if is_cuda else "cpu"))
        devices = self._devices or (
            input_device if is_cuda else torch.device("cuda", torch.cuda.current_device()),
        )
        local_views = self.projection_shape[0]
        active_devices = devices[:min(len(devices), local_views)]
        foreign_output = output_device.type == "cuda" and any(device != output_device for device in active_devices or devices[:1])
        collective_devices = ()
        if self._distributed and self.world_size > 1:
            collective_devices = (devices[0],)
            if torch.distributed.get_backend(self._process_group) == "nccl":
                collective_devices += (torch.device("cuda", torch.cuda.current_device()),)
        inventory = tuple(dict.fromkeys((
            *active_devices, *((input_device,) if is_cuda else ()),
            *((output_device,) if output_device.type == "cuda" else ()), *collective_devices,
        )))
        surface = self.detector_surface is not None or self.detector_chunk_shape is not None
        volume_elements = math.prod(self.volume_shape)
        projection_elements = math.prod(self.projection_shape)

        full_allowed = (isinstance(tensor, torch.Tensor) and is_cuda and output_store is None
                        and self.volume_chunk_shape is None and self.view_chunk_size is None
                        and self.detector_chunk_shape is None and self.schedule == "auto"
                        and self.partition == "views")

        def full_fits(budgets, allocation_limit, reservation_budget):
            """Whether one launch over the whole volume and all views fits these limits."""
            can_use_full = full_allowed
            for device_rank, device in enumerate(devices):
                shard = _balanced_slice(local_views, device_rank, len(devices))
                views = shard.stop - shard.start
                if views == 0:
                    continue
                # World-point expressions are created only for this device's view shard.
                world_buffers = self._surface_work_buffers(views, self.detector_shape, spec=geometry_spec)
                world_bytes = sum(world_buffers)
                needed = _working_set_bytes(self.beam, self.volume_shape, views, self.detector_shape, surface)
                needed += world_bytes
                if is_cuda and device == input_device:
                    needed += 8 * (volume_elements + projection_elements)
                can_use_full = can_use_full and needed <= budgets[device]
                can_use_full = can_use_full and _largest_buffer_bytes(
                    self.beam, self.volume_shape, views, self.detector_shape, surface
                ) <= allocation_limit
                buffers = _pipeline_buffers(self.beam, self.volume_shape, views, self.detector_shape,
                                            surface, retained=2,
                                            geometry_grad=True, ray_accumulators=1)
                buffers += world_buffers
                can_use_full = can_use_full and max(world_buffers, default=0) <= allocation_limit
                if is_cuda and device == input_device:
                    buffers += (4 * volume_elements,) * 2 + (4 * projection_elements,) * 2
                can_use_full = can_use_full and _reservation_bytes(buffers) <= reservation_budget
            if is_cuda and input_device not in active_devices:
                can_use_full = can_use_full and 8 * (volume_elements + projection_elements) <= budgets[input_device]
            if is_cuda:
                can_use_full = can_use_full and 4 * max(volume_elements, projection_elements) <= allocation_limit
            return can_use_full

        if full_allowed and not (self._distributed and self.world_size > 1):
            # Snapshot-free lower bounds of the budgets below. Each condition of the full path
            # grows with the budgets, so a launch that fits the bounds fits the exact budgets and
            # gets the same plan. Distributed ranks agree on exact budgets, so they skip this.
            bounds = {device: _memory_lower_bounds(device) for device in inventory}
            floor_budgets = {device: bound[0] for device, bound in bounds.items()}
            floor_limit = min((bound[1] for bound in bounds.values()), default=(1 << 63) - 1)
            floor_reservation = (min((bound[2] for bound in bounds.values()), default=(1 << 63) - 1)
                                 if all(floor_budgets.values()) else 0)
            if full_fits(floor_budgets, floor_limit, floor_reservation):
                return None
        observed = {device: _memory_budget(device) for device in inventory}
        budgets = {device: limits[0] for device, limits in observed.items()}
        allocation_limit = min((limits[1] for limits in observed.values()), default=(1 << 63) - 1)
        # A known zero budget rejects metadata-only device inventories before
        # querying their physical streams or allocator snapshots.
        reservation_budget = (min((_reservation_budget(device) for device in inventory),
                                  default=(1 << 63) - 1) if all(budgets.values()) else 0)
        can_use_full = full_fits(budgets, allocation_limit, reservation_budget)

        # CUDA results stay on the caller's device. CPU execution never reserves
        # a full volume/sinogram there. Include transfer scratch on an origin
        # device even when it is not one of the selected compute devices.
        streamed_budgets = dict(budgets)
        if is_cuda and output_store is None:
            streamed_budgets[input_device] -= 4 * max(volume_elements, projection_elements)
            reservation_budget -= _reservation_bytes((4 * max(volume_elements, projection_elements),))
        budget = min(streamed_budgets.values(), default=(1 << 63) - 1)
        if is_cuda and output_store is None and 4 * max(volume_elements, projection_elements) > allocation_limit:
            budget = -1
        if self._distributed and self.world_size > 1:
            control_device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.distributed.get_backend(self._process_group) == "nccl" else torch.device("cpu")
            )
            self._partition.preflight(
                metadata=(self.global_volume_shape, self.volume_chunk_shape,
                          self.view_chunk_size, self.detector_chunk_shape),
                cache_key="native chunks", revision=self._agreement_revision(),
                mismatch="distributed ranks must agree on volume shape and explicit chunk limits",
            )
            agreement = torch.tensor([int(can_use_full), budget, allocation_limit, int(not foreign_output),
                                      reservation_budget], dtype=torch.int64, device=control_device)
            torch.distributed.all_reduce(agreement, op=torch.distributed.ReduceOp.MIN, group=self._process_group)
            can_use_full, budget, allocation_limit, same_output, reservation_budget = agreement.cpu().tolist()
            foreign_output = not same_output
        if can_use_full:
            return None

        chunk = tuple(min(limit, size) for limit, size in zip(
            self.volume_chunk_shape or self._planning_volume_shape, self._planning_volume_shape
        ))
        batch = self.view_chunk_size or min(32, self._n_views)
        pixels = tuple(min(limit, size) for limit, size in zip(
            self.detector_chunk_shape or self.detector_shape, self.detector_shape,
        ))
        if (self.detector_surface is not None and self.volume_chunk_shape is None
                and self.view_chunk_size is None):
            # Automatic geometry batches need at most a full volume or one view.
            points_per_view = math.prod(pixels) * len(self.volume_shape)
            batch = min(batch, max(1, math.prod(self._planning_volume_shape) // points_per_view))
        minimum_shape = (1,) * len(chunk) if self.volume_chunk_shape is None else chunk
        peers = len(active_devices) > 1 or (self._distributed and self.world_size > 1)
        extra_rays = (2 * int(self.partition == "space") + int(is_project and foreign_output)
                      + int(is_project and self.partition == "space" and peers))
        surface_batch = True

        def fits(shape):
            points = surface or pixels != self.detector_shape
            # Legacy offsets are one host snapshot; world points expand on the device.
            host_points = points and self._host_world_points(geometry_spec)
            buffers = _pipeline_buffers(self.beam, shape, batch, pixels, points,
                                        geometry_grad=self._geometry_trainable,
                                        ray_accumulators=extra_rays, peers=peers or foreign_output)
            workspace = self._surface_work_buffers(batch, pixels, spec=geometry_spec,
                                                   streamed=True, batched=surface_batch)
            return (
                sum(buffers) + sum(workspace) <= budget
                and _reservation_bytes(buffers + self._surface_reserved_buffers(
                    batch, pixels, spec=geometry_spec, streamed=True, batched=surface_batch)) <= reservation_budget
                and _largest_buffer_bytes(self.beam, shape, batch, pixels, points) <= allocation_limit
                and max(workspace, default=0) <= allocation_limit
                and _host_geometry_bytes(self.beam, batch, pixels, host_points) <= _pipeline._GEOMETRY_WORK_BYTES
            )

        while not fits(minimum_shape):
            if self.detector_surface is not None and surface_batch:
                surface_batch = False
            elif self.view_chunk_size is None and batch > 1:
                batch = max(1, batch // 2)
            elif self.detector_chunk_shape is None and max(pixels) > 1:
                axis = max(range(len(pixels)), key=pixels.__getitem__)
                smaller = list(pixels)
                smaller[axis] = max(1, smaller[axis] // 2)
                pixels = tuple(smaller)
            else:
                raise RuntimeError("CUDA or host geometry memory budget cannot fit the minimum tile/view/pixel batch; reduce explicit limits")
        while not fits(chunk):
            if self.detector_surface is not None and surface_batch:
                surface_batch = False
                continue
            if self.volume_chunk_shape is not None or max(chunk) == 1:
                raise RuntimeError("CUDA memory budget cannot fit the requested tile/view batch")
            axis = max(range(len(chunk)), key=chunk.__getitem__)
            smaller = list(chunk)
            smaller[axis] = max(1, smaller[axis] // 2)
            chunk = tuple(smaller)
        if not surface_batch:
            # Smaller automatic tiles may now fit the complete workspace.
            surface_batch = True
            if not fits(chunk):
                surface_batch = False
        estimate = _pipeline_bytes(self.beam, chunk, batch, pixels,
                                   surface or pixels != self.detector_shape,
                                   geometry_grad=self._geometry_trainable,
                                   ray_accumulators=extra_rays, peers=peers or foreign_output)
        estimate += sum(self._surface_work_buffers(batch, pixels, spec=geometry_spec,
                                                  streamed=True, batched=surface_batch))
        return _ChunkPlan(chunk, batch, devices, pixels, budget, allocation_limit,
                          estimated_gpu_bytes=estimate, foreign_output=foreign_output,
                          surface_batch=surface_batch,
                          reservation_budget_bytes=reservation_budget,
                          estimated_reserved_bytes=_reservation_bytes(_pipeline_buffers(
                              self.beam, chunk, batch, pixels, surface or pixels != self.detector_shape,
                              geometry_grad=self._geometry_trainable,
                              ray_accumulators=extra_rays, peers=peers or foreign_output)
                              + self._surface_reserved_buffers(batch, pixels, spec=geometry_spec,
                                                               streamed=True, batched=surface_batch)))

    def _surface_capacity(self, views, pixels):
        rank, columns = len(self.volume_shape), 3 if self.beam in _BEAMS_3D else 2
        frames = 4 if self.beam in _BEAMS_3D else 3
        maximum = max(views * math.prod(pixels) * rank, views * rank * frames)
        return max(1, min(math.prod(pixels), _SURFACE_CAPACITY_CAP, (maximum - 1) // columns))

    def _surface_snapshot_buffers(self):
        """Allocator-rounded FP64 bounds for independent geometry snapshots."""
        return ((_allocation_bytes(2 * self._n_views * math.prod(self.detector_shape) * 3),)
                + (_allocation_bytes(2 * self._n_views * len(self.volume_shape)),) * len(self._trajectory))

    def _surface_work_buffers(self, *args, **kwargs):
        """One inventory bounding every surface workspace phase.

        Its total is the largest phase total and its largest entry is the
        largest allocation of any phase. Phases do not overlap in time.
        """
        phases = self._surface_work_phases(*args, **kwargs)
        buffers = list(max(phases, key=sum))
        peak = max(max(phase, default=0) for phase in phases)
        if peak > max(buffers, default=0):
            # The largest total covers the peak allocation: move the excess
            # from the smallest entries into the largest one.
            largest = buffers.index(max(buffers))
            excess, buffers[largest] = peak - buffers[largest], peak
            for index in sorted((i for i in range(len(buffers)) if i != largest), key=buffers.__getitem__):
                taken = min(buffers[index], excess)
                buffers[index] -= taken
                excess -= taken
            buffers = [size for size in buffers if size]
        return tuple(buffers)

    def _surface_reserved_buffers(self, *args, **kwargs):
        """Every surface workspace allocation of a call, for reservation bounds.

        Phases never hold live tensors together, but blocks of one phase can
        leave allocator segments pinned for the next, so all of them count.
        """
        return tuple(size for phase in self._surface_work_phases(*args, **kwargs) for size in phase)

    def _surface_work_phases(self, views, pixels, slots=1, spec=None, *, streamed=False, batched=True):
        """Bound device-local offset staging and world-point expression storage.

        Returns the buffer inventories of phases that never coexist.
        """
        if self.detector_surface is None:
            return ((),)
        if streamed:
            rank, frames = len(self.volume_shape), 4 if self.beam in _BEAMS_3D else 3
            capacity = self._surface_capacity(views, pixels)
            columns = 3 if self.beam in _BEAMS_3D else 2
            shared = spec is not None and spec.kind == "offsets" and spec.shared
            if shared or batched:
                capacity = math.prod(pixels)
            # Batched jobs retain every frame and, unless shared, every offset.
            buffers = (_allocation_bytes(2 * (views if shared or batched else 1) * (frames + (3 if rank == 3 else 0)) * rank),
                       _allocation_bytes(2 * (columns * capacity * (views if batched and not shared else 1) + 1)))
            if self._geometry_trainable:
                # Replay one view and a bounded detector row at a time.
                replay = rank * min(self._surface_capacity(views, pixels), pixels[-1])
                replay_buffers = ((_allocation_bytes(2 * replay),) * 8
                                  + (_allocation_bytes(2 * rank),) * (frames + 3))
                if isinstance(self.detector_surface, ParameterizedSurface):
                    # A CUDA sampler needs a device cotangent for its selected output.
                    replay_buffers += (_allocation_bytes(6 * views * math.prod(pixels)),)
                # Composition frees its workspace before replay starts.
                return buffers, replay_buffers
            return (buffers,)
        elements = views * math.prod(pixels) * 3
        dtype = torch.float64 if spec is None or spec.dtype is None else spec.dtype
        buffers = (torch.empty((), dtype=dtype).element_size() * elements,) * (4 * slots)
        if dtype != torch.float64:
            buffers += (8 * elements,) * slots
        buffers += (views * 3 * 8 * (4 if self.beam in _BEAMS_3D else 3),) * slots
        if spec is None and not isinstance(self.detector_surface, ParameterizedSurface):
            # The preliminary full plan precedes the callback. Admit independent
            # snapshots plus one bounded arena for the callback's saved tensors.
            snapshots = self._surface_snapshot_buffers()
            buffers += (*snapshots, sum(snapshots))
        return (buffers,)

    def _surface_spec(self, frames, offsets):
        dtype = torch.float32
        for component in (*frames[1:], offsets):
            dtype = torch.promote_types(dtype, component.dtype)
        return _GeometrySpec("offsets", dtype=dtype, shared=offsets.ndim == len(self.detector_shape) + 1)

    def _host_world_points(self, spec):
        """Whether the host geometry budget must count world points of each view.

        Shared legacy offsets are one host snapshot whose world points are
        composed on the compute device; per-view offsets and geometry
        gradients keep host work proportional to views x pixels.
        """
        return not (spec is not None and spec.kind == "offsets" and spec.shared
                    and not self._geometry_trainable)

    def _surface_validation_inputs(self):
        """Stage frame metadata once without expanding surface world points."""
        with torch.enable_grad():
            frames = self._learnable or self._trajectory
            surface = self.detector_surface
            if isinstance(surface, ParameterizedSurface):
                frames = tuple(value.to(device="cpu") for value in frames)
                parameters = tuple(value.to(device="cpu") for value in surface.parameters)
                geometry = (*frames, *parameters)
                return (geometry, _GeometrySpec("sampled", surface.sampler, torch.float64),
                        any(value.requires_grad for value in parameters), None)
            offsets = self._surface_offsets()
        return ((*frames, offsets.detach()), self._surface_spec(frames, offsets),
                offsets.requires_grad, (tuple(offsets.shape), str(offsets.dtype)))

    def _validate_surface_geometry(self, geometry, spec, devices, plan=None):
        """Validate owned geometry in batches admitted before any numerical work."""
        local_views = self.view_slice.stop - self.view_slice.start
        for device_rank, device in enumerate(devices):
            shard = _balanced_slice(local_views, device_rank, len(devices))
            if shard.start == shard.stop:
                continue
            batch = min(shard.stop - shard.start, plan.view_chunk_size if plan is not None
                        else self.view_chunk_size or (shard.stop - shard.start))
            pixels = ((plan.detector_chunk_shape or self.detector_shape) if plan is not None else
                      tuple(min(size, limit) for size, limit in zip(
                          self.detector_shape, self.detector_chunk_shape or self.detector_shape)))
            budget, allocation, reservation = _memory_lower_bounds(device)

            def fits():
                buffers = self._surface_work_buffers(batch, pixels, spec=spec)
                return (sum(buffers) <= budget and max(buffers, default=0) <= allocation
                        and _reservation_bytes(buffers) <= reservation
                        and _host_geometry_bytes(self.beam, batch, pixels, self._host_world_points(spec))
                        <= _pipeline._GEOMETRY_WORK_BYTES)

            if not fits():
                budget, allocation = _memory_budget(device)
                reservation = _reservation_budget(device) if budget else 0
            while not fits():
                if batch > 1:
                    batch = max(1, batch // 2)
                elif max(pixels) > 1:
                    axis = max(range(len(pixels)), key=pixels.__getitem__)
                    pixels = tuple(max(1, size // 2) if index == axis else size
                                   for index, size in enumerate(pixels))
                else:
                    raise RuntimeError("CUDA memory budget cannot fit the minimum surface validation batch")
            begin, end = self.view_slice.start + shard.start, self.view_slice.start + shard.stop
            with torch.no_grad():
                for start in range(begin, end, batch):
                    for selected, _ in _pixel_tiles(self.detector_shape, pixels):
                        _sample_geometry(
                            self.beam, self.detector_shape, self.detector_spacing, geometry, spec,
                            slice(start, min(start + batch, end)), selected, self.voxel_spacing,
                            device=device, native_legacy=spec.kind == "offsets",
                        )

    def _validate_input(self, tensor, is_project):
        if not isinstance(tensor, torch.Tensor):
            if not all(hasattr(tensor, name) for name in ("shape", "dtype", "read", "write", "flush")):
                raise TypeError("input must be a torch.Tensor or block store")
            expected_shape = self.volume_shape if is_project else self.projection_shape
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(f"input shape must be {expected_shape}")
            if tensor.dtype not in (torch.float32, torch.float64):
                raise TypeError("input tensor/store must have floating-point dtype")
            return
        expected_shape = self.volume_shape if is_project else self.projection_shape
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"input shape must be {expected_shape}")
        if not torch.is_floating_point(tensor):
            raise TypeError("input tensor must have floating-point dtype")
        if tensor.device.type not in ("cpu", "cuda"):
            raise TypeError("input tensor must be on CPU or CUDA")

    def _run(self, tensor, is_project, reduce_cotangent=False, geometry=None, plan=None, geometry_spec=None):
        self._validate_input(tensor, is_project)
        if plan is not None:
            return self._run_streamed(tensor, is_project, reduce_cotangent, geometry, plan, geometry_spec)
        if not tensor.is_cuda:
            raise TypeError("input tensor must be on CUDA")
        from numba import cuda

        input_device = tensor.device
        devices = self._devices or (input_device,)
        local_views = self.projection_shape[0]

        # All ranks validate their owned geometry before any numerical collective.
        shards, error = [], None
        try:
            for device_rank, device in enumerate(devices):
                local_slice = _balanced_slice(local_views, device_rank, len(devices))
                if local_slice.start == local_slice.stop:
                    continue
                global_slice = slice(
                    self.view_slice.start + local_slice.start,
                    self.view_slice.start + local_slice.stop,
                )
                with torch.cuda.device(device):
                    staged_geometry = (
                        _sample_geometry(
                            self.beam, self.detector_shape, self.detector_spacing, geometry,
                            geometry_spec, global_slice, tuple(slice(0, size) for size in self.detector_shape),
                            self.voxel_spacing, device=device, native_legacy=geometry_spec.kind == "offsets",
                        ) if geometry_spec is not None and geometry_spec.kind in ("offsets", "sampled")
                        else self._geometry_for(device, global_slice, geometry)
                    )
                shards.append((device, local_slice, staged_geometry))
        except (TypeError, ValueError, RuntimeError) as failure:
            error = failure
        if geometry_spec is not None:
            self._partition.preflight(error)
        elif error is not None:
            raise error
        if reduce_cotangent and self._distributed and self.world_size > 1:
            tensor = tensor.detach().clone(memory_format=torch.contiguous_format)
            with torch.cuda.device(input_device):
                torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=self._process_group)

        staged, error = [], None
        try:
            for device, local_slice, staged_geometry in shards:
                source = tensor if is_project else tensor[local_slice]
                with torch.cuda.device(device):
                    staged_input = source.to(device=device, dtype=torch.float32, non_blocking=True)
                    # Preserve the native 3D layout when the input already uses it.
                    if not (is_project and self.beam in _BEAMS_3D and staged_input.permute(2, 1, 0).is_contiguous()):
                        staged_input = staged_input.contiguous()
                staged.append((device, staged_input, staged_geometry))
        except (TypeError, ValueError, RuntimeError) as failure:
            error = failure
        if geometry_spec is not None:
            self._partition.preflight(error)
        elif error is not None:
            raise error

        # Keep all outputs alive until every device has launched its shard.
        numeric = _NumericalFailure(self._distributed and self.world_size > 1)
        outputs = []
        for device, staged_input, geometry in staged:
            with torch.cuda.device(device), cuda.gpus[device.index]:
                output = numeric.attempt(self._project_raw if is_project else self._backproject_raw,
                                         staged_input, geometry)
            outputs.append((device, output))
        if numeric.error is not None:
            # No local result: a backprojection joins the SUM below with zeros.
            outputs = []

        with torch.cuda.device(input_device):
            if is_project:
                pieces = [
                    output.to(device=input_device, non_blocking=True)
                    for _, output in outputs
                ]
                if len(pieces) == 1:
                    result = pieces[0]
                elif pieces:
                    result = torch.cat(pieces, dim=0)
                else:
                    result = torch.empty(
                        self.projection_shape, dtype=torch.float32, device=input_device
                    )
                self._partition.settle(numeric.error)
                return result

            # With native_volume_layout every rank holds its 3D result in the native (W, H, D) order,
            # so collectives reduce the same element order on every rank.
            native = self.native_volume_layout and self.beam in _BEAMS_3D and self.detector_surface is None
            if len(outputs) == 1:
                result = outputs[0][1].to(device=input_device, non_blocking=True)
            else:
                if native:
                    D, H, W = self.volume_shape
                    result = torch.empty_strided(self.volume_shape, (1, D, D * H), dtype=torch.float32,
                                                 device=input_device).zero_()
                else:
                    result = torch.zeros(
                        self.volume_shape, dtype=torch.float32, device=input_device
                    )
                for _, output in outputs:
                    result.add_(output.to(device=input_device, non_blocking=True))
            if self._distributed and self.world_size > 1:
                reduced = result.permute(2, 1, 0) if native else result
                if not reduced.is_contiguous():
                    raise RuntimeError(f"{self.beam} backprojection result is not in the layout every rank reduces")
                torch.distributed.all_reduce(
                    reduced,
                    op=torch.distributed.ReduceOp.SUM,
                    group=self._process_group,
                )
            self._partition.settle(numeric.error)
            return result

    def _view_rounds(self, plan):
        """Yield rounds of view batches with at most one batch per device.

        A round launches on every device before any result is collected, so
        the devices compute concurrently while each holds one batch at a time.
        """
        local_views = self.projection_shape[0]
        shards = [
            _balanced_slice(local_views, device_rank, len(plan.devices))
            for device_rank in range(len(plan.devices))
        ]
        longest = max(shard.stop - shard.start for shard in shards)
        for offset in range(0, longest, plan.view_chunk_size):
            batches = []
            for device, shard in zip(plan.devices, shards):
                start = shard.start + offset
                if start >= shard.stop:
                    continue
                stop = min(start + plan.view_chunk_size, shard.stop)
                batches.append((device, slice(start, stop), slice(
                    self.view_slice.start + start, self.view_slice.start + stop
                )))
            yield batches

    def _tile_geometry(self, geometry, global_slice, centre, device, pixels=None, geometry_spec=None):
        components = geometry if geometry is not None else self._trajectory
        surface = geometry_spec is not None and geometry_spec.kind in ("sampled", "offsets")
        device = device if surface else None
        points = surface or (
            pixels is not None and (self.detector_chunk_shape is not None or
                                    tuple(item.stop - item.start for item in pixels) != self.detector_shape)
        )
        if geometry_spec is not None and geometry_spec.kind == "points":
            components = (components[0][global_slice], components[1][(global_slice, *pixels)])
        elif points:
            components = _sample_geometry(
                self.beam, self.detector_shape, self.detector_spacing, components,
                geometry_spec, global_slice, pixels, self.voxel_spacing,
                device=device if surface else None,
                native_legacy=surface and geometry_spec.kind == "offsets",
            )
        else:
            components = tuple(component[global_slice] for component in components)
        translated = []
        for index, component in enumerate(components):
            dtype = torch.promote_types(torch.float32, component.dtype)
            if self.beam in _BEAMS_3D and isinstance(self.voxel_spacing, tuple) and len(components) == 4:
                # Preserve slab translations before staging the native FP32 frame.
                dtype = torch.float64
            value = component.detach().to(
                device=component.device if surface else "cpu",
                dtype=dtype,
            )
            position = index == 1 or (index == 0 and self.beam not in _PARALLEL_BEAMS)
            if position:
                value = value - value.new_tensor(centre)
            translated.append(value if device is None else value.to(device=device, dtype=torch.float32).contiguous())
        return tuple(translated)

    def _run_streamed(self, tensor, is_project, reduce_cotangent, geometry, plan, geometry_spec=None):
        output_device = tensor.device
        shape = self.projection_shape if is_project else self.volume_shape
        result = torch.empty(shape, dtype=torch.float32, device=output_device)
        source = (_ReducedInput(tensor) if reduce_cotangent and self._distributed and self.world_size > 1
                  else TensorStore(tensor))
        self._run_store_streamed(source, TensorStore(result), is_project,
                                 geometry, plan, geometry_spec)
        return result

    def _run_store_streamed(self, source, sink, is_project, geometry, plan, geometry_spec):
        self.last_execution_stats = None
        try:
            if geometry_spec is not None and (geometry_spec.kind == "offsets" or
                                             (geometry_spec.kind == "sampled" and self.world_size > 1)):
                error = None
                try:
                    self._validate_surface_geometry(geometry, geometry_spec, plan.devices, plan)
                except (TypeError, ValueError, RuntimeError) as failure:
                    error = failure
                self._partition.preflight(error)
            chosen, pilots, cached = self._choose_schedule(source, sink, is_project, geometry, plan, geometry_spec)
            stats = self._execution_stats(chosen, is_project)
            stats["d2h_bytes"] = _consume_snapshot_d2h_bytes(self)
            stats["pilot"], stats["selection_cached"] = pilots, cached
            # Over NCCL, a rank whose launch failed skips its later launches but
            # keeps every collective of the schedule; settle then raises on every
            # rank. Over other backends a launch error raises at once.
            numeric = _NumericalFailure(self._distributed and self.world_size > 1
                                        and torch.distributed.get_backend(self._process_group) == "nccl")
            if self.partition == "space" and is_project:
                self._space_project(source, sink, geometry, chosen, geometry_spec, stats, numeric)
            elif self.partition == "space" and getattr(source, "reduced", False):
                self._space_back_reduced(source, sink, geometry, chosen, geometry_spec, stats, numeric=numeric)
            else:
                self._execute_schedule(source, sink, is_project, geometry, chosen, geometry_spec, stats, numeric)
            if numeric.drain:
                self._partition.settle(numeric.error)
            self.last_execution_stats = stats
        except BaseException:
            self.last_execution_stats = None
            raise

    def _execution_stats(self, plan, is_project):
        return dict(operation="project" if is_project else "backproject", schedule=plan.schedule,
                    chunk_shape=tuple(plan.chunk_shape), view_chunk_size=plan.view_chunk_size,
                    detector_chunk_shape=tuple(plan.detector_chunk_shape or self.detector_shape),
                    surface_batch=plan.surface_batch,
                    window_size=plan.window_size, gpu_budget_bytes=plan.gpu_budget_bytes,
                    estimated_gpu_bytes=plan.estimated_gpu_bytes,
                    reservation_budget_bytes=plan.reservation_budget_bytes,
                    estimated_reserved_bytes=plan.estimated_reserved_bytes, pinned_bytes_peak=0,
                    h2d_bytes=0, d2h_bytes=0, p2p_bytes=0, kernel_launches=0,
                    layout_preparations=0, collective_calls=0, collective_bytes=0, pilot=[],
                    **({"fallback_reason": plan.fallback_reason} if plan.fallback_reason else {}))

    def _candidate_plans(self, plan, is_project, spec):
        pixels = plan.detector_chunk_shape or self.detector_shape
        volume_shape = self._planning_volume_shape
        points = spec is not None or self.detector_chunk_shape is not None or pixels != self.detector_shape
        peers = len(plan.devices) > 1 or (self._distributed and self.world_size > 1) or plan.foreign_output

        def size(shape, slots=1, retained=1, ray_accumulators=0):
            return _pipeline_bytes(self.beam, shape, plan.view_chunk_size, pixels, points,
                                   slots=slots, retained=retained, geometry_grad=self._geometry_trainable,
                                   peers=peers, ray_accumulators=ray_accumulators) + sum(
                                       self._surface_work_buffers(plan.view_chunk_size, pixels, slots, spec,
                                                                  streamed=True, batched=plan.surface_batch))

        def reserved(shape, slots=1, retained=1, ray_accumulators=0):
            return _reservation_bytes(_pipeline_buffers(
                self.beam, shape, plan.view_chunk_size, pixels, points,
                slots=slots, retained=retained, geometry_grad=self._geometry_trainable,
                peers=peers, ray_accumulators=ray_accumulators)
                + self._surface_reserved_buffers(plan.view_chunk_size, pixels, slots, spec,
                                                 streamed=True, batched=plan.surface_batch))

        shapes = [plan.chunk_shape]
        if self.volume_chunk_shape is None and len(volume_shape) == 3:
            slab = list(volume_shape)
            def fits(candidate):
                return (size(tuple(candidate)) <= plan.gpu_budget_bytes
                        and reserved(tuple(candidate)) <= plan.reservation_budget_bytes
                        and _largest_buffer_bytes(self.beam, candidate, plan.view_chunk_size, pixels, points)
                        <= plan.allocation_limit)
            while not fits(slab) and slab[0] > 1:
                slab[0] = max(1, slab[0] // 2)
            slab_fits = fits(slab)
            block = list(plan.chunk_shape)
            while sum(a < b for a, b in zip(block, volume_shape)) < 2 and max(block) > 1:
                axis = max(range(len(block)), key=block.__getitem__)
                block[axis] = max(1, block[axis] // 2)
            shapes = [tuple(slab), tuple(block)] if slab_fits else [plan.chunk_shape, tuple(block)]
        shapes = list(dict.fromkeys(shapes))[:2]
        candidates = []
        for shape in shapes:
            count = math.prod(math.ceil(size / part) for size, part in zip(volume_shape, shape))
            common_views = self._n_views if self.partition == "space" else math.ceil(self._n_views / self.world_size)
            batches = math.ceil(max(1, common_views) / plan.view_chunk_size)
            singleton = count == batches == 1 and pixels == self.detector_shape
            for schedule in (("views",) if self.partition == "space" and is_project else
                             ("spatial",) if singleton and self.schedule == "auto" else
                             ("spatial", "views", "window")):
                retained = count if schedule == "views" and not is_project else min(2, count) if schedule == "window" else 1
                slots = 2
                extra_rays = 2 if self.partition == "space" or (is_project and schedule == "views" and count > 1) else 0
                extra_rays += int(is_project and plan.foreign_output)
                extra_rays += int(is_project and self.partition == "space" and peers)
                estimate = size(shape, slots, retained, extra_rays)
                reservation = (reserved(shape, slots, retained, extra_rays)
                               if estimate <= plan.gpu_budget_bytes else (1 << 63) - 1)
                host_points = points and self._host_world_points(spec)
                host_fits = 2 * _host_geometry_bytes(self.beam, plan.view_chunk_size, pixels, host_points) <= _pipeline._GEOMETRY_WORK_BYTES
                if (estimate > plan.gpu_budget_bytes
                        or reservation > plan.reservation_budget_bytes or not host_fits):
                    if schedule == "window":
                        continue
                    slots, estimate = 1, size(shape, 1, retained, extra_rays)
                    reservation = (reserved(shape, slots, retained, extra_rays)
                                   if estimate <= plan.gpu_budget_bytes else (1 << 63) - 1)
                if estimate > plan.gpu_budget_bytes or reservation > plan.reservation_budget_bytes:
                    continue
                candidates.append(replace(plan, chunk_shape=shape, schedule=schedule,
                                          window_size=retained, slots=slots, estimated_gpu_bytes=estimate,
                                          estimated_reserved_bytes=reservation,
                                          fallback_reason="two-slot pipeline exceeds CUDA allocation or reservation budget" if slots == 1 else ""))
        if self.partition == "space" and is_project:
            if not candidates:
                raise RuntimeError("CUDA memory budget cannot fit a resident spatial-partition ray batch")
            return [replace(candidates[0], fallback_reason="space projection retains complete ray batches before SUM")]
        if self.schedule != "auto":
            selected = [candidate for candidate in candidates if candidate.schedule == self.schedule]
            if selected:
                return selected[:1]
            spatial = [candidate for candidate in candidates if candidate.schedule == "spatial"]
            if spatial:
                return [replace(spatial[0], fallback_reason="requested schedule accumulators/window exceed CUDA budget")]
            raise RuntimeError("CUDA memory budget cannot fit the requested schedule accumulators")
        return candidates

    def _plan_buffers(self, plan, is_project, spec):
        pixels = plan.detector_chunk_shape or self.detector_shape
        points = spec is not None or self.detector_chunk_shape is not None or pixels != self.detector_shape
        peers = len(plan.devices) > 1 or (self._distributed and self.world_size > 1) or plan.foreign_output
        count = math.prod(math.ceil(size / part) for size, part in zip(self._planning_volume_shape, plan.chunk_shape))
        extra_rays = 2 if self.partition == "space" or (is_project and plan.schedule == "views" and count > 1) else 0
        extra_rays += int(is_project and plan.foreign_output)
        extra_rays += int(is_project and self.partition == "space" and peers)
        return _pipeline_buffers(
            self.beam, plan.chunk_shape, plan.view_chunk_size, pixels, points,
            slots=plan.slots, retained=plan.window_size, geometry_grad=self._geometry_trainable,
            peers=peers, ray_accumulators=extra_rays) + self._surface_reserved_buffers(
                plan.view_chunk_size, pixels, plan.slots, spec, streamed=True, batched=plan.surface_batch)

    def _choose_schedule(self, source, sink, is_project, geometry, plan, spec):
        candidates = self._candidate_plans(plan, is_project, spec)
        if not candidates:
            raise RuntimeError("CUDA memory budget cannot fit a streamed schedule")
        key = (is_project, plan.chunk_shape, plan.view_chunk_size, plan.detector_chunk_shape,
               tuple(device.index for device in plan.devices), str(source.dtype), plan.gpu_budget_bytes,
               plan.allocation_limit, plan.reservation_budget_bytes,
               str(getattr(source, "device", "cpu")), str(getattr(sink, "device", "cpu")),
               spec.kind if spec is not None else "flat", self.schedule, plan.surface_batch,
               spec.shared if spec is not None else False)
        collective = self._distributed and self.world_size > 1
        if not collective and key in self._schedule_cache:
            return self._schedule_cache[key], [], True
        pilots = []
        index, failed = 0, None
        if self.schedule == "auto" and len(candidates) > 1 and (not collective or self.rank == 0):
            try:
                for candidate in candidates:
                    pilots.append(self._pilot_candidate(source, sink, is_project, geometry, candidate, spec))
            except Exception as error:
                if not collective:
                    raise
                failed = error
            else:
                # Scale measured prefixes to the full workload; bytes break ties.
                def cost(item):
                    pilot = pilots[item[0]]
                    return (pilot["estimated_elapsed_ms"],
                            pilot["estimated_h2d_bytes"] + pilot["estimated_d2h_bytes"])
                index = min(enumerate(candidates), key=cost)[0]
        if collective:
            # None selects no schedule: the root's pilot launch failed.
            selection = [index if failed is None else None]
            root = torch.distributed.get_global_rank(self._process_group, 0) if self._process_group is not None else 0
            torch.distributed.broadcast_object_list(selection, src=root, group=self._process_group)
            if selection[0] is None:
                self._partition.settle(failed)
            index = selection[0]
        chosen = candidates[index]
        if not collective:
            self._schedule_cache[key] = chosen
        return chosen, pilots, False

    def _pool_elements(self, plan, spec):
        pixels = plan.detector_chunk_shape or self.detector_shape
        rank, rays = len(self.volume_shape), plan.view_chunk_size * math.prod(pixels)
        points = spec is not None or self.detector_chunk_shape is not None or pixels != self.detector_shape
        geometry = rays * rank if points else plan.view_chunk_size * rank
        batch = (plan.view_chunk_size * rank + geometry if points else
                 geometry * (4 if self.beam in _BEAMS_3D else 3))
        return max(math.prod(plan.chunk_shape), rays + batch)

    def _native_operand(self, numeric, source, spatial, shape, pipe, is_project):
        """A native tile that a collective reads. After a local error it is zeros, so the rank still joins."""
        native = numeric.attempt(self._native_tile, source, spatial, shape, pipe, is_project)
        return self._stand_in(pipe, shape[::-1] if self.beam in ("cone", "parallel3d") else shape) if native is None else native

    @staticmethod
    def _stand_in(pipe, shape):
        """Zeros that a rank whose local work failed sends into a collective it still joins."""
        with torch.cuda.device(pipe.device), torch.cuda.stream(pipe.compute):
            return torch.zeros(shape, dtype=torch.float32, device=pipe.device)

    def _native_tile(self, source, spatial, shape, pipe, is_project):
        pipe.reclaim_output()
        if len(pipe.host) == 1:
            # A single-slot plan budgets only one live producer epoch.
            pipe.event(pipe.compute).synchronize()
        staged = pipe.empty(shape if is_project or self.beam not in _BEAMS_3D else shape[::-1])
        if is_project:
            ready = pipe.upload_store(source, spatial, staged)
            with torch.cuda.stream(pipe.compute):
                pipe.compute.wait_event(ready)
                staged.record_stream(pipe.compute)
                native = _prepare_volume(self.beam, staged)
                pipe.stats["layout_preparations"] += 1
        else:
            native = staged
            with torch.cuda.stream(pipe.compute):
                pipe.compute.wait_event(pipe.event(pipe.upload))
                native.record_stream(pipe.compute)
                native.zero_()
        return native

    def _surface_geometry_into(self, geometry, spec, views, pixels, centre, targets, pipe, groups, offsets=None):
        """Compose on the upload stream into the reusable native geometry buffers."""
        from numba import cuda
        from .kernels.surface_geometry import compose_surface

        rank, frame_count = len(self.volume_shape), 4 if self.beam in _BEAMS_3D else 3
        count = views.stop - views.start
        pixel_shape = tuple(selected.stop - selected.start for selected in pixels)
        # Offsets sampled here derive from the snapshot and the pixel tile;
        # offsets supplied by the caller may differ per batch and are not cached.
        cacheable = offsets is None
        if offsets is None:
            offsets = _sample_offsets(self.beam, self.detector_shape, self.detector_spacing,
                                      geometry, spec, views, pixels)
        origin = torch.cuda.current_stream(offsets.device) if offsets.is_cuda else None
        frames = geometry[:frame_count]
        frame_origins = tuple(torch.cuda.current_stream(value.device) for value in frames if value.is_cuda)
        common = torch.float32
        for value in (*frames, offsets):
            common = torch.promote_types(common, value.dtype)
        frame32 = tuple((torch.promote_types(torch.float32, value.dtype)
                         if spec.kind == "offsets" else common) == torch.float32 for value in frames)
        if len(frame32) == 3:
            frame32 += (True,)
        offset32 = ((torch.promote_types(torch.float32, offsets.dtype)
                     if spec.kind == "offsets" else common) == torch.float32)
        # Offsets shared by all views are staged once per call and composed
        # with one launch for all views instead of per view and row segment.
        shared = spec.kind == "offsets" and offsets.ndim == len(pixel_shape) + 1
        batched = shared or groups.get("_surface_batch", True)
        pixel_count = math.prod(pixel_shape)
        # One packed frame packet per view: source, center, axes, normal and
        # float32 cross-product scratch. Shared offsets pack every view of a job.
        stride = (frame_count + (3 if rank == 3 else 0)) * rank
        if "_surface_workspace" not in groups:
            maximum_views = groups.get("_max_geometry", (count * rank,))[0] // rank
            capacity = (groups.get("_max_rays", count * pixel_count) // maximum_views
                        if batched else self._surface_capacity(count, pixel_shape))
            groups["_surface_workspace"] = (
                pipe.empty((maximum_views if batched else 1) * stride, dtype=torch.float64),
                pipe.empty(rank * capacity * (maximum_views if batched and not shared else 1) + 1,
                           dtype=torch.float64), capacity,
            )
        packed_frames, packed_offsets, capacity = groups["_surface_workspace"]
        columns = (0, 1, 2) if rank == 3 else (0, 2)
        source, points = targets[0].view(count, rank), targets[1].view(count, -1, rank)
        # A workspace sized for an earlier, smaller tile keeps the segment path.
        shared = shared and capacity >= pixel_count
        batched = batched and capacity >= pixel_count
        if batched and packed_frames.numel() < count * stride:
            # Earlier launches on the upload stream may still read the smaller buffer.
            pipe.retain(pipe.event(pipe.upload), packed_frames, None)
            packed_frames = pipe.empty(count * stride, dtype=torch.float64)
            if not shared:
                pipe.retain(pipe.event(pipe.upload), packed_offsets, None)
                packed_offsets = pipe.empty(rank * capacity * count + 1, dtype=torch.float64)
            groups["_surface_workspace"] = (packed_frames, packed_offsets, capacity)
        # Every job of a call slices the same offset snapshot: stage it once per
        # call, pixel tile and workspace. The key holds the snapshot and the
        # workspace, so neither a later snapshot reusing storage nor a recreated
        # workspace can match it.
        if shared and cacheable:
            staged_key = (geometry[frame_count], packed_offsets, tuple((part.start, part.stop) for part in pixels))
            restage = not ("_surface_shared_staged" in groups
                           and groups["_surface_shared_staged"][0] is staged_key[0]
                           and groups["_surface_shared_staged"][1] is staged_key[1]
                           and groups["_surface_shared_staged"][2] == staged_key[2])
        else:
            restage = batched
            groups.pop("_surface_shared_staged", None)
        with torch.cuda.device(pipe.device), torch.cuda.stream(pipe.upload), cuda.gpus[pipe.device.index]:
            if origin is not None:
                pipe.upload.wait_stream(origin)
            for frame_origin in frame_origins:
                pipe.upload.wait_stream(frame_origin)
            packed_offsets[-1].zero_()
            stream = _get_numba_external_stream_for(pipe.upload)
            arrays = tuple(TorchCUDABridge.tensor_to_cuda_array(value)
                           for value in (packed_frames, packed_offsets, source, points))
            if restage:
                # Preserve strided sampler outputs: copy directly into admitted
                # column storage without flattening the input into a temporary.
                offset_views = 1 if shared else count
                packed = packed_offsets[:offset_views * rank * capacity].view(offset_views, rank, capacity)
                selected_offsets = offsets.detach()
                if selected_offsets.ndim == len(pixel_shape) + 1:
                    selected_offsets = selected_offsets.unsqueeze(0)
                if offsets.is_cuda:
                    for column, original in enumerate(columns):
                        target = packed[:, column, :pixel_count].view(offset_views, *pixel_shape)
                        value = selected_offsets[..., original].expand(offset_views, *pixel_shape)
                        _pipeline._copy(target, value, pipe.stats)
                        pipe.retain(pipe.event(pipe.upload), value, packed_offsets)
                elif offset_views * rank * capacity * 8 > _pipeline._GEOMETRY_WORK_BYTES:
                    # Bound host packing while retaining batched device composition.
                    for column, original in enumerate(columns):
                        value = selected_offsets[..., original].expand(offset_views, *pixel_shape)
                        for local in range(offset_views):
                            target = packed[local, column, :pixel_count].view(pixel_shape)
                            for fragment in _pipeline._fragments(
                                    pixel_shape, _pipeline._GEOMETRY_WORK_BYTES // 8):
                                host = value[local][fragment].to(dtype=torch.float64).contiguous()
                                _pipeline._copy(target[fragment], host, pipe.stats)
                                pipe.retain(pipe.event(pipe.upload), host, packed_offsets)
                else:
                    host = torch.empty((offset_views, rank, capacity), dtype=torch.float64)
                    for column, original in enumerate(columns):
                        host[:, column, :pixel_count].view(offset_views, *pixel_shape).copy_(
                            selected_offsets[..., original])
                    _pipeline._copy(packed, host, pipe.stats)
                    pipe.retain(pipe.event(pipe.upload), host, packed_offsets)
                if shared and cacheable:
                    groups["_surface_shared_staged"] = staged_key
            if batched:
                # Stage the frame packets of every view in one transfer and
                # compose all views with one launch; grid row y composes view y.
                block = packed_frames[:count * stride].view(count, stride)
                if frame_origins:
                    for index, value in enumerate(frames):
                        selected = value[views].detach()
                        _pipeline._copy(block[:, index * rank:(index + 1) * rank], selected, pipe.stats)
                        pipe.retain(pipe.event(pipe.upload), selected, packed_frames)
                else:
                    packet = torch.zeros((count, stride), dtype=torch.float64)
                    for index, value in enumerate(frames):
                        packet[:, index * rank:(index + 1) * rank].copy_(value[views].detach())
                    _pipeline._copy(block, packet, pipe.stats)
                    pipe.retain(pipe.event(pipe.upload), packet, packed_frames)
                if rank == 3:
                    normal = block[:, 4 * rank:5 * rank]
                    axis_u, axis_v = block[:, 2 * rank:3 * rank], block[:, 3 * rank:4 * rank]
                    if frame32[2] and frame32[3]:
                        scratch = block.view(torch.float32)[:, 10 * rank:13 * rank]
                        scratch[:, :rank].copy_(axis_u)
                        scratch[:, rank:2 * rank].copy_(axis_v)
                        torch.linalg.cross(scratch[:, :rank], scratch[:, rank:2 * rank], dim=1,
                                           out=scratch[:, 2 * rank:])
                        normal.copy_(scratch[:, 2 * rank:])
                    else:
                        torch.linalg.cross(axis_u, axis_v, dim=1, out=normal)
                for first in range(0, count, 65535):
                    rows = min(65535, count - first)
                    compose_surface[((pixel_count + 127) // 128, rows), 128, stream](
                        TorchCUDABridge.tensor_to_cuda_array(block[first:first + rows].reshape(-1)),
                        *arrays[1:], first, 0, pixel_count, capacity, rank,
                        self.beam in _PARALLEL_BEAMS, frame32, offset32,
                        tuple(centre) + (0.,) * (3 - rank), self.voxel_spacing,
                    )
            for local in range(0 if batched else count):
                packet = torch.cat([value[views.start + local].detach().to(device="cpu", dtype=torch.float64)
                                    for value in frames])
                _pipeline._copy(packed_frames[:frame_count * rank], packet, pipe.stats)
                pipe.retain(pipe.event(pipe.upload), packet, packed_frames)
                if rank == 3:
                    normal = packed_frames[4 * rank:5 * rank]
                    axis_u, axis_v = packed_frames[2 * rank:3 * rank], packed_frames[3 * rank:4 * rank]
                    if frame32[2] and frame32[3]:
                        scratch = packed_frames.view(torch.float32)[10 * rank:13 * rank]
                        scratch[:rank].copy_(axis_u)
                        scratch[rank:2 * rank].copy_(axis_v)
                        torch.linalg.cross(scratch[:rank], scratch[rank:2 * rank], out=scratch[2 * rank:])
                        normal.copy_(scratch[2 * rank:])
                    else:
                        torch.linalg.cross(axis_u, axis_v, out=normal)
                selected = offsets[local] if offsets.ndim == len(pixel_shape) + 2 else offsets
                for row in range(pixel_shape[0] if rank == 3 else 1):
                    line = selected[row] if rank == 3 else selected
                    for start in range(0, pixel_shape[-1], capacity):
                        size = min(capacity, pixel_shape[-1] - start)
                        for column, original in enumerate(columns):
                            value = line[start:start + size, original]
                            if not value.is_cuda:
                                value = value.to(dtype=torch.float64)
                            _pipeline._copy(packed_offsets[column * capacity:column * capacity + size], value, pipe.stats)
                            pipe.retain(pipe.event(pipe.upload), value, packed_offsets)
                        compose_surface[(size + 127) // 128, 128, stream](
                            *arrays, local, row * pixel_shape[-1] + start, size, capacity, rank,
                            self.beam in _PARALLEL_BEAMS, frame32, offset32,
                            tuple(centre) + (0.,) * (3 - rank), self.voxel_spacing,
                        )
            ready = pipe.event(pipe.upload)
        ready.synchronize()
        error = int(packed_offsets[-1].item())
        if error:
            messages = {
                1: "surface world coordinates must be finite in float32",
                2: "source and detector surface pixels must differ",
                3: "surface source or pixel must lie within 1e6 voxels",
                4: "surface coordinates must lie within 1e15 voxels",
            }
            raise ValueError(messages[error])
        return ready

    def _ray_job(self, source, native, geometry, centre, local, global_views, pixels,
                 spec, pipe, groups, index, is_project, before_launch=None,
                 geometry_vjp=False, cpu_geometry=None, cached_rays=None, after_launch=None,
                 sampled_offsets=None, numeric=None):
        from numba import cuda

        if numeric is None:
            # Without a call-level tracker a launch error raises at once.
            numeric = _NumericalFailure(False)
        shape = (local.stop - local.start, *(value.stop - value.start for value in pixels))
        prefetch = groups.get(index, {}).pop("prefetch", None)
        surface = spec is not None and spec.kind in ("offsets", "sampled") and cpu_geometry is None
        if surface:
            sizes = (shape[0] * len(self.volume_shape), math.prod(shape) * len(self.volume_shape))
        else:
            cpu_geometry = (prefetch["geometry"] if prefetch is not None else
                            self._tile_geometry(geometry, global_views, centre, None, pixels, spec)
                            if cpu_geometry is None else cpu_geometry)
            sizes = tuple(value.numel() for value in cpu_geometry)
        buffers = self._ray_buffers(groups, index, pipe, shape, sizes)
        if buffers["done"] is not None:
            pipe.upload.wait_event(buffers["done"])
        ray_owner = groups[prefetch["ray_index"]] if prefetch is not None else buffers
        rays = ray_owner["rays"][:math.prod(shape)].view(shape) if cached_rays is None else cached_rays
        staged_geometry = [target[:size] for target, size in zip(buffers["geometry"], sizes)] if surface else []
        if surface:
            rank = len(self.volume_shape)
            staged_geometry = [staged_geometry[0].view(shape[0], rank),
                               staged_geometry[1].view(*shape, rank)]
        ready = prefetch["ready"] if prefetch is not None else None
        if surface:
            if prefetch is None:
                ready = self._surface_geometry_into(geometry, spec, global_views, pixels, centre,
                                                    staged_geometry, pipe, groups, sampled_offsets)
        else:
            for original, target in zip(cpu_geometry, buffers["geometry"]):
                value = target[:original.numel()].view(original.shape)
                if prefetch is None:
                    ready = pipe.upload_tensor(original, value)
                staged_geometry.append(value)
        if not is_project and cached_rays is None and not (prefetch is not None and prefetch["rays"]):
            ready = pipe.upload_store(source, (local, *pixels), rays)
        if before_launch is not None:
            callback = before_launch(rays)
            if callback is not None:
                after_launch = callback
        with torch.cuda.device(pipe.device), torch.cuda.stream(pipe.compute), cuda.gpus[pipe.device.index]:
            pipe.compute.wait_event(ready)
            if buffers["done"] is not None:
                pipe.compute.wait_event(buffers["done"])
            for value in (native, rays, *staged_geometry):
                value.record_stream(pipe.compute)
            if geometry_vjp:
                spacing = self.detector_spacing if self.beam in _BEAMS_3D else self.detector_spacing[0]
                parts = _geometry_vjp(self.beam, None, rays, tuple(staged_geometry), spacing,
                                      self.voxel_spacing, prepared_volume=native)
            elif is_project:
                numeric.attempt(_project_into, self.beam, native, tuple(staged_geometry), self.detector_spacing,
                                self.voxel_spacing, rays, after_launch=after_launch)
            else:
                numeric.attempt(_backproject_into, self.beam, rays, tuple(staged_geometry), self.detector_spacing,
                                self.voxel_spacing, native, after_launch=after_launch)
            pipe.stats["kernel_launches"] += 1
            done = pipe.event(pipe.compute)
            buffers["done"] = done
            ray_owner["done"] = done
        return parts if geometry_vjp else rays, done, buffers, ray_owner

    def _ray_buffers(self, groups, index, pipe, shape, sizes):
        if index not in groups:
            groups[index] = dict(rays=pipe.empty(groups.get("_max_rays", math.prod(shape))),
                                 geometry=[pipe.empty(size) for size in groups.get("_max_geometry", sizes)],
                                 done=None)
        return groups[index]

    def _groups_for(self, plan, spec):
        rank, pixels = len(self.volume_shape), plan.detector_chunk_shape or self.detector_shape
        rays = plan.view_chunk_size * math.prod(pixels)
        points = spec is not None or self.detector_chunk_shape is not None or pixels != self.detector_shape
        sizes = ((plan.view_chunk_size * rank, rays * rank) if points
                 else (plan.view_chunk_size * rank,) * (4 if self.beam in _BEAMS_3D else 3))
        return {"_max_rays": rays, "_max_geometry": sizes, "_surface_batch": plan.surface_batch}

    def _prefetch_job(self, job, source, geometry, spec, transfer, groups, index, is_project,
                      native, reduced, active_rays, next_epoch=False):
        device, local, global_views, pixels, tile_index, spatial, tile_shape, centre = job
        pipe = transfer.for_device(device)
        shape = (local.stop - local.start, *(item.stop - item.start for item in pixels))
        surface = spec is not None and spec.kind in ("offsets", "sampled")
        cpu_geometry = None if surface else self._tile_geometry(geometry, global_views, centre, None, pixels, spec)
        sizes = ((shape[0] * len(self.volume_shape), math.prod(shape) * len(self.volume_shape))
                 if surface else tuple(value.numel() for value in cpu_geometry))
        buffers = self._ray_buffers(groups[device], index, pipe, shape, sizes)
        if surface:
            rank = len(self.volume_shape)
            targets = [buffers["geometry"][0][:sizes[0]].view(shape[0], rank),
                       buffers["geometry"][1][:sizes[1]].view(*shape, rank)]
        else:
            targets = [target[:value.numel()].view(value.shape)
                       for value, target in zip(cpu_geometry, buffers["geometry"])]
        inputs = [] if surface else list(cpu_geometry)
        read_rays = not is_project and tile_index == 0
        ray_owner, ray_index = buffers, index
        if read_rays:
            if device == active_rays.device and buffers["rays"].untyped_storage()._cdata == active_rays.untyped_storage()._cdata:
                ray_index = 1 - index
                ray_owner = self._ray_buffers(groups[device], ray_index, pipe, shape,
                                               sizes)
            targets.append(ray_owner["rays"][:math.prod(shape)].view(shape))
        total = sum(sizes) + (math.prod(shape) if read_rays else 0)
        itemsize = torch.empty((), dtype=source.dtype, device="cpu").element_size()
        packed = not surface and total <= pipe.capacity and (not read_rays or math.prod(shape) * itemsize <= _pipeline._HOST_SCRATCH_BYTES)
        if packed and read_rays:
            inputs.append(source.read((local, *pixels)).detach())
        packed = packed and all(not value.is_cuda for value in inputs)
        slot, copies = None, []
        if packed:
            slot = pipe.slot()
            offset = 0
            for value, target in zip(inputs, targets):
                pinned = slot.tensor[offset:offset + value.numel()].view(value.shape)
                pinned.copy_(value)
                copies.append((pinned, target))
                offset += value.numel()

        def upload():
            with torch.cuda.device(device), torch.cuda.stream(pipe.upload):
                if buffers["done"] is not None:
                    pipe.upload.wait_event(buffers["done"])
                if read_rays and ray_owner is not buffers and ray_owner["done"] is not None:
                    pipe.upload.wait_event(ray_owner["done"])
                if surface:
                    ready = self._surface_geometry_into(geometry, spec, global_views, pixels, centre,
                                                        targets[:2], pipe, groups[device])
                    if read_rays:
                        ready = pipe.upload_store(source, (local, *pixels), targets[-1])
                elif packed:
                    try:
                        for pinned, target in copies:
                            _pipeline._copy(target, pinned, pipe.stats)
                    finally:
                        ready = pipe.event(pipe.upload)
                        slot.mark_upload(ready)
                else:
                    for value, target in zip(cpu_geometry, targets):
                        ready = pipe.upload_tensor(value, target)
                    if read_rays:
                        ready = pipe.upload_store(source, (local, *pixels), targets[-1])
                buffers["prefetch"] = dict(geometry=cpu_geometry, ready=ready, rays=read_rays, ray_index=ray_index)
            if is_project and device not in native[tile_index] and not reduced:
                if next_epoch:
                    # Current and upcoming native windows already use both
                    # producer epochs; retire any older output epoch first.
                    pipe.reclaim_output(keep=0)
                native[tile_index][device] = self._native_tile(source, spatial, tile_shape, pipe, True)
        return upload

    def _execute_schedule(self, source, sink, is_project, geometry, plan, spec, stats, numeric):
        elements = self._pool_elements(plan, spec)
        with _pipeline._TransferPipeline(plan.devices, elements, stats, slots=plan.slots) as transfer:
            groups = {device: self._groups_for(plan, spec)
                      for device in plan.devices}
            sequences = {device: 0 for device in plan.devices}
            tiles = self._volume_tiles(plan.chunk_shape)
            if plan.schedule == "views" and is_project:
                self._project_views(source, sink, geometry, plan, spec, stats, transfer, groups, numeric)
                return
            window = plan.window_size
            iterator = iter(tiles)
            first_window = True
            def take_window():
                result = []
                for _ in range(window):
                    tile = next(iterator, None)
                    if tile is None:
                        break
                    result.append(tile)
                return result
            current = take_window()
            native = [{} for _ in current]
            while current:
                upcoming = take_window()
                upcoming_native = [{} for _ in upcoming]
                if getattr(source, "reduced", False):
                    for values, (spatial, shape, _) in zip(native, current):
                        primary = plan.devices[0]
                        pipe = transfer.for_device(primary)
                        values[primary] = self._native_operand(numeric, source, spatial, shape, pipe, True)
                        self._reduce_native(values[primary], pipe)
                    del values
                pending = {}
                def jobs():
                    for batches in self._view_rounds(plan):
                        for pixels, _ in _pixel_tiles(self.detector_shape, plan.detector_chunk_shape or self.detector_shape):
                            for device, local, global_views in batches:
                                for tile_index, (spatial, shape, centre) in enumerate(current):
                                    yield device, local, global_views, pixels, tile_index, spatial, shape, centre
                iterator_jobs = iter(jobs())
                job = next(iterator_jobs, None)
                next_window_job = None
                if upcoming and plan.slots > 1:
                    first_batches = next(self._view_rounds(plan), ())
                    if first_batches:
                        next_device, next_local, next_global = first_batches[0]
                        next_pixels, _ = next(_pixel_tiles(self.detector_shape, plan.detector_chunk_shape or self.detector_shape))
                        next_spatial, next_shape, next_centre = upcoming[0]
                        next_window_job = (next_device, next_local, next_global, next_pixels,
                                           0, next_spatial, next_shape, next_centre)
                ray_cache, partial_rays = {}, {}
                while job is not None:
                    following = next(iterator_jobs, None)
                    device, local, global_views, pixels, tile_index, spatial, shape, centre = job
                    job = following
                    pipe = transfer.for_device(device)
                    if device not in native[tile_index]:
                        if getattr(source, "reduced", False):
                            tile = numeric.attempt(self._replicate_native, native[tile_index][plan.devices[0]],
                                                   transfer.for_device(plan.devices[0]), pipe)
                        else:
                            tile = numeric.attempt(self._native_tile, source, spatial, shape, pipe, is_project)
                        if tile is None:
                            # After a local error the rank skips its jobs; its collectives still run.
                            continue
                        native[tile_index][device] = tile
                    index = tile_index if is_project and len(current) > 1 else sequences[device] % plan.slots
                    sequences[device] += 1
                    def before_launch(active_rays):
                        if is_project and tile_index == 0 and device in pending:
                            selected, previous, event, previous_buffers = pending.pop(device)
                            previous_buffers["done"] = pipe.drain_tensor(
                                previous, event, sink, selected, accumulate=not first_window,
                            )
                        next_job = following if following is not None else next_window_job
                        if next_job is not None and plan.slots > 1:
                            next_device, _, _, _, next_tile, _, _, _ = next_job
                            next_tiles = current if following is not None else upcoming
                            next_index = (next_tile if is_project and len(next_tiles) > 1
                                          else sequences[next_device] % plan.slots)
                            if next_device != device or next_index != index:
                                return self._prefetch_job(next_job, source, geometry, spec, transfer, groups,
                                                          next_index, is_project, native if following is not None else upcoming_native,
                                                          getattr(source, "reduced", False), active_rays,
                                                          next_epoch=following is None)
                        return None
                    launched = numeric.attempt(
                        self._ray_job, source, native[tile_index][device], geometry, centre, local, global_views,
                        pixels, spec, pipe, groups[device], index, is_project, before_launch,
                        cached_rays=ray_cache[device][0] if not is_project and tile_index > 0 else None,
                        numeric=numeric,
                    )
                    if launched is None:
                        continue
                    rays, done, buffers, ray_owner = launched
                    if not is_project:
                        if tile_index == 0:
                            ray_cache[device] = rays, ray_owner
                        ray_cache[device][1]["done"] = done
                    elif len(current) > 1:
                        if tile_index == 0:
                            partial_rays[device] = rays, buffers
                        else:
                            with torch.cuda.stream(pipe.compute):
                                partial_rays[device][0].add_(rays)
                                done = pipe.event(pipe.compute)
                            rays, buffers = partial_rays[device]
                    if is_project and tile_index == len(current) - 1:
                        buffers["done"] = done
                        pending[device] = ((local, *pixels), rays, done, buffers)
                for device, (selected, rays, done, buffers) in pending.items():
                    pipe = transfer.for_device(device)
                    buffers["done"] = pipe.drain_tensor(rays, done, sink, selected, accumulate=not first_window)
                if not is_project:
                    for values, (spatial, shape, _) in zip(native, current):
                        self._finish_native(values, spatial, shape, sink, plan, stats, transfer, numeric)
                    del values
                del native, pending
                current, native = upcoming, upcoming_native
                first_window = False

    def _project_views(self, source, sink, geometry, plan, spec, stats, transfer, groups, numeric):
        if getattr(source, "reduced", False):
            # A canonical spatial pass issues every SUM, including empty ranks.
            spatial_plan = replace(plan, schedule="spatial", window_size=1)
            self._execute_schedule(source, sink, True, geometry, spatial_plan, spec, stats, numeric)
            stats["schedule"], stats["window_size"] = "spatial", 1
            stats["fallback_reason"] = "reduced volume cotangents use canonical spatial tile collectives"
            return
        for batches in self._view_rounds(plan):
            for pixels, _ in _pixel_tiles(self.detector_shape, plan.detector_chunk_shape or self.detector_shape):
                for device, local, global_views in batches:
                    pipe = transfer.for_device(device)
                    accumulator = None
                    count = math.prod(math.ceil(size / part) for size, part in zip(self.volume_shape, plan.chunk_shape))
                    for spatial, shape, centre in self._volume_tiles(plan.chunk_shape):
                        native = numeric.attempt(self._native_tile, source, spatial, shape, pipe, True)
                        launched = None if native is None else numeric.attempt(
                            self._ray_job, source, native, geometry, centre, local, global_views,
                            pixels, spec, pipe, groups[device], 0, True, numeric=numeric)
                        if launched is None:
                            break
                        rays, done, buffers, _ = launched
                        with torch.cuda.stream(pipe.compute):
                            if accumulator is None:
                                accumulator = rays.clone() if count > 1 else rays
                            else:
                                accumulator.add_(rays)
                            done = pipe.event(pipe.compute)
                            buffers["done"] = done
                        del native
                    if numeric.error is None:
                        buffers["done"] = pipe.drain_tensor(accumulator, done, sink, (local, *pixels))
                    del accumulator

    def _global_ray_batches(self, plan):
        """Canonical collectives, independent of local device/tile counts."""
        for start in range(0, self._n_views, plan.view_chunk_size):
            views = slice(start, min(start + plan.view_chunk_size, self._n_views))
            for pixels, _ in _pixel_tiles(self.detector_shape, plan.detector_chunk_shape or self.detector_shape):
                yield views, pixels

    def _ray_devices(self, views, plan):
        count = views.stop - views.start
        for index, device in enumerate(plan.devices):
            part = _balanced_slice(count, index, len(plan.devices))
            if part.start < part.stop:
                yield device, part, slice(views.start + part.start, views.start + part.stop)

    def _drain_shared_rays(self, tensor, ready, sink, selected, pipe):
        if not (self._distributed and self.world_size > 1):
            return pipe.drain_tensor(tensor, ready, sink, selected)
        if torch.distributed.get_backend(self._process_group) == "nccl":
            with torch.cuda.device(pipe.device), torch.cuda.stream(pipe.compute):
                torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=self._process_group)
                pipe.stats["collective_calls"] += 1
                pipe.stats["collective_bytes"] += tensor.numel() * tensor.element_size()
                ready = pipe.event(pipe.compute)
            return pipe.drain_tensor(tensor, ready, sink, selected)
        owner = self
        class GlooRays:
            device = torch.device("cpu")
            synchronous = True
            def write(self, selected, value, *, accumulate=False):
                torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM, group=owner._process_group)
                pipe.stats["collective_calls"] += 1
                pipe.stats["collective_bytes"] += value.numel() * value.element_size()
                sink.write(selected, value, accumulate=accumulate)
                if torch.device(getattr(sink, "device", "cpu")).type == "cuda":
                    pipe.stats["h2d_bytes"] += value.numel() * value.element_size()
        return pipe.drain_tensor(tensor, ready, GlooRays(), selected)

    def _space_project(self, source, sink, geometry, plan, spec, stats, numeric):
        with _pipeline._TransferPipeline(plan.devices, self._pool_elements(plan, spec), stats,
                                        slots=plan.slots) as transfer:
            primary = transfer.for_device(plan.devices[0])
            groups = {device: self._groups_for(plan, spec) for device in plan.devices}
            for views, pixels in self._global_ray_batches(plan):
                shape = (views.stop - views.start, *(item.stop - item.start for item in pixels))
                primary.reclaim_output()
                with torch.cuda.device(primary.device), torch.cuda.stream(primary.compute):
                    total = torch.zeros(shape, dtype=torch.float32, device=primary.device)
                for device, part, global_views in self._ray_devices(views, plan):
                    pipe = transfer.for_device(device)
                    for spatial, tile_shape, centre in self._volume_tiles(plan.chunk_shape):
                        native = numeric.attempt(self._native_tile, source, spatial, tile_shape, pipe, True)
                        launched = None if native is None else numeric.attempt(
                            self._ray_job, source, native, geometry, centre, global_views,
                            global_views, pixels, spec, pipe, groups[device], 0, True, numeric=numeric)
                        if launched is None:
                            # After a local error the rank still joins the SUM of total below.
                            break
                        rays, ready, buffers, _ = launched
                        with torch.cuda.device(primary.device), torch.cuda.stream(primary.compute):
                            primary.compute.wait_event(ready)
                            value = rays.to(device=primary.device, non_blocking=True)
                            if device != primary.device:
                                stats["p2p_bytes"] += value.numel() * value.element_size()
                            total[part].add_(value)
                            value.record_stream(primary.compute)
                            ready = primary.event(primary.compute)
                            if device != primary.device:
                                primary.retain(ready, rays, None)
                            buffers["done"] = ready
                        del native, value, rays
                ready = primary.event(primary.compute)
                self._drain_shared_rays(total, ready, sink, (views, *pixels), primary)
                del total

    def _reduced_ray_batch(self, source, views, pixels, pipe, groups, numeric):
        shape = (views.stop - views.start, *(item.stop - item.start for item in pixels))
        buffers = numeric.attempt(self._ray_buffers, groups, 0, pipe, shape, ())
        if buffers is None:
            rays = self._stand_in(pipe, shape)
            self._reduce_native(rays, pipe)
            return rays, pipe.event(pipe.compute)
        if buffers["done"] is not None:
            pipe.upload.wait_event(buffers["done"])
        rays = buffers["rays"][:math.prod(shape)].view(shape)
        ready = pipe.upload_store(source, (views, *pixels), rays)
        with torch.cuda.stream(pipe.compute):
            pipe.compute.wait_event(ready)
            rays.record_stream(pipe.compute)
        self._reduce_native(rays, pipe)
        buffers["done"] = pipe.event(pipe.compute)
        return rays, buffers["done"]

    def _space_back_reduced(self, source, sink, geometry, plan, spec, stats, *, volume_source=None, consume=None,
                            numeric=None):
        """Idle ranks repeat every ray SUM for each agreed local tile window."""
        if numeric is None:
            # Without a call-level tracker a local error raises at once.
            numeric = _NumericalFailure(False)
        count = math.prod(math.ceil(size / part) for size, part in zip(self._planning_volume_shape, plan.chunk_shape))
        iterator = iter(self._volume_tiles(plan.chunk_shape))
        with _pipeline._TransferPipeline(plan.devices, self._pool_elements(plan, spec), stats,
                                        slots=plan.slots) as transfer:
            primary = transfer.for_device(plan.devices[0])
            # Reduction rays and native job rays need distinct producer epochs.
            reduction = {"_max_rays": plan.view_chunk_size * math.prod(plan.detector_chunk_shape or self.detector_shape),
                         "_max_geometry": ()}
            groups = {device: self._groups_for(plan, spec) for device in plan.devices}
            for _ in range(math.ceil(count / plan.window_size)):
                current = [tile for _ in range(plan.window_size) if (tile := next(iterator, None)) is not None]
                native = [{} for _ in current]
                for views, pixels in self._global_ray_batches(plan):
                    # After a local error the rank skips its local work but joins every ray SUM.
                    reduced, ready = self._reduced_ray_batch(source, views, pixels, primary, reduction, numeric)
                    if not current:
                        continue
                    for device, part, global_views in self._ray_devices(views, plan):
                        pipe = transfer.for_device(device)
                        shape = (part.stop - part.start, *(item.stop - item.start for item in pixels))
                        buffers = numeric.attempt(self._ray_buffers, groups[device], 0, pipe, shape, ())
                        if buffers is None:
                            break
                        if buffers["done"] is not None:
                            pipe.upload.wait_event(buffers["done"])
                        ray_input = buffers["rays"][:math.prod(shape)].view(shape)
                        pipe.upload.wait_event(ready)
                        copied = pipe.upload_tensor(reduced[part], ray_input)
                        primary.upload.wait_event(copied)
                        for values, (spatial, tile_shape, centre) in zip(native, current):
                            if device not in values:
                                tile = numeric.attempt(self._native_tile, volume_source, spatial, tile_shape, pipe,
                                                       volume_source is not None)
                                if tile is None:
                                    break
                                values[device] = tile
                            if consume is not None:
                                consume(pipe, groups[device], values[device], global_views, global_views, pixels,
                                        centre, ray_input)
                            elif numeric.attempt(self._ray_job, source, values[device], geometry, centre,
                                                 global_views, global_views, pixels, spec, pipe, groups[device], 0,
                                                 False, cached_rays=ray_input, numeric=numeric) is None:
                                break
                        primary.upload.wait_event(pipe.event(pipe.compute))
                if consume is None:
                    for values, (spatial, tile_shape, _) in zip(native, current):
                        # The space partition has no collective here: skip it after a local error.
                        numeric.attempt(self._finish_native, values, spatial, tile_shape, sink, plan, stats,
                                        transfer, numeric)
                if current:
                    del values
                del native

    def _replicate_native(self, native, origin, target):
        copied = target.empty(native.shape, dtype=native.dtype)
        with torch.cuda.device(target.device), torch.cuda.stream(target.upload):
            target.upload.wait_event(origin.event(origin.compute))
            _pipeline._copy(copied, native, target.stats)
            target.retain(target.event(target.upload), native, copied)
        target.compute.wait_event(target.event(target.upload))
        copied.record_stream(target.compute)
        return copied

    def _reduce_native(self, native, pipe):
        stats = pipe.stats
        if torch.distributed.get_backend(self._process_group) == "nccl":
            with torch.cuda.device(pipe.device), torch.cuda.stream(pipe.compute):
                torch.distributed.all_reduce(native, op=torch.distributed.ReduceOp.SUM, group=self._process_group)
                stats["collective_calls"] += 1
                stats["collective_bytes"] += native.numel() * native.element_size()
            return
        owner = self
        ready = pipe.event(pipe.compute)

        class GlooTile:
            device = torch.device("cpu")
            synchronous = True
            def write(self, selected, value, *, accumulate=False):
                torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM, group=owner._process_group)
                stats["collective_calls"] += 1
                stats["collective_bytes"] += value.numel() * value.element_size()
                with torch.cuda.device(pipe.device), torch.cuda.stream(pipe.upload):
                    pipe.upload.wait_event(ready)
                    try:
                        _pipeline._copy(native[selected], value, stats)
                    finally:
                        uploaded = pipe.event(pipe.upload)
                        pipe.retain(uploaded, None, native[selected])
                uploaded.synchronize()

        pipe.drain_tensor(native, ready, GlooTile(), tuple(slice(0, size) for size in native.shape))
        pipe.compute.wait_event(pipe.event(pipe.upload))

    def _finish_native(self, values, spatial, shape, sink, plan, stats, transfer, numeric):
        device = plan.devices[0]
        pipe = transfer.for_device(device)
        pipe.reclaim_output()
        if device not in values:
            values[device] = self._native_operand(numeric, None, spatial, shape, pipe, False)
        accumulator = values[device]
        with torch.cuda.device(device), torch.cuda.stream(pipe.compute):
            for peer, partial in values.items():
                if peer == device:
                    continue
                peer_pipe = transfer.for_device(peer)
                pipe.compute.wait_event(peer_pipe.event(peer_pipe.compute))
                copied = partial.to(device=device, non_blocking=True)
                stats["p2p_bytes"] += copied.numel() * copied.element_size()
                accumulator.add_(copied)
                copied.record_stream(pipe.compute)
                pipe.retain(pipe.event(pipe.compute), partial, None)
                del copied
            if self.partition == "views" and self._distributed and self.world_size > 1 and torch.distributed.get_backend(self._process_group) == "nccl":
                torch.distributed.all_reduce(accumulator, op=torch.distributed.ReduceOp.SUM, group=self._process_group)
                stats["collective_calls"] += 1
                stats["collective_bytes"] += accumulator.numel() * accumulator.element_size()
            output = accumulator.permute(2, 1, 0).contiguous() if self.beam in _BEAMS_3D else accumulator
            ready = pipe.event(pipe.compute)
        if self.partition == "views" and self._distributed and self.world_size > 1 and torch.distributed.get_backend(self._process_group) != "nccl":
            owner = self

            class GlooOutput:
                device = torch.device("cpu")
                synchronous = True
                def write(self, selected, value, *, accumulate=False):
                    torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM, group=owner._process_group)
                    stats["collective_calls"] += 1
                    stats["collective_bytes"] += value.numel() * value.element_size()
                    sink.write(selected, value, accumulate=accumulate)

            pipe.drain_tensor(output, ready, GlooOutput(), spatial)
            for slot in pipe.ordered_host_slots():
                slot.finish()
        else:
            pipe.drain_tensor(output, ready, sink, spatial)

    def _pilot_candidate(self, source, sink, is_project, geometry, plan, spec):
        shape = list(plan.chunk_shape)
        while math.prod(shape) > 4096:
            axis = max(range(len(shape)), key=shape.__getitem__)
            shape[axis] = max(1, shape[axis] // 2)
        if plan.schedule != "spatial" and tuple(shape) == self.volume_shape and max(shape) > 1:
            axis = max(range(len(shape)), key=shape.__getitem__)
            shape[axis] = max(1, shape[axis] // 2)
        pixels = list(plan.detector_chunk_shape or self.detector_shape)
        owned = _balanced_slice(self.projection_shape[0], 0, len(plan.devices))
        views = min(4, plan.view_chunk_size, owned.stop - owned.start)
        while views * math.prod(pixels) > 4096:
            axis = max(range(len(pixels)), key=pixels.__getitem__)
            pixels[axis] = max(1, pixels[axis] // 2)
        trial = replace(plan, chunk_shape=tuple(shape), detector_chunk_shape=tuple(pixels), view_chunk_size=views)
        stats = self._execution_stats(trial, is_project)
        tile_iterator = iter(self._volume_tiles(trial.chunk_shape))
        first_tile = next(tile_iterator)
        tiles = [first_tile, next(tile_iterator, first_tile)]
        first_view = slice(owned.start, owned.start + views)
        second_view = (slice(first_view.stop, min(first_view.stop + views, owned.stop))
                       if first_view.stop < owned.stop else first_view)
        pixel_slices = tuple(slice(0, size) for size in pixels)
        elapsed = 0
        measured = ([(0, first_view), (0, second_view)] if plan.schedule == "spatial" else
                    [(0, first_view), (1, first_view)] if plan.schedule == "views" else
                    [(0, first_view), (1, first_view), (0, second_view)])
        for sequence in ([(0, first_view)], measured):
            start = time.perf_counter()
            with _pipeline._TransferPipeline((plan.devices[0],), self._pool_elements(trial, spec), stats,
                                            slots=plan.slots) as transfer:
                pipe = transfer.for_device(plan.devices[0])
                native_cache, ray_cache = {}, {}
                native = None
                groups = self._groups_for(trial, spec)
                for index, (tile_index, local) in enumerate(sequence):
                    spatial, tile_shape, centre = tiles[tile_index]
                    if plan.schedule == "views" and is_project and index:
                        native_cache.clear()
                        native = None
                    if tile_index not in native_cache or (plan.schedule == "views" and is_project):
                        native_cache[tile_index] = self._native_tile(source, spatial, tile_shape, pipe, is_project)
                    native = native_cache[tile_index]
                    global_views = slice(self.view_slice.start + local.start, self.view_slice.start + local.stop)
                    cached = ray_cache.get(local.start) if not is_project and plan.schedule != "spatial" else None
                    rays, ready, buffers, ray_owner = self._ray_job(source, native, geometry, centre, local, global_views,
                                                       pixel_slices, spec, pipe, groups, index % plan.slots,
                                                       is_project, cached_rays=cached[0] if cached else None)
                    if not is_project:
                        if cached is None:
                            ray_cache[local.start] = rays, ray_owner
                        ray_cache[local.start][1]["done"] = ready
                    with torch.cuda.stream(pipe.compute):
                        output = rays if is_project else native.permute(2, 1, 0).contiguous() if self.beam in _BEAMS_3D else native
                        ready = pipe.event(pipe.compute)
                    result = torch.empty(output.shape, dtype=torch.float32)
                    selected = tuple(slice(0, size) for size in output.shape)
                    buffers["done"] = pipe.drain_tensor(output, ready, TensorStore(result), selected)
            elapsed = (time.perf_counter() - start) * 1000
            del native, rays, output, result, native_cache, ray_cache, groups, buffers, ray_owner, cached, pipe, transfer
        tiles = math.prod(math.ceil(size / part) for size, part in zip(self.volume_shape, plan.chunk_shape))
        batches = sum(math.ceil((_balanced_slice(self.projection_shape[0], index, len(plan.devices)).stop
                                - _balanced_slice(self.projection_shape[0], index, len(plan.devices)).start) / plan.view_chunk_size)
                      for index in range(len(plan.devices)))
        rectangles = math.prod(math.ceil(size / part) for size, part in zip(self.detector_shape, plan.detector_chunk_shape))
        volume_bytes, ray_bytes = 4 * math.prod(self.volume_shape), 4 * math.prod(self.projection_shape)
        rank = len(self.volume_shape)
        points = spec is not None or self.detector_chunk_shape is not None or plan.detector_chunk_shape != self.detector_shape
        geometry_bytes = 4 * rank * self.projection_shape[0] * (
            1 + math.prod(self.detector_shape) if points else (4 if self.beam in _BEAMS_3D else 3) * rectangles)
        uploads = (volume_bytes * (batches * rectangles if plan.schedule == "views" else min(len(plan.devices), self.projection_shape[0]))
                   if is_project else ray_bytes * math.ceil(tiles / plan.window_size))
        if torch.device(getattr(source, "device", "cpu")).type == "cuda":
            uploads = 0
        stats.update(schedule=plan.schedule, chunk_shape=plan.chunk_shape, view_chunk_size=plan.view_chunk_size,
                     detector_chunk_shape=plan.detector_chunk_shape, window_size=plan.window_size, elapsed_ms=elapsed,
                     measured_kernel_launches=len(measured), representative_device=plan.devices[0].index,
                     timing_scope="one local representative device; residency/order prefix after one warmup launch",
                      selection_policy="measured prefix time scaled by full native launch count, then estimated copy bytes",
                     estimated_kernel_launches=tiles * batches * rectangles,
                     estimated_elapsed_ms=elapsed / len(measured) * tiles * batches * rectangles,
                     estimated_h2d_bytes=uploads + tiles * geometry_bytes,
                     estimated_d2h_bytes=(ray_bytes * (1 if plan.schedule == "views" else math.ceil(tiles / plan.window_size))
                        if is_project else volume_bytes) if torch.device(getattr(sink, "device", "cpu")).type == "cpu" else 0)
        return stats

    def _reduce_streamed_(self, tensor, plan, stats, spec):
        """SUM gradient fragments without cloning a complete host gradient."""
        block = max(1, min(tensor.numel(), _pipeline._HOST_SCRATCH_BYTES // tensor.element_size(),
                           max(self._groups_for(plan, spec)["_max_geometry"])))
        slices = _pipeline._fragments(tuple(tensor.shape), block)
        if torch.distributed.get_backend(self._process_group) != "nccl":
            staged = torch.empty(block, dtype=tensor.dtype)
            for selected in slices:
                value = tensor[selected]
                fragment = staged[:value.numel()].view(value.shape)
                fragment.copy_(value)
                torch.distributed.all_reduce(fragment, op=torch.distributed.ReduceOp.SUM, group=self._process_group)
                stats["collective_calls"] += 1
                stats["collective_bytes"] += fragment.numel() * fragment.element_size()
                value.copy_(fragment)
            return
        store = TensorStore(tensor)
        with _pipeline._TransferPipeline((plan.devices[0],), block, stats, slots=1) as transfer:
            pipe = transfer.for_device(plan.devices[0])
            staged = pipe.empty(block)
            for selected in slices:
                shape = tuple(item.stop - item.start for item in selected)
                fragment = staged[:math.prod(shape)].view(shape)
                ready = pipe.upload_store(store, selected, fragment)
                with torch.cuda.stream(pipe.compute):
                    pipe.compute.wait_event(ready)
                    fragment.record_stream(pipe.compute)
                    torch.distributed.all_reduce(fragment, op=torch.distributed.ReduceOp.SUM, group=self._process_group)
                    stats["collective_calls"] += 1
                    stats["collective_bytes"] += fragment.numel() * fragment.element_size()
                    ready = pipe.event(pipe.compute)
                consumed = pipe.drain_tensor(fragment, ready, store, selected)
                pipe.upload.wait_event(consumed)

    def _surface_batch_inputs(self, geometry, spec, views, pixels):
        """Create local differentiation leaves before expanding sampled geometry."""
        frame_count = 4 if self.beam in _BEAMS_3D else 3
        selections = [(views,)] * frame_count
        if spec.kind == "offsets":
            offsets = geometry[frame_count]
            selections.append((views, *pixels) if offsets.ndim == len(self.detector_shape) + 2 else pixels)
        else:
            selections.extend([(Ellipsis,)] * (len(geometry) - frame_count))
        inputs = tuple(component[selected].detach().requires_grad_()
                       for component, selected in zip(geometry, selections))
        return inputs, selections

    def _geometry_grad(self, volume, cotangent, geometry, plan=None, geometry_spec=None):
        """Return d<cotangent, A(geometry) volume>/d(geometry) over this rank's views.

        ``cotangent`` holds the rank's view shard. The result covers the full
        trajectory; distributed mode sums it over ranks.
        """
        if plan is not None:
            return self._geometry_grad_streamed(volume, cotangent, geometry, plan, geometry_spec)
        from numba import cuda

        device = volume.device if volume.is_cuda else cotangent.device
        devices = self._devices or (device,)
        local_views = self.projection_shape[0]
        spacing = self.detector_spacing if self.beam in _BEAMS_3D else self.detector_spacing[0]
        sampled = geometry_spec is not None and geometry_spec.kind in ("sampled", "offsets")
        grads = [torch.zeros(component.shape, dtype=torch.float32,
                             device=component.device if sampled else volume.device) for component in geometry]
        for device_rank, device in enumerate(devices):
            local_slice = _balanced_slice(local_views, device_rank, len(devices))
            if local_slice.start == local_slice.stop:
                continue
            global_slice = slice(
                self.view_slice.start + local_slice.start,
                self.view_slice.start + local_slice.stop,
            )
            with torch.cuda.device(device):
                if sampled:
                    # The full plan budgets the complete composition on this
                    # device. Keep its graph here instead of replaying pixels.
                    with torch.enable_grad():
                        pixels = tuple(slice(0, size) for size in self.detector_shape)
                        inputs, selections = self._surface_batch_inputs(geometry, geometry_spec, global_slice, pixels)
                        offsets = _sample_offsets(
                            self.beam, self.detector_shape, self.detector_spacing, inputs, geometry_spec,
                            global_slice, pixels, local_geometry=True,
                        )
                        local_geometry = _sample_geometry(
                            self.beam, self.detector_shape, self.detector_spacing, (*inputs[:len(self._trajectory)], offsets),
                            _GeometrySpec("offsets"),
                            global_slice, pixels, self.voxel_spacing, device=device, local_geometry=True,
                            native_legacy=geometry_spec.kind == "offsets",
                        )
                else:
                    local_geometry = tuple(
                        component.detach()[global_slice].to(device=device, dtype=torch.float32)
                        for component in geometry
                    )
                with cuda.gpus[device.index]:
                    parts = _geometry_vjp(
                        self.beam,
                        volume.detach().to(device=device),
                        cotangent.detach()[local_slice].to(device=device),
                        local_geometry,
                        spacing,
                        self.voxel_spacing,
                    )
                if sampled:
                    parts = torch.autograd.grad(
                        local_geometry, inputs,
                        tuple(weight.to(device=value.device, dtype=value.dtype)
                              for value, weight in zip(local_geometry, parts)),
                        allow_unused=True,
                    )
                    del local_geometry
            for index, (grad, part) in enumerate(zip(grads, parts)):
                if part is not None:
                    if sampled:
                        grad[selections[index]].add_(part.to(device=grad.device, dtype=grad.dtype))
                    else:
                        grad[global_slice] += part.to(device=volume.device)
        if self._distributed and self.world_size > 1:
            if sampled:
                reduction = _ChunkPlan(self.volume_shape, 1, (volume.device,),
                                       tuple(min(size, 64) for size in self.detector_shape))
                stats = dict(collective_calls=0, collective_bytes=0,
                             pinned_bytes_peak=0, h2d_bytes=0, d2h_bytes=0, p2p_bytes=0)
                for grad in grads:
                    self._reduce_streamed_(grad, reduction, stats, geometry_spec)
            else:
                flat = torch.cat([grad.flatten() for grad in grads])
                with torch.cuda.device(volume.device):
                    torch.distributed.all_reduce(
                        flat, op=torch.distributed.ReduceOp.SUM, group=self._process_group
                    )
                grads = list(flat.split([grad.numel() for grad in grads]))
                grads = [part.view(component.shape) for part, component in zip(grads, geometry)]
        return tuple(
            grad.to(dtype=component.dtype, device=component.device)
            for grad, component in zip(grads, geometry)
        )

    def _geometry_grad_streamed(self, volume, cotangent, geometry, plan, geometry_spec=None):
        self.last_execution_stats = None
        grads = [torch.zeros(component.shape, dtype=torch.float32, device="cpu")
                 for component in geometry]
        detector_chunk = plan.detector_chunk_shape or self.detector_shape
        surface = geometry_spec is not None and geometry_spec.kind in ("sampled", "offsets")
        sampled = surface or (
            (geometry_spec is None or geometry_spec.kind != "points")
            and (self.detector_chunk_shape is not None or detector_chunk != self.detector_shape)
        )
        source = volume if isinstance(volume, _ReducedInput) else TensorStore(volume)
        cot_store = cotangent if isinstance(cotangent, _ReducedInput) else TensorStore(cotangent)
        stats = self._execution_stats(plan, True)
        stats["operation"] = "geometry_vjp"
        def consume(pipe, local_groups, native, local_slice, global_slice, pixels, centre, cached_rays=None):
            if surface:
                with torch.autograd.graph.save_on_cpu(), torch.enable_grad():
                    inputs, selections = self._surface_batch_inputs(geometry, geometry_spec, global_slice, pixels)
                    offsets = _sample_offsets(self.beam, self.detector_shape, self.detector_spacing,
                                              inputs, geometry_spec, global_slice, pixels, local_geometry=True)
                parts, ready, _, _ = self._ray_job(
                    cot_store, native, geometry, centre, local_slice, global_slice, pixels,
                    geometry_spec, pipe, local_groups, 0, False, geometry_vjp=True,
                    cached_rays=cached_rays, sampled_offsets=offsets.detach(),
                )
                ready.synchronize()
                for slot in pipe.ordered_host_slots():
                    slot.finish()
                pipe.reclaim_output()
                del local_groups["_surface_workspace"]
                local_groups.pop("_surface_shared_staged", None)
                reduced = surface_batch_vjp(
                    self.beam, self.detector_shape, self.detector_spacing, inputs, offsets,
                    global_slice, pixels, self.voxel_spacing, pipe.device, parts,
                    self._surface_capacity(global_slice.stop - global_slice.start,
                                           tuple(value.stop - value.start for value in pixels)),
                    native_legacy=geometry_spec.kind == "offsets",
                )
                for grad, part, selected in zip(grads, reduced, selections):
                    if part is not None:
                        grad[selected].add_(part.to(device=grad.device, dtype=grad.dtype))
                return
            if sampled:
                with torch.autograd.graph.save_on_cpu(), torch.enable_grad():
                    inputs = tuple(component.detach().requires_grad_() for component in geometry)
                    local_geometry = _sample_geometry(self.beam, self.detector_shape, self.detector_spacing,
                                                      inputs, geometry_spec, global_slice, pixels, self.voxel_spacing,
                                                      device=None)
                cpu_geometry = tuple(value.detach() - value.new_tensor(centre)
                                     if index == 1 or self.beam not in _PARALLEL_BEAMS else value.detach()
                                     for index, value in enumerate(local_geometry))
            else:
                cpu_geometry = self._tile_geometry(geometry, global_slice, centre, pipe.device, pixels, geometry_spec)
            parts, ready, _, _ = self._ray_job(cot_store, native, geometry, centre, local_slice, global_slice,
                                               pixels, geometry_spec, pipe, local_groups, 0, False,
                                               geometry_vjp=True, cpu_geometry=cpu_geometry, cached_rays=cached_rays)
            weights = []
            for part in parts:
                weight = torch.empty(part.shape, dtype=torch.float32)
                pipe.drain_tensor(part, ready, TensorStore(weight),
                                  tuple(slice(0, size) for size in weight.shape))
                weights.append(weight)
            for slot in pipe.ordered_host_slots():
                slot.finish()
            pipe.reclaim_output()
            if sampled:
                with torch.enable_grad():
                    reduced = torch.autograd.grad(local_geometry, inputs, weights, allow_unused=True)
                for index, (grad, part) in enumerate(zip(grads, reduced)):
                    if part is not None:
                        grad.add_(part.to(device=grad.device, dtype=grad.dtype))
            else:
                for index, (grad, weight) in enumerate(zip(grads, weights)):
                    selected = ((global_slice, *pixels) if geometry_spec is not None
                                and geometry_spec.kind == "points" and index == 1 else global_slice)
                    grad[selected].add_(weight)
        if self.partition == "space" and getattr(cot_store, "reduced", False):
            self._space_back_reduced(cot_store, None, geometry, plan, geometry_spec, stats,
                                     volume_source=source, consume=consume)
            if self._distributed and self.world_size > 1:
                for grad in grads:
                    self._reduce_streamed_(grad, plan, stats, geometry_spec)
            self.last_execution_stats = stats
            return tuple(grad.to(device=component.device, dtype=component.dtype)
                         for grad, component in zip(grads, geometry))
        # Replay composition follows the admitted batched/fallback workspace.
        groups = {device: {"_surface_batch": plan.surface_batch} for device in plan.devices}
        with _pipeline._TransferPipeline(plan.devices, self._pool_elements(plan, geometry_spec), stats,
                                        slots=plan.slots) as transfer:
            for spatial_slice, shape, centre in self._volume_tiles(plan.chunk_shape):
                volume_tiles = {}
                if getattr(source, "reduced", False):
                    primary = plan.devices[0]
                    pipe = transfer.for_device(primary)
                    volume_tiles[primary] = self._native_tile(source, spatial_slice, shape, pipe, True)
                    self._reduce_native(volume_tiles[primary], pipe)
                for batches in self._view_rounds(plan):
                    for pixels, _ in _pixel_tiles(self.detector_shape, detector_chunk):
                        for device, local_slice, global_slice in batches:
                            pipe = transfer.for_device(device)
                            if device not in volume_tiles:
                                volume_tiles[device] = (self._replicate_native(
                                    volume_tiles[plan.devices[0]], transfer.for_device(plan.devices[0]), pipe,
                                ) if getattr(source, "reduced", False) else
                                    self._native_tile(source, spatial_slice, shape, pipe, True))
                            consume(pipe, groups[device], volume_tiles[device], local_slice, global_slice, pixels, centre)
                del volume_tiles
        del groups
        if self._distributed and self.world_size > 1:
            for grad in grads:
                self._reduce_streamed_(grad, plan, stats, geometry_spec)
        self.last_execution_stats = stats
        return tuple(grad.to(device=component.device, dtype=component.dtype)
                     for grad, component in zip(grads, geometry))

    def _project_raw(self, volume, geometry):
        if len(geometry) == 2:
            return _surface_project(
                self.beam, volume, geometry, self.detector_shape,
                self.detector_spacing, self.voxel_spacing,
            )
        if self.beam == "parallel":
            return ParallelProjectorFunction.apply(
                volume, *geometry, self.detector_shape[0],
                self.detector_spacing[0], self.voxel_spacing,
            )
        if self.beam == "fan":
            return FanProjectorFunction.apply(
                volume, *geometry, self.detector_shape[0],
                self.detector_spacing[0], self.voxel_spacing,
            )
        if self.beam == "parallel3d":
            # _run executes inside _ProjectorAutograd, so no inner autograd Function is needed.
            return _surface_project(
                self.beam, volume, geometry, self.detector_shape,
                self.detector_spacing, self.voxel_spacing,
            )
        return ConeProjectorFunction.apply(
            volume, *geometry, *self.detector_shape,
            *self.detector_spacing, self.voxel_spacing,
        )

    def _backproject_raw(self, sinogram, geometry, volume_shape=None):
        volume_shape = self.volume_shape if volume_shape is None else volume_shape
        if len(geometry) == 2:
            return _surface_backproject(
                self.beam, sinogram, geometry, volume_shape,
                self.detector_spacing, self.voxel_spacing,
            )
        if self.beam == "parallel":
            return ParallelBackprojectorFunction.apply(
                sinogram, *geometry, self.detector_spacing[0],
                *volume_shape, self.voxel_spacing,
            )
        if self.beam == "fan":
            return FanBackprojectorFunction.apply(
                sinogram, *geometry, self.detector_spacing[0],
                *volume_shape, self.voxel_spacing,
            )
        if self.beam == "parallel3d":
            return _surface_backproject(
                self.beam, sinogram, geometry, volume_shape,
                self.detector_spacing, self.voxel_spacing, native_layout=self.native_volume_layout,
            )
        return ConeBackprojectorFunction.apply(
            sinogram, *geometry, *volume_shape,
            *self.detector_spacing, self.voxel_spacing, self.native_volume_layout,
        )

    @property
    def process_group(self):
        """Process group of a distributed operator, or None for the default group.

        Pass it as ``group=`` to collectives that combine per-rank results of this
        operator, so they use the same ranks as the operator.
        """
        return self._process_group

    def project(self, volume, *, trajectory=None):
        """Project a floating tensor ending in the owned ``volume_shape``.

        Leading batch/channel dimensions are preserved ahead of
        ``projection_shape``. The result has the selected precision and stays
        on ``volume.device``. View partitions own contiguous view slices;
        spatial ranks SUM their ray contributions and replicate the result.
        Portable execution supports CPU and PyTorch accelerator tensors;
        native execution uses NVIDIA CUDA and streams CPU data when needed.
        """
        return self._call_with_geometry(trajectory, "_project", volume)

    def _project(self, volume):
        if self._reference is not None:
            return self._reference.project(volume)
        if torch._C._are_functorch_transforms_active():
            return ReferenceProjector(self, validate=False).project(volume)
        if isinstance(volume, torch.Tensor) and volume.ndim > len(self.volume_shape):
            return self._native_batch(volume, True)
        self.last_execution_stats = None
        _reset_snapshot_d2h_bytes(self)
        plan, geometry_spec, geometry = self._prepare_execution(volume, True)
        return _ProjectorAutograd.apply(volume, self, "project", plan, geometry_spec, self._participation(), *geometry)

    def backproject(self, sinogram, *, trajectory=None):
        """Apply the matched adjoint to a tensor ending in ``projection_shape``.

        Cone sinograms use ``(views, U, V)`` order after any leading
        batch/channel dimensions. The result preserves those dimensions,
        uses selected precision and stays on ``sinogram.device``. View ranks
        SUM bounded volume contributions; spatial ranks return only the
        owned ``volume_slice``. Divide replicated losses by ``view_world_size``.
        """
        return self._call_with_geometry(trajectory, "_backproject", sinogram)

    def _backproject(self, sinogram):
        if self._reference is not None:
            return self._reference.backproject(sinogram)
        if torch._C._are_functorch_transforms_active():
            return ReferenceProjector(self, validate=False).backproject(sinogram)
        if isinstance(sinogram, torch.Tensor) and sinogram.ndim > len(self.projection_shape):
            return self._native_batch(sinogram, False)
        self.last_execution_stats = None
        _reset_snapshot_d2h_bytes(self)
        plan, geometry_spec, geometry = self._prepare_execution(sinogram, False)
        return _ProjectorAutograd.apply(sinogram, self, "backproject", plan, geometry_spec, self._participation(), *geometry)

    def _native_batch(self, tensor, is_project):
        shape = self.volume_shape if is_project else self.projection_shape
        if tuple(tensor.shape[-len(shape):]) != shape:
            raise ValueError(f"input trailing shape must be {shape}")
        leading = tuple(tensor.shape[:-len(shape)])
        output_shape = self.projection_shape if is_project else self.volume_shape
        if math.prod(leading) == 0:
            return tensor.to(dtype=self.dtype).reshape(*leading, *output_shape)
        function = self._project if is_project else self._backproject
        return torch.stack([function(value) for value in tensor.reshape(-1, *shape)]).reshape(
            *leading, *output_shape,
        )

    def project_into(self, volume, output, *, trajectory=None):
        """Numerically project into supplied output matching ``self.dtype``.

        Returns ``output``; no complete result is allocated. Direct tensors
        requiring autograd must be detached or used under ``torch.no_grad()``.
        Known overlapping/read-only outputs are rejected before execution.
        """
        return self._call_with_geometry(trajectory, "_execute_into", volume, output, True)

    def backproject_into(self, sinogram, output, *, trajectory=None):
        """Write the numerical adjoint into block output matching ``self.dtype``.

        Accepts tensors or stores with read/write/shape/dtype/flush metadata.
        Returns ``output`` after bounded view/pixel contributions complete.
        """
        return self._call_with_geometry(trajectory, "_execute_into", sinogram, output, False)

    def _clone_bound(self, owner_ref):
        cloned = copy(self)
        cloned._report_owner_ref = owner_ref
        return cloned

    def _call_with_geometry(self, trajectory, operation, *args):
        with _execution_forward(self) as record:
            return self._dispatch_with_geometry(record, trajectory, operation, *args)

    def _dispatch_with_geometry(self, record, trajectory, operation, *args):
        # A bound owner keeps outstanding autograd graphs independent while
        # sharing the immutable partition and runtime configuration.
        owner, error, surface_metadata = self, None, None
        override = trajectory is not None
        if trajectory is None and self._learnable:
            trajectory = self._learnable
        try:
            self._validate_precision(args)
            if trajectory is not None:
                self._validate_precision(trajectory)
                _reject_trajectory_tangents(trajectory)
                frames, views = _validate_trajectory(
                    trajectory, self.beam, detector_surface=self.detector_surface is not None,
                    clone=override,
                )
                if views != self._n_views:
                    raise ValueError("per-call trajectory must keep the constructor view count")
                owner = self._clone_bound(record._owner_ref)
                owner._trajectory = frames
                owner._learnable = (tuple(trajectory)
                                    if not override or any(value.requires_grad for value in trajectory) else ())
                owner._geometry_cache = {}
                if override:
                    owner._schedule_cache = {}
                surface = owner.detector_surface
                # Default spatial ranks retain the constructor's collectively
                # agreed backward participation, even with locally fixed frames.
                if override:
                    owner._geometry_trainable = bool(owner._learnable) or (
                        isinstance(surface, ParameterizedSurface)
                        and any(value.requires_grad for value in surface.parameters)
                    )
                owner._validate_geometry_range()
                if owner.backend == "torch":
                    if override:
                        owner._reference = ReferenceProjector(owner, synchronize=False)
                    else:
                        owner._reference = copy(self._reference)
                        owner._reference.owner = owner
                    if not override and surface is None:
                        owner._reference._validate_geometry(
                            frames, frames[0].device, admission=True, synchronize=False,
                        )
                else:
                    value = args[0]
                    input_device = torch.device(value.device) if hasattr(value, "device") else torch.device("cpu")
                    devices = owner._devices or (
                        input_device if input_device.type == "cuda"
                        else torch.device("cuda", torch.cuda.current_device()),
                    )
                    if surface is not None:
                        if override:
                            geometry, spec, trainable, surface_metadata = owner._surface_validation_inputs()
                            owner._geometry_trainable = owner._geometry_trainable or trainable
                            owner._validate_surface_geometry(geometry, spec, devices)
                            del geometry
                    else:
                        geometry = frames
                        pixels = owner.detector_chunk_shape or tuple(min(size, 64) for size in owner.detector_shape)
                        local_views = owner.view_slice.stop - owner.view_slice.start
                        for device_rank, device in enumerate(devices):
                            shard = _balanced_slice(local_views, device_rank, len(devices))
                            if shard.start == shard.stop:
                                continue
                            owned = slice(owner.view_slice.start + shard.start,
                                          owner.view_slice.start + shard.stop)
                            staged = tuple(value[owned].to(device=device, dtype=owner.dtype) for value in geometry)
                            admission_owner = copy(owner)
                            admission_owner.view_slice = slice(0, shard.stop - shard.start)
                            nonfinite = torch.zeros((), device=device, dtype=torch.bool)
                            coincident = torch.zeros_like(nonfinite)
                            for views, selected in _flat_admission_batches(
                                admission_owner, staged, pixels, batched_corners=True,
                            ):
                                source, points = _sample_geometry(
                                    owner.beam, owner.detector_shape, owner.detector_spacing, staged,
                                    None, views, selected, owner.voxel_spacing, device=device,
                                    dtype=owner.dtype, validate=False,
                                )
                                nonfinite = nonfinite | ~torch.isfinite(source).all() | ~torch.isfinite(points).all()
                                sources = source.reshape(source.shape[0], *([1] * len(selected)), -1)
                                if owner.beam not in _PARALLEL_BEAMS:
                                    coincident = coincident | torch.any(torch.all(points == sources, dim=-1))
                                directions = (source if owner.beam in _PARALLEL_BEAMS else
                                              points - sources)
                                nonfinite = nonfinite | ~torch.isfinite(directions).all()
                                del source, points, sources, directions
                            _raise_geometry_errors([
                                (nonfinite, "detector surface world coordinates must be finite"),
                                (coincident, "source and detector surface pixels must differ"),
                            ])
                            del staged
        except (TypeError, ValueError, RuntimeError) as failure:
            error = failure
        # None must participate too: mixed override/default calls or gradient
        # layouts cannot skip a collective on only one rank.
        # Metadata transport needs ordinary storage-backed tensors, even when
        # the numerical operation runs inside a data transform.
        with torch._C._DisableFuncTorch():
            self._partition.preflight(
                error, (override, owner._geometry_trainable, surface_metadata,
                        tuple(str(value.dtype) for value in owner._trajectory)),
                cache_key="operator request", revision=owner._agreement_revision(),
                mismatch="distributed ranks must agree on operator request metadata, including trajectory dtypes",
            )
        if isinstance(owner.detector_surface, ParameterizedSurface):
            # Backward may replay the sampler after the caller replaces it.
            # Capture Python references here; execution owns tensor snapshots.
            if owner is self:
                owner = self._clone_bound(record._owner_ref)
            owner.detector_surface = copy(owner.detector_surface)
            if owner._reference is not None:
                owner._reference = copy(owner._reference)
                owner._reference.owner = owner
        return getattr(owner, operation)(*args)

    def _execute_into(self, value, output, is_project):
        self.last_execution_stats = None
        _reset_snapshot_d2h_bytes(self)
        if self._reference is not None and self.world_size > 1:
            error = None
            try:
                source, sink = _validate_stores(self, value, output, is_project)
            except (TypeError, ValueError, RuntimeError, PermissionError) as failure:
                error = failure
            self._partition.preflight(error, (is_project, self.dtype),
                                      cache_key="operator output")
        else:
            source, sink = _validate_stores(self, value, output, is_project)
        if self._reference is not None:
            with torch.no_grad():
                self._reference.into(source, sink, is_project)
            return output
        with torch.no_grad():
            plan, geometry_spec, geometry = self._prepare_execution(source, is_project, sink)
            if (self.world_size == 1 and geometry_spec is not None
                    and geometry_spec.kind == "sampled"):
                # Caller-owned outputs must stay intact if a later batch is invalid.
                # Tensor-returning calls already validate each batch before use.
                self._validate_surface_geometry(geometry, geometry_spec, plan.devices, plan)
            self._run_store_streamed(source, sink, is_project, geometry if geometry else None, plan, geometry_spec)
        return output

    def __call__(self, volume, *, trajectory=None):
        """Alias for :meth:`project`."""
        return self.project(volume, trajectory=trajectory)

    def _prepare_execution(self, tensor, is_project, output_store=None):
        device = torch.device(getattr(tensor, "device", "cpu"))
        if self.detector_surface is not None:
            # Only eligible full calls need a preliminary snapshot reservation.
            # Explicit streamed jobs first obtain exact shared-offset metadata.
            devices = self._devices or (device,)
            active_devices = devices[:min(len(devices), self.projection_shape[0])]
            full_candidate = (not isinstance(self.detector_surface, ParameterizedSurface)
                              and isinstance(tensor, torch.Tensor) and device.type == "cuda"
                              and self.world_size == 1 and device in active_devices
                              and output_store is None and self.volume_chunk_shape is None
                              and self.view_chunk_size is None and self.detector_chunk_shape is None
                              and self.schedule == "auto" and self.partition == "views")
            if full_candidate:
                plan = self._execution_plan(tensor, is_project, output_store)
                spec, geometry = self._effective_geometry(plan, device)
                if plan is None:
                    return plan, spec, geometry
            else:
                spec, geometry = self._effective_geometry(None, torch.device("cpu"))
            # Exact dtype/shared metadata can admit a borderline full call;
            # reuse the one host snapshot if the preliminary plan streamed.
            plan = self._execution_plan(tensor, is_project, output_store, spec)
        else:
            plan = self._execution_plan(tensor, is_project, output_store)
            spec, geometry = self._effective_geometry(plan, device)
        return plan, spec, geometry

    def _effective_geometry(self, plan, input_device):
        self._agree_geometry_layout()
        if self.detector_surface is None:
            if plan is not None:
                _add_snapshot_d2h_bytes(
                    self,
                    sum(value.numel() * value.element_size() for value in self._learnable if value.is_cuda),
                )
            return None, tuple(component.clone() if plan is None or component.device.type == "cpu"
                               else component.to(device="cpu", copy=True)
                               for component in self._learnable)
        # Full CUDA execution has admitted its snapshots before the callback.
        # Streamed execution and explicit CPU samplers retain host snapshots.
        local = plan is None and input_device.type == "cuda"
        capacity = sum(self._surface_snapshot_buffers()) if local else 0
        arena, cursor = None, 0

        def pack(tensor):
            nonlocal arena, cursor
            if (local and tensor.device == input_device and tensor.layout == torch.strided
                    and not tensor.is_nested and not tensor.is_quantized):
                itemsize = tensor.element_size()
                start = (cursor + itemsize - 1) // itemsize * itemsize
                end = start + tensor.numel() * itemsize
                if end <= capacity:
                    with torch.no_grad():
                        if arena is None:
                            arena = torch.empty(capacity, dtype=torch.uint8, device=input_device)
                        saved = arena[start:end].view(tensor.dtype).reshape(tensor.shape)
                        saved.copy_(tensor.detach())
                    cursor = end
                    return saved, tensor.device
            return tensor.detach().to(device="cpu", copy=True), tensor.device

        def unpack(saved):
            tensor, device = saved
            return tensor.to(device=device)

        error, metadata = None, None
        spec, snapshots = None, ()
        try:
            frames = self._learnable or self._trajectory
            if isinstance(self.detector_surface, ParameterizedSurface):
                surface = self.detector_surface
                values = (*frames, *surface.parameters)
                spec = _GeometrySpec("sampled", surface.sampler, torch.float64)
                snapshots = tuple(value.clone() if value.device.type == "cpu" else value.to(device="cpu", copy=True)
                                  for value in values)
            else:
                with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                    offsets = self._surface_offsets()
                    values = (*frames, offsets)
                    snapshots = tuple(value.clone() if (local and value.device == input_device)
                                      or value.device.type == "cpu" else value.to(device="cpu", copy=True)
                                      for value in values)
                spec = self._surface_spec(frames, offsets)
                metadata = (tuple(offsets.shape), str(offsets.dtype))
            _add_snapshot_d2h_bytes(
                self,
                sum(value.numel() * value.element_size()
                    for value, snapshot in zip(values, snapshots)
                    if value.is_cuda and not snapshot.is_cuda),
            )
        except (TypeError, ValueError, RuntimeError) as failure:
            error = failure
        self._partition.preflight(error, metadata, cache_key="surface snapshot",
                                  revision=self._agreement_revision())
        return spec, snapshots

    def _surface_offsets(self):
        """Sample the legacy callback without expanding a view-by-pixel tensor."""
        if self.beam in _BEAMS_3D:
            n_u, n_v = self.detector_shape
            du, dv = self.detector_spacing
            u_axis = (torch.arange(n_u, dtype=torch.float64, device="cpu") + 0.5 - n_u / 2) * du
            v_axis = (torch.arange(n_v, dtype=torch.float64, device="cpu") + 0.5 - n_v / 2) * dv
            u, v = torch.meshgrid(u_axis, v_axis, indexing="ij")
        else:
            (n_u,) = self.detector_shape
            (du,) = self.detector_spacing
            u = (torch.arange(n_u, dtype=torch.float64, device="cpu") + 0.5 - n_u / 2) * du
            v = torch.zeros_like(u)

        offsets = self.detector_surface(u, v)
        if not isinstance(offsets, torch.Tensor):
            raise TypeError("detector_surface must return a floating-point tensor")
        if not torch.is_floating_point(offsets):
            raise TypeError("detector_surface must return a floating-point tensor")
        shared_shape = (*self.detector_shape, 3)
        per_view_shape = (self._n_views, *shared_shape)
        if tuple(offsets.shape) not in (shared_shape, per_view_shape):
            raise ValueError(
                f"detector_surface output must have shape {shared_shape} or {per_view_shape}"
            )
        return offsets
