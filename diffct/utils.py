"""Utility classes and helper functions for diffct package.

This module provides utility classes and functions for device management,
PyTorch-CUDA bridging, stream caching, trigonometric table generation,
memory layout validation, and CUDA grid computation.
"""

import atexit
import contextlib
from enum import Enum
import functools
import inspect
import math
import sys
import threading
import weakref
import numpy as np
import torch

from .constants import _DTYPE, _TPB_2D, _TPB_3D, _INF, _EPSILON


def _work_dtype(device):
    """Interval, validation and composition math runs in float64 where the device supports it.

    The MPS backend has no float64, so those paths fall back to float32 there.
    """
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def _cast_work(value, device):
    """Cast value to the working dtype on device.

    torch 2.14 MPS returns zeros for a fused MPS->CPU float64 cast, so those
    conversions go through the source device first. Autograd stays connected.
    """
    dtype = _work_dtype(device)
    if value.device.type == "mps" and dtype == torch.float64 and value.device != torch.device(device):
        return value.cpu().to(dtype=dtype).to(device=device)
    return value.to(device=device, dtype=dtype)


def _raise_geometry_errors(checks):
    """Read one validity scalar; fetch individual error flags only on failure."""
    device = next((flag.device for flag, _ in checks if flag.is_cuda), checks[0][0].device)
    failed = torch.stack([flag.to(device=device) for flag, _ in checks])
    if failed.any().item():
        for invalid, (_, message) in zip(failed.tolist(), checks):
            if invalid:
                raise ValueError(message)


class _ExecutionPhase(str, Enum):
    FORWARD_RUNNING = "forward_running"
    FORWARD_SUCCEEDED = "forward_succeeded"
    FORWARD_FAILED = "forward_failed"
    BACKWARD_RUNNING = "backward_running"
    BACKWARD_SUCCEEDED = "backward_succeeded"
    BACKWARD_FAILED = "backward_failed"

    def __str__(self):
        return self.value


_BACKWARD_PHASES = (
    _ExecutionPhase.BACKWARD_RUNNING,
    _ExecutionPhase.BACKWARD_SUCCEEDED,
    _ExecutionPhase.BACKWARD_FAILED,
)


def _owner_weakref(owner):
    ref = getattr(owner, "_report_owner_ref", None)
    return weakref.ref(owner) if ref is None else ref


class ExecutionRecord:
    """Caller-owned execution lifecycle and diagnostics record."""

    __slots__ = (
        "_generation",
        "_owner_ref",
        "_lock",
        "_phase",
        "_forward_stats",
        "_backward_stats",
        "_backward_active",
        "_backward_error",
        "_snapshot_d2h_bytes",
    )

    def __init__(self, generation, owner_ref):
        if generation < 1:
            raise ValueError("execution generation must be positive")
        self._generation = generation
        self._owner_ref = owner_ref
        self._lock = threading.Lock()
        self._phase = _ExecutionPhase.FORWARD_RUNNING
        self._forward_stats = None
        self._backward_stats = None
        self._backward_active = 0
        self._backward_error = False
        self._snapshot_d2h_bytes = 0

    @property
    def generation(self):
        return self._generation

    @property
    def owner(self):
        return self._owner_ref()

    @property
    def phase(self):
        with self._lock:
            return self._phase.value

    @property
    def forward_stats(self):
        with self._lock:
            return self._forward_stats

    @property
    def backward_stats(self):
        with self._lock:
            return self._backward_stats

    @property
    def latest_stats(self):
        with self._lock:
            if self._phase in _BACKWARD_PHASES:
                return self._backward_stats
            return self._forward_stats

    def __repr__(self):
        return f"ExecutionRecord(generation={self._generation}, phase={self.phase!r})"

    def _matches_owner(self, owner_ref):
        if self._owner_ref is owner_ref:
            return True
        target = self._owner_ref()
        return target is not None and target is owner_ref()

    def _set_stats(self, stats, *, is_backward):
        with self._lock:
            if is_backward:
                if self._phase is not _ExecutionPhase.BACKWARD_RUNNING:
                    raise RuntimeError(
                        f"cannot publish backward stats in phase {self._phase.value!r}"
                    )
                if not self._backward_error:
                    self._backward_stats = stats
                return
            if self._phase is not _ExecutionPhase.FORWARD_RUNNING:
                raise RuntimeError(
                    f"cannot publish forward stats in phase {self._phase.value!r}"
                )
            self._forward_stats = stats

    def _finish_forward(self, *, failed):
        with self._lock:
            if self._phase is not _ExecutionPhase.FORWARD_RUNNING:
                raise RuntimeError(
                    f"cannot finish forward in phase {self._phase.value!r}"
                )
            if failed:
                self._forward_stats = None
                self._phase = _ExecutionPhase.FORWARD_FAILED
            else:
                self._phase = _ExecutionPhase.FORWARD_SUCCEEDED

    def _begin_backward(self):
        with self._lock:
            if self._phase in (_ExecutionPhase.FORWARD_RUNNING, _ExecutionPhase.FORWARD_FAILED):
                raise RuntimeError(
                    f"cannot begin backward in phase {self._phase.value!r}"
                )
            if self._backward_active == 0:
                self._backward_stats = None
                self._backward_error = False
                self._phase = _ExecutionPhase.BACKWARD_RUNNING
            self._backward_active += 1

    def _end_backward(self, *, failed):
        with self._lock:
            if self._phase is not _ExecutionPhase.BACKWARD_RUNNING or self._backward_active <= 0:
                raise RuntimeError(
                    f"cannot end backward in phase {self._phase.value!r}"
                )
            self._backward_active -= 1
            if failed:
                self._backward_error = True
                self._backward_stats = None
            if self._backward_active == 0:
                if self._backward_error:
                    self._backward_stats = None
                    self._phase = _ExecutionPhase.BACKWARD_FAILED
                else:
                    self._phase = _ExecutionPhase.BACKWARD_SUCCEEDED

    def _reset_snapshot_d2h(self):
        with self._lock:
            self._snapshot_d2h_bytes = 0

    def _add_snapshot_d2h(self, nbytes):
        with self._lock:
            self._snapshot_d2h_bytes += nbytes

    def _consume_snapshot_d2h(self):
        with self._lock:
            value = self._snapshot_d2h_bytes
            self._snapshot_d2h_bytes = 0
            return value


class _ActiveExecution:
    __slots__ = ("record", "is_backward")

    def __init__(self, record, is_backward):
        self.record = record
        self.is_backward = is_backward


class _ThreadExecutionState:
    __slots__ = ("generations", "records", "direct_stats", "active")

    def __init__(self):
        self.generations = weakref.WeakKeyDictionary()
        self.records = weakref.WeakKeyDictionary()
        self.direct_stats = weakref.WeakKeyDictionary()
        self.active = None


# Each thread owns its generation counters and latest execution records per operator.
_EXECUTION = threading.local()


def _execution_state():
    state = getattr(_EXECUTION, "state", None)
    if state is None:
        state = _EXECUTION.state = _ThreadExecutionState()
    return state


def _active_execution():
    return _execution_state().active


def _active_execution_record():
    active = _active_execution()
    return None if active is None else active.record


def _matching_active_record(owner):
    active = _active_execution()
    if active is None:
        return None
    return active.record if active.record._matches_owner(_owner_weakref(owner)) else None


def _reset_snapshot_d2h_bytes(owner):
    record = _matching_active_record(owner)
    if record is not None:
        record._reset_snapshot_d2h()


def _add_snapshot_d2h_bytes(owner, nbytes):
    if nbytes <= 0:
        return
    record = _matching_active_record(owner)
    if record is not None:
        record._add_snapshot_d2h(nbytes)


def _consume_snapshot_d2h_bytes(owner):
    record = _matching_active_record(owner)
    return 0 if record is None else record._consume_snapshot_d2h()


@contextlib.contextmanager
def _execution_forward(owner):
    owner_ref = _owner_weakref(owner)
    report_owner = owner_ref()
    if report_owner is None:
        raise RuntimeError("cannot start execution for garbage-collected Projector")
    state = _execution_state()
    generation = state.generations.get(report_owner, 0) + 1
    state.generations[report_owner] = generation
    record = ExecutionRecord(generation, owner_ref)
    state.records[report_owner] = record
    state.direct_stats.pop(report_owner, None)
    previous = state.active
    state.active = _ActiveExecution(record, False)
    failed = False
    try:
        yield record
    except BaseException:
        failed = True
        raise
    finally:
        state.active = previous
        record._finish_forward(failed=failed)


@contextlib.contextmanager
def _execution_backward(record):
    if record is None:
        yield
        return
    state = _execution_state()
    previous = state.active
    record._begin_backward()
    state.active = _ActiveExecution(record, True)
    failed = False
    try:
        yield record
    except BaseException:
        failed = True
        raise
    finally:
        state.active = previous
        record._end_backward(failed=failed)


class _LastExecution:
    """Read-only ``last_execution`` descriptor backed by per-thread records."""

    def __get__(self, owner, kind=None):
        if owner is None:
            return self
        report_owner = _owner_weakref(owner)()
        if report_owner is None:
            return None
        return _execution_state().records.get(report_owner)

    def __set__(self, owner, value):
        raise AttributeError("last_execution is read-only")


class _ExecutionStats:
    """``last_execution_stats`` view over the per-thread latest execution record."""

    def __get__(self, owner, kind=None):
        if owner is None:
            return self
        owner_ref = _owner_weakref(owner)
        report_owner = owner_ref()
        state = _execution_state()
        if report_owner is not None:
            record = state.records.get(report_owner)
            if record is not None:
                return record.latest_stats
        active = state.active
        if active is not None and active.record._matches_owner(owner_ref):
            return active.record.latest_stats
        if report_owner is None:
            return None
        return state.direct_stats.get(report_owner)

    def __set__(self, owner, value):
        owner_ref = _owner_weakref(owner)
        active = _active_execution()
        if active is not None and active.record._matches_owner(owner_ref):
            active.record._set_stats(value, is_backward=active.is_backward)
            return
        report_owner = owner_ref()
        if report_owner is not None:
            _execution_state().direct_stats[report_owner] = value


# ============================================================================
# Device Management Utilities
# ============================================================================

class DeviceManager:
    """Utilities for managing PyTorch tensor devices."""

    @staticmethod
    def get_device(tensor):
        """Get the device of a PyTorch tensor.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor whose device to determine.

        Returns
        -------
        torch.device
            Device of the tensor or CPU if unavailable.

        Examples
        --------
        >>> DeviceManager.get_device(torch.tensor([1, 2, 3]))
        device(type='cpu')
        """
        return tensor.device if hasattr(tensor, "device") else torch.device("cpu")

    @staticmethod
    def ensure_device(tensor, device):
        """Ensure a tensor resides on a given device.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor to move.
        device : torch.device
            Desired device.

        Returns
        -------
        torch.Tensor
            Tensor on the specified device. Unchanged if already on it.

        Examples
        --------
        >>> DeviceManager.ensure_device(
        ...     torch.tensor([1, 2, 3]),
        ...     torch.device('cuda')
        ... )
        tensor([1, 2, 3], device='cuda:0')
        """
        if hasattr(tensor, "to") and tensor.device != device:
            return tensor.to(device)
        return tensor


# ============================================================================
# PyTorch-CUDA Bridge
# ============================================================================

class TorchCUDABridge:
    """Bridge between PyTorch tensors and Numba CUDA arrays."""

    @staticmethod
    def tensor_to_cuda_array(tensor):
        """Convert a PyTorch CUDA tensor to a Numba CUDA DeviceNDArray.

        Provides a zero-copy view of a detached PyTorch tensor as a Numba CUDA array,
        avoiding CPU data transfers. The returned array shares memory with the
        original tensor.

        Parameters
        ----------
        tensor : torch.Tensor
            PyTorch tensor on a CUDA device.

        Returns
        -------
        numba.cuda.cudadrv.devicearray.DeviceNDArray
            Numba CUDA array view sharing memory with `tensor`.

        Raises
        ------
        ValueError
            If `tensor` is not on a CUDA device.

        Examples
        --------
        >>> t = torch.randn(10, device='cuda')
        >>> arr = TorchCUDABridge.tensor_to_cuda_array(t)
        """
        if not tensor.is_cuda:
            raise ValueError("Tensor must be on CUDA device")
        from numba import cuda

        return cuda.as_cuda_array(tensor.detach())


# ============================================================================
# Stream Management (cached external Numba stream)
# ============================================================================

_cached_stream_ptr = None
_cached_numba_stream = None
# One thread at a time reads and replaces the cache entry.
_STREAM_CACHE_LOCK = threading.Lock()


def _get_numba_external_stream_for(pt_stream=None):
    """Return a cached numba.cuda.external_stream for the current PyTorch CUDA stream.

    Caches by the CUDA device and stream pointer to avoid repeated construction.

    Parameters
    ----------
    pt_stream : torch.cuda.Stream, optional
        PyTorch CUDA stream. If None, uses current stream.

    Returns
    -------
    numba.cuda.cudadrv.driver.Stream
        Numba external stream wrapper around PyTorch CUDA stream.
    """
    global _cached_stream_ptr, _cached_numba_stream
    if pt_stream is None:
        pt_stream = torch.cuda.current_stream()
    # A stream pointer is only unique within one CUDA device.
    ptr = int(pt_stream.cuda_stream)
    device_index = pt_stream.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    key = (device_index, ptr)
    from numba import cuda

    with _STREAM_CACHE_LOCK:
        if _cached_stream_ptr == key and _cached_numba_stream is not None:
            return _cached_numba_stream
        numba_stream = cuda.external_stream(pt_stream.cuda_stream)
        _cached_stream_ptr = key
        _cached_numba_stream = numba_stream
        return numba_stream


@contextlib.contextmanager
def _cuda_context(device):
    """Make ``device`` the current device for PyTorch and Numba.

    Kernel launches then use the CUDA context and the current stream of the
    device that holds the data, not of the device that happens to be current.
    """
    from numba import cuda

    device = torch.device(device)
    with torch.cuda.device(device), cuda.gpus[device.index]:
        yield


def _on_device_of(name):
    """Run the decorated function in the CUDA context of its argument ``name``.

    The argument may be passed by position or by keyword.
    """
    def decorate(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = signature.bind_partial(*args, **kwargs).arguments
            tensor = bound[name] if name in bound else None
            if not (isinstance(tensor, torch.Tensor) and tensor.is_cuda):
                return fn(*args, **kwargs)
            with _cuda_context(tensor.device):
                return fn(*args, **kwargs)
        return wrapper
    return decorate


def _keep_cuda_modules_at_exit():
    """Stop numba-cuda from unloading CUDA modules while the interpreter exits.

    numba-cuda queues module unloads and other deallocations, and flushes a
    queue once it passes a count or byte limit. After kernels were loaded on
    several GPUs, a flush during interpreter shutdown can unload the same
    library twice and corrupt the heap, so the process crashes after all work
    is done. The process exit releases these resources anyway.

    Raising the limits is not enough: the byte limit is
    ``int(capacity * CUDA_DEALLOCS_RATIO)``, and queues with no capacity set
    have a limit of 0 bytes for any finite ratio. numba-cuda skips the flush
    while a queue is disabled, so disable every queue for the rest of the exit.
    The CUDA simulator loads no modules and has no deallocation queues.
    """
    if "numba.cuda.cudadrv.driver" not in sys.modules:
        return
    from numba.core import config

    if config.ENABLE_CUDASIM:
        return
    from numba.cuda.cudadrv.driver import _PendingDeallocs

    _PendingDeallocs.is_disabled = property(lambda self: True)


class _ExitOrderAnchor:
    pass


# weakref.finalize registers its atexit hook with its first finalizer. Create one
# now, so that the handler below is registered later and runs before it.
_EXIT_ORDER_ANCHOR = _ExitOrderAnchor()
weakref.finalize(_EXIT_ORDER_ANCHOR, lambda: None)
atexit.register(_keep_cuda_modules_at_exit)


# ============================================================================
# GPU-aware Trigonometric Table Generation
# ============================================================================

def _trig_tables(angles, dtype=_DTYPE, device=None):
    """Compute cosine and sine tables for input angles.

    Precompute cosine and sine values and return as torch tensors on the
    same device as `angles`.

    Parameters
    ----------
    angles : array-like or torch.Tensor
        Projection angles in radians. Can be a NumPy array or a PyTorch tensor on CPU or CUDA.
    dtype : numpy.dtype or torch.dtype, optional
        Desired data type for output tables. Default is `_DTYPE`.
    device : torch.device, optional
        Target device for output tensors. If None, uses the device of `angles`.

    Returns
    -------
    cos : torch.Tensor
        Cosine values of `angles` on the same device.
    sin : torch.Tensor
        Sine values of `angles` on the same device.

    Examples
    --------
    >>> angles = torch.linspace(0, torch.pi, 180, device='cuda')
    >>> cos, sin = _trig_tables(angles)
    >>> cos.device
    device(type='cuda', index=0)
    """
    if isinstance(angles, torch.Tensor):
        device = angles.device if device is None else device
        if not isinstance(dtype, torch.dtype):
            dtype = torch.from_numpy(np.zeros(0, dtype=dtype)).dtype
        # Compute both cos and sin in one call to avoid redundant kernel launches
        angles_device = angles.to(dtype=dtype, device=device)
        cos = torch.cos(angles_device)
        sin = torch.sin(angles_device)
        return cos, sin
    else:
        # fallback for non-tensor inputs: compute via PyTorch on CPU for consistency
        # Determine desired torch dtype
        if isinstance(dtype, torch.dtype):
            torch_dtype = dtype
        else:
            _NP_TO_TORCH = {
                np.float32: torch.float32,
                np.float64: torch.float64,
            }
            torch_dtype = _NP_TO_TORCH.get(dtype, torch.float32)
        # Convert input angles to a CPU torch tensor and compute both simultaneously
        angles_cpu = torch.tensor(angles, dtype=torch_dtype)
        cos_cpu = torch.cos(angles_cpu)
        sin_cpu = torch.sin(angles_cpu)
        if device is not None:
            return cos_cpu.to(device), sin_cpu.to(device)
        else:
            return cos_cpu, sin_cpu


# ============================================================================
# Memory Layout Validation
# ============================================================================

def _validate_3d_memory_layout(tensor, expected_order='DHW'):
    """Validate 3D tensor memory layout to prevent coordinate system inconsistencies.

    Parameters
    ----------
    tensor : torch.Tensor
        3D tensor to validate
    expected_order : str, optional
        Expected memory order ('DHW', 'VHW', etc.). Default is 'DHW'.

    Raises
    ------
    ValueError
        If tensor has unexpected memory layout or is non-contiguous
    """
    shape = tensor.shape
    if len(shape) != 3:
        raise ValueError(f"Expected 3D tensor, got {len(shape)}D")

    # Early return for common case - contiguous tensor with expected ordering
    if tensor.is_contiguous() and expected_order in ('DHW', 'VHW'):
        # For DHW and VHW, the expected order matches memory layout when contiguous
        return

    # Only check memory order for DHW and VHW, not for internal WHD layout
    if expected_order in ('DHW', 'VHW'):
        if not tensor.is_contiguous():
            raise ValueError(
                "Input tensor must be contiguous. Call .contiguous() before passing to "
                "cone beam functions to avoid memory duplication and ensure correct results."
            )

        strides = tensor.stride()
        order_mapping = {
            'DHW': (0, 1, 2),  # Depth, Height, Width
            'VHW': (0, 1, 2),  # Views, Height, Width (for sinograms)
        }
        if expected_order not in order_mapping:
            raise ValueError(f"Unsupported expected_order: {expected_order}")

        expected_stride_order = order_mapping[expected_order]
        # Check if actual strides match expected order
        sorted_strides = sorted(enumerate(strides), key=lambda x: x[1], reverse=True)
        actual_order = tuple(idx for idx, _ in sorted_strides)

        if actual_order != expected_stride_order:
            # Create appropriate error message based on context
            if expected_order == 'VHW':
                actual_str = f"({shape[0]}, {shape[1]}, {shape[2]})"
                expected_str = "(Views, Height, Width)"
                fix_str = "ensure your sinogram has shape (num_views, det_v, det_u)"
            elif expected_order == 'DHW':
                actual_str = f"({shape[0]}, {shape[1]}, {shape[2]})"
                expected_str = "(Depth, Height, Width)"
                fix_str = "ensure your volume has shape (D, H, W)"
            else:
                actual_str = str(tuple(shape))
                expected_str = expected_order
                fix_str = "check tensor dimensions"

            raise ValueError(
                f"Memory layout mismatch: expected {expected_str} order, "
                f"but tensor has shape {actual_str}. Please {fix_str} and ensure "
                f"the tensor is contiguous (.contiguous()) before passing to the function."
            )
    # For 'WHD' (internal layout), skip stride check entirely


# ============================================================================
# CUDA Grid Computation
# ============================================================================

def _grid_2d(n1, n2, tpb=_TPB_2D):
    """Compute 2D CUDA grid and block dimensions.

    Determine optimal grid and block sizes for 2D CUDA ray-tracing kernels.

    Parameters
    ----------
    n1 : int
        Number of elements along the first dimension (e.g., projection angles).
    n2 : int
        Number of elements along the second dimension (e.g., detector elements).
    tpb : tuple of int, optional
        Threads per block (default is `_TPB_2D`) to balance occupancy and memory.

    Returns
    -------
    grid : tuple of int
        Blocks count per axis.
    tpb : tuple of int
        Threads per block per axis.

    Examples
    --------
    >>> grid, tpb = _grid_2d(180, 256)
    >>> grid
    (12, 16)
    >>> tpb
    (16, 16)
    """
    return (math.ceil(n1 / tpb[0]), math.ceil(n2 / tpb[1])), tpb


def _grid_3d(n1, n2, n3, tpb=_TPB_3D):
    """Compute 3D CUDA grid and block dimensions.

    Determine optimal grid and block sizes for 3D CUDA cone-beam kernels.

    Parameters
    ----------
    n1 : int
        Number of elements along the first dimension (e.g., projection views).
    n2 : int
        Number of elements along the second dimension (e.g., detector u-axis).
    n3 : int
        Number of elements along the third dimension (e.g., detector v-axis).
    tpb : tuple of int, optional
        Threads per block (default is `_TPB_3D`) to balance occupancy and registers.

    Returns
    -------
    grid : tuple of int
        Blocks count per axis.
    tpb : tuple of int
        Threads per block per axis.

    Examples
    --------
    >>> grid, tpb = _grid_3d(360, 256, 256)
    >>> grid
    (45, 32, 32)
    >>> tpb
    (8, 8, 8)
    """
    return (
        math.ceil(n1 / tpb[0]),
        math.ceil(n2 / tpb[1]),
        math.ceil(n3 / tpb[2]),
    ), tpb
