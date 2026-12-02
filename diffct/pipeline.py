"""Host-memory ceilings for the bounded transfer pipeline."""

from enum import Enum
from itertools import product
import math

import torch

# These are memory policy ceilings, independent of a card's device capacity.
# They do not claim an optimal transfer size on every PCIe/storage system.
_HOST_SLOT_BYTES = 8 * 1024 ** 2
_HOST_SCRATCH_BYTES = 8 * 1024 ** 2
_GEOMETRY_WORK_BYTES = 8 * 1024 ** 2


class _SlotPhase(str, Enum):
    IDLE = "idle"
    RESERVED = "reserved"
    UPLOAD_PENDING = "upload_pending"
    DOWNLOAD_PENDING = "download_pending"
    DRAINING = "draining"
    CLOSED = "closed"

    def __str__(self):
        return self.value


class _PipelinePhase(str, Enum):
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"

    def __str__(self):
        return self.value


def _phase_error(kind, action, phase):
    return RuntimeError(f"cannot {action} {kind} in phase {str(phase)!r}")


def _require_open_phase(obj, action, kind):
    phase = getattr(obj, "phase", _PipelinePhase.OPEN)
    if phase != _PipelinePhase.OPEN:
        raise _phase_error(kind, action, phase)


def _fragments(shape, elements):
    """Rectangular fragments, including strided caller data, without flatten copies."""
    parts, remaining = [1] * len(shape), max(1, elements)
    for axis in reversed(range(len(shape))):
        parts[axis] = min(shape[axis], remaining)
        remaining = max(1, remaining // max(1, parts[axis]))
    if any(size == 0 for size in shape):
        return
    for starts in product(*(range(0, size, part) for size, part in zip(shape, parts))):
        yield tuple(slice(start, min(start + part, size))
                    for start, part, size in zip(starts, parts, shape))


def _selected(outer, inner):
    return tuple(slice(first.start + second.start, first.start + second.stop)
                 for first, second in zip(outer, inner))


def _copy(target, source, stats):
    target.copy_(source, non_blocking=True)
    if target.device != source.device:
        direction = ("h2d" if source.device.type == "cpu" else
                     "d2h" if target.device.type == "cpu" else "p2p")
        stats[direction + "_bytes"] += target.numel() * target.element_size()


class _HostSlot:
    def __init__(self, elements):
        self.tensor = torch.empty(
            elements, dtype=torch.float32, device="cpu", pin_memory=torch.cuda.is_available(),
        )
        self.event = None
        self.drain = None
        self._phase = _SlotPhase.IDLE

    @property
    def phase(self):
        return self._phase

    def reserve(self):
        if self._phase in (_SlotPhase.UPLOAD_PENDING, _SlotPhase.DOWNLOAD_PENDING):
            self.finish()
        if self._phase is not _SlotPhase.IDLE:
            raise _phase_error("_HostSlot", "reserve", self._phase)
        self._phase = _SlotPhase.RESERVED
        return self

    def _mark_transfer(self, action, target_phase, event, drain):
        if self._phase is not _SlotPhase.RESERVED:
            raise _phase_error("_HostSlot", action, self._phase)
        if event is None:
            raise RuntimeError(
                f"cannot {action} _HostSlot in phase {self._phase.value!r} with event=None"
            )
        self.event = event
        self.drain = drain
        self._phase = target_phase

    def mark_upload(self, event):
        self._mark_transfer("mark_upload", _SlotPhase.UPLOAD_PENDING, event, None)

    def mark_download(self, event, drain=None):
        self._mark_transfer("mark_download", _SlotPhase.DOWNLOAD_PENDING, event, drain)

    def set_drain(self, drain):
        if self._phase is not _SlotPhase.DOWNLOAD_PENDING:
            raise _phase_error("_HostSlot", "set_drain", self._phase)
        if self.drain is not None:
            raise RuntimeError(
                f"cannot set_drain _HostSlot in phase {self._phase.value!r}: drain already set"
            )
        self.drain = drain

    def _sync_event(self):
        event, self.event = self.event, None
        if event is None:
            return
        try:
            event.synchronize()
        except BaseException:
            self.drain = None
            self._phase = _SlotPhase.IDLE
            raise

    def finish(self):
        if self._phase in (_SlotPhase.IDLE, _SlotPhase.CLOSED):
            return
        if self._phase is _SlotPhase.DRAINING:
            raise _phase_error("_HostSlot", "finish", self._phase)
        if self._phase is _SlotPhase.RESERVED:
            self.event = None
            self.drain = None
            self._phase = _SlotPhase.IDLE
            return
        phase = self._phase
        self._sync_event()
        if phase is _SlotPhase.UPLOAD_PENDING:
            self.drain = None
            self._phase = _SlotPhase.IDLE
            return
        drain, self.drain = self.drain, None
        self._phase = _SlotPhase.DRAINING
        try:
            if drain is not None:
                drain()
        finally:
            self._phase = _SlotPhase.IDLE

    def close(self):
        if self._phase is _SlotPhase.CLOSED:
            return
        try:
            self.finish()
        finally:
            self._phase = _SlotPhase.CLOSED
            self.event = None
            self.drain = None


class _DevicePipeline:
    """Two reusable host slots; events own all asynchronous transfer lifetimes."""
    def __init__(self, device, elements, stats, slots=2):
        self.device, self.stats = device, stats
        self.caller = torch.cuda.current_stream(device)
        self.upload = torch.cuda.Stream(device=device)
        self.compute = self.caller
        self.download = torch.cuda.Stream(device=device)
        for stream in (self.upload, self.download):
            stream.wait_stream(self.caller)
        self.capacity = max(1, min(elements, _HOST_SLOT_BYTES // 4))
        self.host = [_HostSlot(self.capacity) for _ in range(slots)]
        self.cursor = 0
        self.pending = []
        self.output_streams = {}
        self.outputs = []
        self._phase = _PipelinePhase.OPEN

    @property
    def phase(self):
        return self._phase

    def empty(self, shape, *, dtype=torch.float32):
        _require_open_phase(self, "empty", "_DevicePipeline")
        # Native cached blocks belong to their allocation stream. Keep that
        # owner stable across calls, then fence reuse before a new upload.
        with torch.cuda.device(self.device), torch.cuda.stream(self.caller):
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
        self.upload.wait_stream(self.caller)
        return tensor

    def reclaim_output(self, keep=None):
        """Keep one previous drain in flight when the two-epoch plan permits it."""
        _require_open_phase(self, "reclaim_output", "_DevicePipeline")
        self.outputs[:] = [event for event in self.outputs if not event.query()]
        keep = len(self.host) - 1 if keep is None else keep
        while len(self.outputs) > keep:
            self.outputs.pop(0).synchronize()
        self.pending[:] = [entry for entry in self.pending if not entry[0].query()]

    def retain(self, event, source, target):
        _require_open_phase(self, "retain", "_DevicePipeline")
        self.pending[:] = [entry for entry in self.pending if not entry[0].query()]
        if len(self.pending) >= len(self.host):
            self.pending[0][0].synchronize()
            self.pending.pop(0)
        self.pending.append((event, source, target))

    def slot(self):
        _require_open_phase(self, "slot", "_DevicePipeline")
        slot = self.host[self.cursor % len(self.host)]
        self.cursor += 1
        slot.reserve()
        return slot

    def ordered_host_slots(self):
        """Return slots in reservation order so deferred writes stay ordered."""
        return tuple(self.host[(self.cursor + offset) % len(self.host)]
                     for offset in range(len(self.host)))

    @staticmethod
    def event(stream):
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def upload_tensor(self, source, target):
        _require_open_phase(self, "upload_tensor", "_DevicePipeline")
        origin = torch.cuda.current_stream(source.device) if source.is_cuda else None
        with torch.cuda.device(self.device), torch.cuda.stream(self.upload):
            if source.is_cuda:
                self.upload.wait_stream(origin)
                try:
                    _copy(target, source, self.stats)
                finally:
                    ready = self.event(self.upload)
                    self.retain(ready, source, target)
                return ready
            else:
                limit = min(self.capacity, _HOST_SCRATCH_BYTES // source.element_size())
                for selected in _fragments(tuple(source.shape), limit):
                    value = source[selected]
                    slot = self.slot()
                    pinned = slot.tensor[:value.numel()].view(value.shape)
                    pinned.copy_(value)
                    destination = target[selected]
                    try:
                        _copy(destination, pinned, self.stats)
                    finally:
                        ready = self.event(self.upload)
                        slot.mark_upload(ready)
                        self.retain(ready, None, destination)
            return self.event(self.upload)

    def upload_store(self, store, selected, target):
        _require_open_phase(self, "upload_store", "_DevicePipeline")
        source_device = torch.device(getattr(store, "device", "cpu"))
        itemsize = torch.empty((), dtype=store.dtype, device="cpu").element_size()
        limit = math.prod(target.shape) if source_device.type == "cuda" else min(
            self.capacity, _HOST_SCRATCH_BYTES // itemsize,
        )
        ready = None
        for fragment in _fragments(tuple(target.shape), limit):
            value = store.read(_selected(selected, fragment)).detach()
            ready = self.upload_tensor(value, target[fragment])
            del value
        return ready

    def drain_tensor(self, tensor, ready, store, selected, *, accumulate=False):
        """Queue fragment drains; CPU stores are called only after D2H completes."""
        _require_open_phase(self, "drain_tensor", "_DevicePipeline")
        self.reclaim_output()
        output_device = torch.device(getattr(store, "device", "cpu"))
        if output_device.type == "cuda":
            if output_device == self.device:
                stream, caller = self.download, self.caller
            else:
                if output_device not in self.output_streams:
                    caller = torch.cuda.current_stream(output_device)
                    stream = torch.cuda.Stream(device=output_device)
                    stream.wait_stream(caller)
                    self.output_streams[output_device] = stream, caller
                stream, caller = self.output_streams[output_device]
            with torch.cuda.device(output_device), torch.cuda.stream(stream):
                stream.wait_event(ready)
                value = tensor
                if output_device != tensor.device:
                    with torch.cuda.stream(caller):
                        value = torch.empty(tensor.shape, dtype=tensor.dtype, device=output_device)
                    stream.wait_stream(caller)
                try:
                    if output_device != tensor.device:
                        _copy(value, tensor, self.stats)
                    store.write(selected, value, accumulate=accumulate)
                finally:
                    done = self.event(stream)
                    self.retain(done, tensor, value)
            caller.wait_event(done)
            self.outputs.append(done)
            return done
        last = ready
        for fragment in _fragments(tuple(tensor.shape), min(self.capacity, _HOST_SCRATCH_BYTES // 4)):
            slot = self.slot()
            source = tensor[fragment]
            pinned = slot.tensor[:source.numel()].view(source.shape)
            with torch.cuda.device(self.device), torch.cuda.stream(self.download):
                self.download.wait_event(ready)
                try:
                    _copy(pinned, source, self.stats)
                finally:
                    done = self.event(self.download)
                    slot.mark_download(done)
                    self.retain(done, source, None)
            output_slice = _selected(selected, fragment)
            slot.set_drain(lambda pinned=pinned, output_slice=output_slice: store.write(
                output_slice, pinned, accumulate=accumulate,
            ))
            last = done
            if getattr(store, "synchronous", False):
                slot.finish()
        self.outputs.append(last)
        return last

    def _release_resources(self):
        try:
            # Also cover a backend exception before a normal completion marker.
            for stream in (self.upload, self.compute, self.download):
                self.event(stream).synchronize()
            for event, _, _ in self.pending:
                event.synchronize()
            for stream, caller in self.output_streams.values():
                self.event(stream).synchronize()
                caller.wait_stream(stream)
            self.caller.wait_stream(self.download)
        finally:
            self.pending.clear()
            self.outputs.clear()
            self.output_streams.clear()
            self.host.clear()
            self._phase = _PipelinePhase.CLOSED

    def close(self):
        if self._phase is _PipelinePhase.CLOSED:
            return
        if self._phase is not _PipelinePhase.OPEN:
            raise _phase_error("_DevicePipeline", "close", self._phase)
        self._phase = _PipelinePhase.CLOSING
        error = None
        try:
            for slot in self.ordered_host_slots():
                try:
                    slot.close()
                except BaseException as caught:
                    if error is None:
                        error = caught
        finally:
            self._release_resources()
        if error is not None:
            raise error


class _TransferPipeline:
    def __init__(self, devices, elements, stats, slots=2):
        self.devices, self.elements, self.stats, self.slots = devices, elements, stats, slots
        self.pipes = {}
        self._phase = _PipelinePhase.OPEN

    @property
    def phase(self):
        return self._phase

    def __enter__(self):
        _require_open_phase(self, "enter", "_TransferPipeline")
        return self

    def for_device(self, device):
        _require_open_phase(self, "for_device", "_TransferPipeline")
        if device not in self.pipes:
            pipe = _DevicePipeline(device, self.elements, self.stats, self.slots)
            self.pipes[device] = pipe
            live = sum(len(value.host) * value.capacity * 4 for value in self.pipes.values())
            self.stats["pinned_bytes_peak"] = max(self.stats["pinned_bytes_peak"], live)
        return self.pipes[device]

    def close(self):
        if self._phase is _PipelinePhase.CLOSED:
            return
        if self._phase is not _PipelinePhase.OPEN:
            raise _phase_error("_TransferPipeline", "close", self._phase)
        self._phase = _PipelinePhase.CLOSING
        close_error = None
        try:
            for pipe in self.pipes.values():
                try:
                    pipe.close()
                except BaseException as caught:
                    if close_error is None:
                        close_error = caught
        finally:
            self.pipes.clear()
            self._phase = _PipelinePhase.CLOSED
        if close_error is not None:
            raise close_error

    def __exit__(self, kind, error, traceback):
        if error is None:
            self.close()
            return
        try:
            self.close()
        except BaseException:
            pass
