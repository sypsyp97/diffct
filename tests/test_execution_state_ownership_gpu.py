"""Real NVIDIA CUDA execution records and transfer phases."""

from copy import deepcopy
import threading

import pytest
import torch
from numba.core import config

from diffct import TensorStore
import diffct.pipeline as pipeline
from tests.test_execution_state_ownership import (
    CHORD, OPERATIONS, WAIT_SECONDS, _InjectedError, _backward_with_sparse_cotangent,
    _forward_record, _pipeline_phase, _projector, _run_workers, _slot_phase, _value,
)


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(config.ENABLE_CUDASIM or not torch.cuda.is_available() or torch.version.hip is not None,
                       reason="real NVIDIA CUDA is required"),
]

NATIVE_STAT_KEYS = {
    "operation", "schedule", "chunk_shape", "view_chunk_size", "detector_chunk_shape",
    "surface_batch", "window_size", "gpu_budget_bytes", "estimated_gpu_bytes",
    "reservation_budget_bytes", "estimated_reserved_bytes", "pinned_bytes_peak",
    "h2d_bytes", "d2h_bytes", "p2p_bytes", "kernel_launches", "layout_preparations",
    "collective_calls", "collective_bytes", "pilot",
}


def _assert_streamed_stats(stats, operation):
    keys = NATIVE_STAT_KEYS if operation == "geometry_vjp" else NATIVE_STAT_KEYS | {"selection_cached"}
    assert isinstance(stats, dict) and stats.keys() == keys
    assert stats["operation"] == operation and stats["kernel_launches"] > 0


def test_cuda_transfer_phases_own_real_events_and_commit_the_deferred_store_write():
    device = torch.device("cuda", torch.cuda.current_device())
    stats = dict(pinned_bytes_peak=0, h2d_bytes=0, d2h_bytes=0, p2p_bytes=0)
    data = torch.tensor([2., 3., 5., 7., 11.])
    output = torch.full_like(data, -1)
    with pipeline._TransferPipeline((device,), data.numel(), stats) as transfer:
        _pipeline_phase(transfer, "open")
        pipe = transfer.for_device(device)
        _pipeline_phase(pipe, "open")
        target = pipe.empty(data.shape)
        ready = pipe.upload_tensor(data, target)
        slots = tuple(pipe.host)
        upload, = [slot for slot in slots if slot.phase.value == "upload_pending"]
        uploaded = upload.event
        assert isinstance(uploaded, torch.cuda.Event) and upload.tensor.is_pinned()
        assert upload.drain is None
        done = pipe.drain_tensor(target, ready, TensorStore(output), (slice(0, data.numel()),))
        download, = [slot for slot in slots if slot.phase.value == "download_pending"]
        assert download is not upload and download.event is done and callable(download.drain)
        assert torch.equal(output, torch.full_like(data, -1))

    assert torch.equal(output, data)
    assert uploaded.query() and ready.query() and done.query()
    assert stats["h2d_bytes"] == stats["d2h_bytes"] == data.numel() * data.element_size()
    _pipeline_phase(transfer, "closed")
    _pipeline_phase(pipe, "closed")
    for slot in slots:
        _slot_phase(slot, "closed")
        assert slot.event is slot.drain is None


@pytest.mark.parametrize("operation", OPERATIONS)
def test_native_full_cuda_batch_keeps_a_single_uninstrumented_generation(operation):
    projector, _, _ = _projector(backend="numba")
    value = torch.stack([_value(seed, dtype=torch.float32, device="cuda") for seed in (2, 3, 5)])
    value.requires_grad_()
    call = getattr(projector, operation)
    result = call(value)
    record = _forward_record(projector, 1, operation, instrumented=False)
    torch.testing.assert_close(result, value * CHORD, rtol=2e-5, atol=2e-6)

    result.sum().backward()
    torch.testing.assert_close(value.grad, torch.full_like(value, CHORD), rtol=2e-5, atol=2e-6)
    assert projector.last_execution is record and record.phase == "backward_succeeded"
    assert record.backward_stats is record.latest_stats is projector.last_execution_stats is None
    call(_value(7, dtype=torch.float32, device="cuda"))
    _forward_record(projector, 2, operation, instrumented=False)


@pytest.mark.parametrize("kind,geometry_grad", (("override", False), ("learnable", True), ("surface", True)))
def test_native_streamed_bound_reports_follow_the_caller_through_success_and_failure(kind, geometry_grad):
    fail_sampling = False

    def observe_sample():
        if fail_sampling:
            raise _InjectedError("native surface sampler failed")

    projector, options, parameter = _projector(kind, geometry_grad=geometry_grad, backend="numba",
                                                volume_chunk_shape=(1, 1), view_chunk_size=1, schedule="spatial",
                                                on_sample=observe_sample)
    old_input = _value(2, dtype=torch.float32, grad=not geometry_grad)
    current_input = _value(5, dtype=torch.float32, grad=not geometry_grad)
    old = projector.project(old_input, **options)
    first = _forward_record(projector, 1, "project")
    _assert_streamed_stats(first.forward_stats, "project")
    current = projector.project(current_input, **options)
    second = _forward_record(projector, 2, "project")
    forward_stats = second.forward_stats
    forward_snapshot = deepcopy(forward_stats)
    _assert_streamed_stats(forward_stats, "project")

    old.sum().backward()
    leaf = parameter if geometry_grad else old_input
    assert leaf.grad is not None and leaf.grad.abs().max().item() > 0
    assert first.owner is projector and first.phase == "backward_succeeded"
    assert first.latest_stats is first.backward_stats
    operation = "geometry_vjp" if geometry_grad else "backproject"
    _assert_streamed_stats(first.backward_stats, operation)
    stale_report = first.backward_stats
    stale_snapshot = deepcopy(stale_report)
    assert _forward_record(projector, 2, "project") is second
    assert second.forward_stats is forward_stats and forward_stats == forward_snapshot

    if geometry_grad:
        parameter.grad = None
    current.sum().backward(retain_graph=True)
    leaf = parameter if geometry_grad else current_input
    assert leaf.grad is not None and leaf.grad.abs().max().item() > 0
    assert projector.last_execution is second and second.phase == "backward_succeeded"
    assert projector.last_execution_stats is second.latest_stats is second.backward_stats
    assert second.backward_stats is not stale_report
    _assert_streamed_stats(second.backward_stats, operation)

    if kind == "surface":
        fail_sampling = True
        with pytest.raises(_InjectedError, match="native surface sampler failed"):
            current.sum().backward()
    else:
        _backward_with_sparse_cotangent(current)
    assert projector.last_execution is second and second.owner is projector
    assert second.phase == "backward_failed" and second.forward_stats is forward_stats
    assert forward_stats == forward_snapshot
    assert second.backward_stats is second.latest_stats is projector.last_execution_stats is None
    assert first.latest_stats is first.backward_stats is stale_report and stale_report == stale_snapshot


def test_native_streamed_stale_backward_failure_preserves_newer_forward_stats():
    fail_sampling = False

    def observe_sample():
        if fail_sampling:
            raise _InjectedError("native surface sampler failed")

    projector, options, _ = _projector("surface", geometry_grad=True, backend="numba",
                                       volume_chunk_shape=(1, 1), view_chunk_size=1, schedule="spatial",
                                       on_sample=observe_sample)
    y1 = projector.project(_value(2, dtype=torch.float32), **options)
    record1 = _forward_record(projector, 1, "project")
    stats1 = record1.forward_stats
    _assert_streamed_stats(stats1, "project")
    snapshot1 = deepcopy(stats1)

    projector.project(_value(5, dtype=torch.float32), **options)
    record2 = _forward_record(projector, 2, "project")
    stats2 = projector.last_execution_stats
    _assert_streamed_stats(stats2, "project")
    snapshot2 = deepcopy(stats2)

    fail_sampling = True
    with pytest.raises(_InjectedError, match="native surface sampler failed"):
        y1.sum().backward()

    assert record1.phase == "backward_failed"
    assert record1.backward_stats is record1.latest_stats is None
    assert record1.forward_stats is stats1 and record1.forward_stats == snapshot1
    assert projector.last_execution is record2 and record2.phase == "forward_succeeded"
    assert projector.last_execution_stats is stats2
    assert projector.last_execution_stats == snapshot2


def test_native_packed_backprojection_prefetch_marks_the_reserved_slot(monkeypatch):
    projector, _, _ = _projector(backend="numba", views=3, view_chunk_size=1,
                                 volume_chunk_shape=(1, 1), schedule="spatial")
    samples = torch.tensor([[2.], [3.], [5.]])
    mark_upload = pipeline._HostSlot.mark_upload
    events = []

    def observe(slot, event):
        _slot_phase(slot, "reserved")
        mark_upload(slot, event)
        _slot_phase(slot, "upload_pending")
        assert slot.event is event and slot.drain is None
        events.append(event)

    monkeypatch.setattr(pipeline._HostSlot, "mark_upload", observe)
    output = projector.backproject(samples)
    torch.testing.assert_close(output, _value(10 * CHORD, dtype=torch.float32), rtol=2e-5, atol=2e-6)
    record = _forward_record(projector, 1, "backproject")
    assert record.forward_stats["kernel_launches"] == 3
    # The first view uploads three frames and one ray separately. Each
    # prefetched view submits the four operands in a single reserved slot.
    assert len(events) == 4 + 2
    assert all(event.query() for event in events)


def test_interleaved_native_surface_calls_keep_snapshot_download_bytes_per_execution():
    device = torch.device("cuda", torch.cuda.current_device())
    local = threading.local()
    offsets = torch.tensor([[0., 0., 0.]], dtype=torch.float64)
    gpu_offsets = offsets.to(device)
    gpu_prepared, cpu_finished = threading.Event(), threading.Event()

    def surface(u, v):
        local.sampled = True
        return gpu_offsets if getattr(local, "gpu", False) else offsets

    class SnapshotInput(TensorStore):
        @property
        def device(self):
            if local.pause and local.sampled:
                # The planner queries the store after taking the surface snapshot.
                local.pause = False
                gpu_prepared.set()
                assert cpu_finished.wait(WAIT_SECONDS), "CPU-offset call did not finish"
            return super().device

    projector, _, _ = _projector(backend="numba", devices=[device], detector_surface=surface,
                                 volume_chunk_shape=(1, 1), view_chunk_size=1, schedule="views")

    def run(gpu, *, pause=False):
        local.gpu, local.pause, local.sampled = gpu, pause, False
        source = SnapshotInput(_value(2 if gpu else 5, dtype=torch.float32))
        sink = TensorStore(torch.empty_like(source.tensor))
        projector.project_into(source, sink)
        return sink.tensor, projector.last_execution_stats["d2h_bytes"]

    expected_gpu = run(True)
    expected_cpu = run(False)
    assert expected_gpu[1] - expected_cpu[1] == gpu_offsets.numel() * gpu_offsets.element_size()
    seen = {}

    def run_cpu():
        try:
            assert gpu_prepared.wait(WAIT_SECONDS), "GPU-offset snapshot did not complete"
            seen["cpu"] = run(False)
        finally:
            cpu_finished.set()

    def run_gpu():
        seen["gpu"] = run(True, pause=True)

    _run_workers(run_gpu, run_cpu)
    for name, (output, byte_count) in (("cpu", expected_cpu), ("gpu", expected_gpu)):
        assert torch.equal(seen[name][0], output)
        assert seen[name][1] == byte_count
