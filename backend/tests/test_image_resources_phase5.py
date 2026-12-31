"""Phase 5: CPU/GPU detection, device selection, memory-aware batching.

CUDA paths are exercised logically with a fake torch module; this
machine has no GPU and no live-CUDA claim is made.
"""
from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import pytest

from app.services import image_resources
from app.services.image_resources import (
    DeviceInfo,
    apply_cpu_thread_limits,
    detect_cuda,
    estimate_bytes_per_sample,
    memory_aware_batch_size,
    plan_training_resources,
    resource_snapshot,
    select_device,
)


class _FakeCuda:
    def __init__(self, available=True, free=8 * 1024**3, total=16 * 1024**3):
        self._available = available
        self._free = free
        self._total = total

    def is_available(self):
        return self._available

    def device_count(self):
        return 1 if self._available else 0

    def get_device_name(self, _index):
        return "Fake GPU 9000"

    def get_device_properties(self, _index):
        return SimpleNamespace(total_memory=self._total)

    def mem_get_info(self, _index):
        return self._free, self._total

    def memory_allocated(self, _index):
        return 12345

    def memory_reserved(self, _index):
        return 23456


def _fake_torch(available=True, **kwargs):
    return SimpleNamespace(
        __version__="2.7.1+cu128",
        cuda=_FakeCuda(available=available, **kwargs),
        set_num_threads=lambda _n: None,
        set_num_interop_threads=lambda _n: None,
    )


def test_cpu_only_machine_detects_no_cuda():
    info = detect_cuda()
    assert info["cuda_available"] is False
    assert info["cuda_device_count"] == 0
    selected = select_device("auto")
    assert selected.selected == "cpu"
    assert selected.fallback_reason is None
    assert selected.cpu_count >= 1


def test_explicit_cuda_falls_back_to_cpu_with_reason():
    selected = select_device("cuda", torch_module=_fake_torch(available=False))
    assert selected.selected == "cpu"
    assert "not available" in (selected.fallback_reason or "")


def test_cuda_selected_when_available_and_allowed():
    fake = _fake_torch(available=True)
    for requested in ("auto", "cuda"):
        selected = select_device(requested, torch_module=fake)
        assert selected.selected == "cuda"
        assert selected.cuda_device_name == "Fake GPU 9000"
        assert selected.cuda_total_memory_bytes == 16 * 1024**3
        assert selected.fallback_reason is None
    disabled = select_device("cuda", allow_cuda=False, torch_module=fake)
    assert disabled.selected == "cpu"
    assert "disabled by server settings" in (disabled.fallback_reason or "")
    cpu = select_device("cpu", torch_module=fake)
    assert cpu.selected == "cpu" and cpu.fallback_reason is None
    with pytest.raises(ValueError):
        select_device("tpu", torch_module=fake)


def test_memory_aware_batch_size_cpu_budget():
    info = DeviceInfo(requested="cpu", selected="cpu", cuda_available=False)
    # Huge budget: requested batch survives.
    effective = memory_aware_batch_size(
        requested_batch_size=32,
        architecture="resnet18",
        image_size=224,
        device_info=info,
        memory_budget_mb=65_536,
    )
    assert effective == 32
    # Tiny budget: batch shrinks but never below 1.
    effective = memory_aware_batch_size(
        requested_batch_size=32,
        architecture="resnet18",
        image_size=384,
        device_info=info,
        memory_budget_mb=300,
    )
    assert 1 <= effective < 32
    assert info.effective_batch_size == effective
    assert info.estimated_bytes_per_sample == estimate_bytes_per_sample(
        "resnet18", 384
    )
    # Larger images => smaller or equal fitted batch.
    small = memory_aware_batch_size(
        requested_batch_size=64, architecture="efficientnet_b0", image_size=64,
        device_info=DeviceInfo(requested="cpu", selected="cpu", cuda_available=False),
        memory_budget_mb=1024,
    )
    large = memory_aware_batch_size(
        requested_batch_size=64, architecture="efficientnet_b0", image_size=384,
        device_info=DeviceInfo(requested="cpu", selected="cpu", cuda_available=False),
        memory_budget_mb=1024,
    )
    assert large <= small
    # Never exceeds the training set.
    capped = memory_aware_batch_size(
        requested_batch_size=64, architecture="mobilenet_v3_small", image_size=32,
        device_info=DeviceInfo(requested="cpu", selected="cpu", cuda_available=False),
        train_set_size=10,
    )
    assert capped == 10


def test_memory_aware_batch_size_uses_cuda_free_memory():
    fake = _fake_torch(available=True, free=1 * 1024**3)
    info = select_device("cuda", torch_module=fake)
    effective = memory_aware_batch_size(
        requested_batch_size=64,
        architecture="resnet18",
        image_size=384,
        device_info=info,
        cuda_memory_fraction=0.8,
    )
    assert 1 <= effective < 64
    assert info.memory_budget_bytes == int(1 * 1024**3 * 0.8)


def test_thread_limits_and_resource_snapshot():
    info = DeviceInfo(
        requested="cpu", selected="cpu", cuda_available=False, cpu_count=16
    )
    applied = apply_cpu_thread_limits(info, max_threads=4, torch_module=_fake_torch())
    assert applied == 4
    assert info.cpu_threads == 4
    snapshot = resource_snapshot()
    assert snapshot["process_max_rss_bytes"] > 0
    assert snapshot["cpu_count"] >= 1
    fake_snapshot = resource_snapshot(torch_module=_fake_torch(available=True))
    assert fake_snapshot["cuda_allocated_bytes"] == 12345


def test_plan_training_resources_cpu_end_to_end():
    info = plan_training_resources(
        requested_device="cuda",  # no GPU here: documented CPU fallback
        architecture="mobilenet_v3_small",
        image_size=32,
        requested_batch_size=8,
        train_set_size=16,
    )
    assert info.selected == "cpu"
    assert info.fallback_reason is not None
    assert info.effective_batch_size == 8
    assert info.cpu_threads is not None and info.cpu_threads >= 1
    payload = info.as_dict()
    assert payload["requested"] == "cuda"
    assert payload["selected"] == "cpu"


def test_module_imports_without_unix_resource_module(monkeypatch):
    """Windows has no ``resource`` module; importing must not crash.

    Regression: the top-level ``import resource`` killed the Windows
    desktop sidecar at startup because API routes import
    ``image_tasks``, which imports this module.
    """
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "resource", None)
        reloaded = importlib.reload(image_resources)
        try:
            assert reloaded.resource is None
            snapshot = reloaded.resource_snapshot()
            assert snapshot["cpu_count"] >= 1
            # Unknown peak RSS degrades to None, never raises.
            assert snapshot["process_max_rss_bytes"] is None or (
                snapshot["process_max_rss_bytes"] > 0
            )
        finally:
            pass
    importlib.reload(image_resources)


def test_windows_peak_rss_fallback(monkeypatch):
    monkeypatch.setattr(image_resources, "resource", None)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        image_resources, "_windows_peak_working_set_bytes", lambda: 123_456_789
    )
    assert image_resources._process_max_rss_bytes() == 123_456_789
    snapshot = image_resources.resource_snapshot()
    assert snapshot["process_max_rss_bytes"] == 123_456_789

    monkeypatch.setattr(
        image_resources, "_windows_peak_working_set_bytes", lambda: None
    )
    assert image_resources._process_max_rss_bytes() is None
