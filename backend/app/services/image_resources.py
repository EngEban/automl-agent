"""CPU/GPU resource detection and selection for image training (Phase 5).

Policy:

- ``auto`` picks CUDA when it is actually available and allowed by
  settings, otherwise CPU.
- Explicit ``cuda`` on a worker without CUDA (or with CUDA disabled by
  settings) falls back to CPU *with the reason recorded* in the run
  metadata/event -- a safe fallback, never a silent substitution and
  never a hard failure for a missing GPU.
- Batch size is memory-aware: an activation-memory estimate per sample
  (architecture factor x image area) is fitted into the configured
  memory budget (CPU) or a fraction of free CUDA memory (GPU).  The
  effective batch never exceeds the requested batch or the training
  set size, and never drops below 1.
- CPU thread counts are capped from settings so one training run
  cannot monopolize the worker.
- Monitoring snapshots (process RSS, load average, CUDA allocation
  when present) are plain dicts safe to store in run events/metadata.

The torch module is injectable so CUDA logic is unit-testable on
CPU-only machines with a fake; no live-CUDA claim is made from that.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any

try:
    # Unix-only stdlib module; absent on Windows, where the desktop
    # sidecar runs.  A top-level hard import here crashed the whole
    # backend on Windows because routes import image_tasks, which
    # imports this module.
    import resource
except ImportError:  # pragma: no cover - exercised on Windows
    resource = None  # type: ignore[assignment]

from app.config.settings import settings

# Rough activation bytes per input pixel per sample during training
# (forward activations + gradients), by architecture family.  Deliberately
# conservative; this is a guardrail, not a profiler.
_ACTIVATION_BYTES_PER_PIXEL = {
    "resnet18": 220,
    "mobilenet_v3_small": 140,
    "efficientnet_b0": 260,
}
_DEFAULT_ACTIVATION_BYTES_PER_PIXEL = 220
# Fixed overhead: weights + optimizer state + workspace.
_FIXED_OVERHEAD_BYTES = 256 * 1024 * 1024


@dataclass
class DeviceInfo:
    requested: str
    selected: str
    cuda_available: bool
    cuda_device_count: int = 0
    cuda_device_name: str | None = None
    cuda_total_memory_bytes: int | None = None
    cuda_free_memory_bytes: int | None = None
    cpu_count: int = 1
    torch_version: str | None = None
    fallback_reason: str | None = None
    cpu_threads: int | None = None
    effective_batch_size: int | None = None
    requested_batch_size: int | None = None
    memory_budget_bytes: int | None = None
    estimated_bytes_per_sample: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "selected": self.selected,
            "cuda_available": self.cuda_available,
            "cuda_device_count": self.cuda_device_count,
            "cuda_device_name": self.cuda_device_name,
            "cuda_total_memory_bytes": self.cuda_total_memory_bytes,
            "cuda_free_memory_bytes": self.cuda_free_memory_bytes,
            "cpu_count": self.cpu_count,
            "torch_version": self.torch_version,
            "fallback_reason": self.fallback_reason,
            "cpu_threads": self.cpu_threads,
            "effective_batch_size": self.effective_batch_size,
            "requested_batch_size": self.requested_batch_size,
            "memory_budget_bytes": self.memory_budget_bytes,
            "estimated_bytes_per_sample": self.estimated_bytes_per_sample,
        }


def _load_torch(torch_module: Any | None) -> Any | None:
    if torch_module is not None:
        return torch_module
    try:
        import torch

        return torch
    except ImportError:
        return None


def detect_cuda(torch_module: Any | None = None) -> dict[str, Any]:
    """Probe CUDA without assuming it exists; never raises."""
    torch = _load_torch(torch_module)
    info: dict[str, Any] = {
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_device_name": None,
        "cuda_total_memory_bytes": None,
        "cuda_free_memory_bytes": None,
        "torch_version": getattr(torch, "__version__", None) if torch else None,
    }
    if torch is None:
        return info
    try:
        if not torch.cuda.is_available():
            return info
        info["cuda_available"] = True
        info["cuda_device_count"] = int(torch.cuda.device_count())
        if info["cuda_device_count"] > 0:
            info["cuda_device_name"] = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            info["cuda_total_memory_bytes"] = int(props.total_memory)
            try:
                free, _total = torch.cuda.mem_get_info(0)
                info["cuda_free_memory_bytes"] = int(free)
            except Exception:
                info["cuda_free_memory_bytes"] = None
    except Exception:
        # A broken CUDA probe must not break CPU training.
        info["cuda_available"] = False
    return info


def select_device(
    requested: str,
    *,
    allow_cuda: bool | None = None,
    torch_module: Any | None = None,
) -> DeviceInfo:
    """Resolve ``auto``/``cpu``/``cuda`` to a concrete device + provenance."""
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unknown device request {requested!r}.")
    allow = settings.IMAGE_TRAIN_ALLOW_CUDA if allow_cuda is None else allow_cuda
    cuda = detect_cuda(torch_module)
    info = DeviceInfo(
        requested=requested,
        selected="cpu",
        cuda_available=bool(cuda["cuda_available"]),
        cuda_device_count=int(cuda["cuda_device_count"]),
        cuda_device_name=cuda["cuda_device_name"],
        cuda_total_memory_bytes=cuda["cuda_total_memory_bytes"],
        cuda_free_memory_bytes=cuda["cuda_free_memory_bytes"],
        cpu_count=os.cpu_count() or 1,
        torch_version=cuda["torch_version"],
    )
    if requested == "cpu":
        return info
    if cuda["cuda_available"] and allow:
        info.selected = "cuda"
        return info
    if requested == "cuda":
        info.fallback_reason = (
            "CUDA was requested but is disabled by server settings; "
            "fell back to CPU."
            if cuda["cuda_available"] and not allow
            else "CUDA was requested but is not available on this worker; "
            "fell back to CPU."
        )
    return info


def estimate_bytes_per_sample(architecture: str, image_size: int) -> int:
    factor = _ACTIVATION_BYTES_PER_PIXEL.get(
        architecture, _DEFAULT_ACTIVATION_BYTES_PER_PIXEL
    )
    return factor * image_size * image_size


def memory_aware_batch_size(
    *,
    requested_batch_size: int,
    architecture: str,
    image_size: int,
    device_info: DeviceInfo,
    train_set_size: int | None = None,
    memory_budget_mb: int | None = None,
    cuda_memory_fraction: float | None = None,
) -> int:
    """Fit the requested batch into the memory budget; record the math."""
    if requested_batch_size < 1:
        raise ValueError("requested_batch_size must be positive.")
    per_sample = estimate_bytes_per_sample(architecture, image_size)
    if device_info.selected == "cuda" and device_info.cuda_free_memory_bytes:
        fraction = (
            settings.IMAGE_TRAIN_CUDA_MEMORY_FRACTION
            if cuda_memory_fraction is None
            else cuda_memory_fraction
        )
        budget = int(device_info.cuda_free_memory_bytes * fraction)
    else:
        budget_mb = (
            settings.IMAGE_TRAIN_MEMORY_BUDGET_MB
            if memory_budget_mb is None
            else memory_budget_mb
        )
        budget = int(budget_mb) * 1024 * 1024
    usable = max(per_sample, budget - _FIXED_OVERHEAD_BYTES)
    fitted = max(1, usable // per_sample)
    effective = min(requested_batch_size, fitted)
    if train_set_size is not None and train_set_size > 0:
        effective = min(effective, train_set_size)
    effective = max(1, effective)
    device_info.requested_batch_size = requested_batch_size
    device_info.effective_batch_size = effective
    device_info.memory_budget_bytes = budget
    device_info.estimated_bytes_per_sample = per_sample
    return effective


def apply_cpu_thread_limits(
    device_info: DeviceInfo,
    *,
    max_threads: int | None = None,
    torch_module: Any | None = None,
) -> int:
    """Cap torch CPU threads; returns the applied count."""
    cap = settings.IMAGE_TRAIN_MAX_CPU_THREADS if max_threads is None else max_threads
    threads = max(1, min(cap, device_info.cpu_count or 1))
    torch = _load_torch(torch_module)
    if torch is not None:
        try:
            torch.set_num_threads(threads)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(max(1, min(2, threads)))
        except Exception:
            # Interop threads can only be set once per process.
            pass
    device_info.cpu_threads = threads
    return threads


def _windows_peak_working_set_bytes() -> int | None:
    """Peak working set via WinAPI; ``None`` when unavailable.

    Monitoring must never break training, so every failure mode
    (missing DLL, API error) degrades to ``None``.
    """
    try:
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        psapi = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCountersEx),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return None
        peak = int(counters.PeakWorkingSetSize)
        return peak if peak > 0 else None
    except Exception:
        return None


def _process_max_rss_bytes() -> int | None:
    """Peak RSS of this process in bytes, or ``None`` if unknown."""
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # ru_maxrss is KiB on Linux, bytes on macOS.
        factor = 1 if sys.platform == "darwin" else 1024
        return int(usage.ru_maxrss) * factor
    if sys.platform == "win32":
        return _windows_peak_working_set_bytes()
    return None


def resource_snapshot(torch_module: Any | None = None) -> dict[str, Any]:
    """Cheap monitoring snapshot safe for run events/metadata."""
    snapshot: dict[str, Any] = {
        "process_max_rss_bytes": _process_max_rss_bytes(),
        "cpu_count": os.cpu_count() or 1,
    }
    try:
        snapshot["load_average_1m"] = round(os.getloadavg()[0], 3)
    except (OSError, AttributeError):
        snapshot["load_average_1m"] = None
    torch = _load_torch(torch_module)
    if torch is not None:
        try:
            if torch.cuda.is_available():
                snapshot["cuda_allocated_bytes"] = int(
                    torch.cuda.memory_allocated(0)
                )
                snapshot["cuda_reserved_bytes"] = int(
                    torch.cuda.memory_reserved(0)
                )
        except Exception:
            pass
    return snapshot


def plan_training_resources(
    *,
    requested_device: str,
    architecture: str,
    image_size: int,
    requested_batch_size: int,
    train_set_size: int | None = None,
    torch_module: Any | None = None,
) -> DeviceInfo:
    """One-call device + batch + thread planning for a training run."""
    info = select_device(requested_device, torch_module=torch_module)
    memory_aware_batch_size(
        requested_batch_size=requested_batch_size,
        architecture=architecture,
        image_size=image_size,
        device_info=info,
        train_set_size=train_set_size,
    )
    apply_cpu_thread_limits(info, torch_module=torch_module)
    return info
