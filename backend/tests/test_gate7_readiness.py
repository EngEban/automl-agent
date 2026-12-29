"""Gate 7: readiness checks & heavy operations.

/ready must stay lightweight and responsive: dependency checks run
concurrently with a bounded timeout, results are cached briefly with
single-flight coalescing so probe storms cannot amplify into DB/Redis
load, and the storage check proves writability of every root, not
just existence of the primary one.
"""
from __future__ import annotations

import asyncio
import time

from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app
from app.services.storage_backend import LocalStorageBackend


def test_ready_endpoint_reports_checks() -> None:
    response = TestClient(app).get("/ready")
    assert response.status_code in (200, 503)
    body = response.json()
    assert body["status"] in ("ready", "not_ready")
    assert {"database", "redis", "storage"} <= set(body["checks"])


def test_bounded_check_times_out_slow_dependency() -> None:
    def slow() -> bool:
        time.sleep(5)
        return True

    async def measure() -> tuple[bool, float]:
        started = time.monotonic()
        result = await main_module._bounded_readiness_check(slow, timeout=0.2)
        return result, time.monotonic() - started

    # Measure inside the coroutine: asyncio.run also waits for the
    # abandoned worker thread at executor shutdown, which the live
    # server never does per-request.
    result, elapsed = asyncio.run(measure())
    assert result is False
    assert elapsed < 2.0


def test_bounded_check_passes_fast_dependency_and_swallows_errors() -> None:
    assert asyncio.run(
        main_module._bounded_readiness_check(lambda: True, timeout=1.0)
    ) is True

    def boom() -> bool:
        raise RuntimeError("dependency down")

    assert asyncio.run(
        main_module._bounded_readiness_check(boom, timeout=1.0)
    ) is False


def test_readiness_checks_run_concurrently() -> None:
    def slow() -> bool:
        time.sleep(0.6)
        return True

    checks = {"a": slow, "b": slow, "c": slow}
    started = time.monotonic()
    results = asyncio.run(
        main_module._run_readiness_checks(checks, timeout=2.0)
    )
    elapsed = time.monotonic() - started
    assert results == {"a": True, "b": True, "c": True}
    # Sequential execution would take >= 1.8s.
    assert elapsed < 1.2


def test_readiness_cache_coalesces_probe_storm(monkeypatch) -> None:
    calls = {"count": 0}

    async def fake_run() -> dict[str, bool]:
        calls["count"] += 1
        await asyncio.sleep(0.05)
        return {"database": True, "redis": True, "storage": True}

    monkeypatch.setattr(main_module, "_run_readiness_checks", fake_run)
    monkeypatch.setattr(main_module, "_readiness_cache", {"expires_at": 0.0, "checks": None})

    async def probe_storm() -> list[dict[str, bool]]:
        return await asyncio.gather(
            *(main_module._cached_readiness_checks() for _ in range(10))
        )

    results = asyncio.run(probe_storm())
    assert all(r == {"database": True, "redis": True, "storage": True} for r in results)
    assert calls["count"] == 1

    # Within the TTL a later probe is served from cache, not re-run.
    asyncio.run(main_module._cached_readiness_checks())
    assert calls["count"] == 1


def test_storage_ensure_ready_proves_writability_of_all_roots(tmp_path, monkeypatch) -> None:
    from app.services import storage_backend

    storage = tmp_path / "storage"
    for name in ("STORAGE_DIR",):
        monkeypatch.setattr(storage_backend.settings, name, storage)
    monkeypatch.setattr(storage_backend.settings, "UPLOAD_DIR", storage / "uploads")
    monkeypatch.setattr(storage_backend.settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(storage_backend.settings, "FIGURE_DIR", storage / "figures")
    monkeypatch.setattr(storage_backend.settings, "MODEL_DIR", storage / "models")

    assert LocalStorageBackend().ensure_ready() is True
    for sub in ("uploads", "reports", "figures", "models"):
        assert (storage / sub).is_dir()
    # Probe files must not be left behind.
    assert not list(storage.rglob(".ready-probe*"))


def test_storage_ensure_ready_false_when_a_root_is_blocked(tmp_path, monkeypatch) -> None:
    from app.services import storage_backend

    storage = tmp_path / "storage"
    storage.mkdir()
    blocker = storage / "reports"
    blocker.write_text("a file, not a directory", encoding="utf-8")
    monkeypatch.setattr(storage_backend.settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(storage_backend.settings, "UPLOAD_DIR", storage / "uploads")
    monkeypatch.setattr(storage_backend.settings, "REPORT_DIR", blocker)
    monkeypatch.setattr(storage_backend.settings, "FIGURE_DIR", storage / "figures")
    monkeypatch.setattr(storage_backend.settings, "MODEL_DIR", storage / "models")

    assert LocalStorageBackend().ensure_ready() is False
