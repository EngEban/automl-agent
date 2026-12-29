"""Gate 7: readiness checks & heavy operations.

/ready must stay lightweight and responsive: dependency checks run
concurrently with a bounded timeout, results are cached briefly with
single-flight coalescing so probe storms cannot amplify into DB/Redis
load, and the storage check proves writability of every root, not
just existence of the primary one.

PR #45 resolution note: the audit line (BE-M3) already implements
the bounded/concurrent/cached/coalesced readiness probe, on a small
dedicated executor with a stuck-thread guard and Redis socket
timeouts, so those tests assert that implementation. The Gate 7
storage-writability strengthening lands on top of it unchanged.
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


def _reset_readiness_state() -> None:
    main_module._readiness_state.update(
        {"task": None, "cached_at": 0.0, "cached": None, "pending": []}
    )


def test_readiness_probe_is_bounded_and_coalesced(monkeypatch) -> None:
    calls = {"count": 0}

    def slow_ping() -> bool:
        calls["count"] += 1
        time.sleep(0.6)
        return True

    monkeypatch.setattr(main_module, "_readiness_redis_ping", slow_ping)
    monkeypatch.setattr(main_module, "_READINESS_CHECK_TIMEOUT_SECONDS", 0.15)
    _reset_readiness_state()
    try:
        async def probe_storm():
            started = time.monotonic()
            results = await asyncio.gather(
                *(main_module.readiness() for _ in range(10))
            )
            return results, time.monotonic() - started

        results, elapsed = asyncio.run(probe_storm())
        # One shared probe, bounded by the check timeout rather than
        # the hung dependency; the slow check reports not-ready.
        assert calls["count"] == 1
        assert elapsed < 0.55
        assert all(r.status_code == 503 for r in results)
    finally:
        _reset_readiness_state()


def test_readiness_uses_dedicated_bounded_executor() -> None:
    # Probes must not orphan threads in the shared default pool that
    # serves sync route handlers (BE-M3).
    assert main_module._READINESS_EXECUTOR._max_workers == 3
    assert 0 < main_module._READINESS_CHECK_TIMEOUT_SECONDS <= 5
    assert 0 < main_module._READINESS_CACHE_SECONDS <= 5


def test_readiness_cache_serves_within_ttl(monkeypatch) -> None:
    calls = {"count": 0}

    async def fake_probe() -> dict[str, bool]:
        calls["count"] += 1
        return {"database": True, "redis": True, "storage": True}

    monkeypatch.setattr(main_module, "_run_readiness_probe", fake_probe)
    _reset_readiness_state()
    try:
        first = asyncio.run(main_module.readiness())
        second = asyncio.run(main_module.readiness())
        assert first.status_code == 200 and second.status_code == 200
        # Within the TTL the later probe is served from cache.
        assert calls["count"] == 1
    finally:
        _reset_readiness_state()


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
