"""Adversarial-audit backend Mediums BE-M1..M10 regression tests.

M7 (backup hash-tar race) was already fixed by the INF-H3 staging
work and is covered by test_audit_high_backup.py; it is not repeated
here.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.config.settings import settings


class FakeRedis:
    """Sorted-set fake for the sliding-window Lua contract."""

    def __init__(self):
        self.buckets: dict[str, list[tuple[float, str]]] = {}

    def eval(self, _script, _numkeys, key, now, window, limit, member):
        bucket = [
            (t, m) for t, m in self.buckets.get(key, []) if t > now - window
        ]
        if len(bucket) >= limit:
            self.buckets[key] = bucket
            return [0, max(1, int(bucket[0][0] + window - now) + 1)]
        if member:
            bucket.append((now, member))
        self.buckets[key] = bucket
        return [1, 0]

    def delete(self, key):
        self.buckets.pop(key, None)
        return 1

    def zrem(self, key, member):
        bucket = self.buckets.get(key, [])
        self.buckets[key] = [(t, m) for t, m in bucket if m != member]
        return 1


# --- BE-M1: atomic login reservation -------------------------------------

def test_login_reservations_cap_parallel_batch(monkeypatch):
    from app.services.rate_limit import (
        login_failure_status,
        release_login_attempt,
        reserve_login_attempt,
    )

    monkeypatch.setattr(settings, "RATE_LIMIT_LOGIN_FAILURE_LIMIT", 3)
    redis = FakeRedis()
    tokens = []
    for _ in range(3):
        allowed, _retry, token = reserve_login_attempt(
            "victim@example.com", client=redis
        )
        assert allowed and token
        tokens.append(token)
    # The 4th parallel attempt is rejected before any bcrypt work,
    # even though none of the first three has "failed" yet.
    allowed, retry, token = reserve_login_attempt(
        "victim@example.com", client=redis
    )
    assert not allowed and retry >= 1 and token is None
    # Releasing one (correct password, deactivated/unverified) frees
    # exactly one slot.
    release_login_attempt("victim@example.com", tokens[0], client=redis)
    allowed, _retry, _token = reserve_login_attempt(
        "victim@example.com", client=redis
    )
    assert allowed
    assert not login_failure_status("victim@example.com", client=redis)[0]


def test_login_reservation_local_fallback(monkeypatch):
    from app.services import rate_limit

    monkeypatch.setattr(settings, "RATE_LIMIT_LOGIN_FAILURE_LIMIT", 2)
    monkeypatch.setattr(settings, "DEPLOYMENT_MODE", "local")
    rate_limit._local_buckets.clear()
    rate_limit._local_bucket_windows.clear()
    rate_limit._local_reservations.clear()

    def broken_client():
        raise RuntimeError("redis down")

    monkeypatch.setattr(rate_limit, "_state_client", broken_client)
    first = rate_limit.reserve_login_attempt("a@example.com")
    second = rate_limit.reserve_login_attempt("a@example.com")
    third = rate_limit.reserve_login_attempt("a@example.com")
    assert first[0] and second[0] and not third[0]
    rate_limit.release_login_attempt("a@example.com", first[2])
    assert rate_limit.reserve_login_attempt("a@example.com")[0]
    rate_limit.clear_login_failures("a@example.com")


# --- BE-M2: per-kind local bucket windows ---------------------------------

def test_local_prune_uses_each_buckets_own_window():
    from app.services import rate_limit

    rate_limit._local_buckets.clear()
    rate_limit._local_bucket_windows.clear()
    rate_limit._local_reservations.clear()
    now = time.time()
    # Login-failure bucket (900s window) whose newest entry is 120s
    # old, then an unrelated 60s check triggers pruning.
    rate_limit._local_sliding("login", 15, now - 120, 900)
    rate_limit._local_sliding("auth", 10, now, 60)
    assert "login" in rate_limit._local_buckets
    # And it still expires once its own window passes.
    rate_limit._local_sliding("auth", 10, now + 1000, 60)
    assert "login" not in rate_limit._local_buckets
    rate_limit._local_buckets.clear()
    rate_limit._local_bucket_windows.clear()


# --- BE-M3: readiness bounded/coalesced -----------------------------------

def test_readiness_uses_dedicated_bounded_executor():
    from app import main

    assert main._READINESS_EXECUTOR._max_workers == 3
    assert main._READINESS_CHECK_TIMEOUT_SECONDS <= 5


def test_readiness_coalesces_and_times_out(monkeypatch):
    from app import main

    calls = {"db": 0}

    def slow_ping():
        calls["db"] += 1
        time.sleep(0.6)
        return True

    monkeypatch.setattr(main, "_readiness_redis_ping", slow_ping)
    monkeypatch.setattr(main, "_READINESS_CHECK_TIMEOUT_SECONDS", 0.15)
    main._readiness_state.update(
        {"task": None, "cached_at": 0.0, "cached": None, "pending": []}
    )

    async def run():
        started = time.monotonic()
        first, second = await asyncio.gather(
            main.readiness(), main.readiness()
        )
        return first, second, time.monotonic() - started

    first, second, elapsed = asyncio.run(run())
    # Both polls share one probe and return at the check timeout,
    # not after the hung dependency answers.
    assert calls["db"] == 1
    assert elapsed < 0.55
    assert first.status_code == 503 and second.status_code == 503
    main._readiness_state.update(
        {"task": None, "cached_at": 0.0, "cached": None, "pending": []}
    )


# --- BE-M4: Kaggle watchdog/cleanup ----------------------------------------

def _bare_connector(api):
    from app.core.connectors.kaggle import KaggleConnector

    connector = object.__new__(KaggleConnector)
    connector.api = api
    connector._download_cap_bytes = None
    connector._active_watchdog = None
    connector._assert_declared_size = lambda reference, cap: None
    return connector


def test_kaggle_watchdog_never_truncates_preexisting(tmp_path):
    from app.core.connectors.kaggle import _DestinationQuotaWatchdog

    prior = tmp_path / "prior.bin"
    prior.write_bytes(b"p" * 5000)
    new = tmp_path / "new.zip"
    new.write_bytes(b"n" * 5000)
    watchdog = _DestinationQuotaWatchdog(
        tmp_path, cap=1000, baseline=5000, preexisting={prior}
    )
    watchdog._truncate_largest()
    assert prior.stat().st_size == 5000
    assert new.stat().st_size == 1000


def test_kaggle_unexpected_error_cleans_new_files(tmp_path):
    import requests

    from app.core.connectors.kaggle import KaggleSourceUnavailable

    prior = tmp_path / "keep.txt"
    prior.write_text("keep")

    class Api:
        def dataset_download_files(self, reference, path, unzip):
            Path(path, "partial.zip").write_bytes(b"x" * 10)
            raise requests.ConnectionError("boom")

    connector = _bare_connector(Api())
    with pytest.raises(KaggleSourceUnavailable):
        connector._download_archive("owner/ds", tmp_path, cap=10_000)
    assert prior.exists()
    assert not (tmp_path / "partial.zip").exists()


def test_kaggle_stale_zip_is_not_returned(tmp_path):
    from app.core.connectors.kaggle import KaggleDownloadError

    stale = tmp_path / "old.zip"
    stale.write_bytes(b"old")

    class Api:
        def dataset_download_files(self, reference, path, unzip):
            return None  # SDK wrote nothing

    connector = _bare_connector(Api())
    with pytest.raises(KaggleDownloadError):
        connector._download_archive("owner/ds", tmp_path, cap=10_000)
    assert stale.exists()  # pre-existing file untouched


# --- BE-M5: outbox per-message claim ---------------------------------------

def test_outbox_claims_one_row_at_a_time(monkeypatch):
    from app.db.models import Base, EmailOutbox
    from app.services import email_outbox

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[EmailOutbox.__table__])
    events: list[str] = []
    real_claim = email_outbox._claim_due

    def recording_claim(db, *, limit, lease_seconds):
        events.append(f"claim:{limit}")
        return real_claim(db, limit=limit, lease_seconds=lease_seconds)

    monkeypatch.setattr(email_outbox, "_claim_due", recording_claim)
    monkeypatch.setattr(
        email_outbox,
        "_deliver_snapshot",
        lambda kind, recipient, payload: events.append("deliver") or True,
    )
    with Session(engine) as db:
        for index in range(3):
            email_outbox.enqueue_email(
                db, "verification", f"u{index}@example.com", {"token": "t"}
            )
        db.commit()
        counts = email_outbox.dispatch_pending(db, limit=50)
        rows = db.scalars(select(EmailOutbox)).all()
    assert counts == {"sent": 3, "retried": 0, "failed": 0}
    assert all(row.status == "sent" for row in rows)
    # Claim/deliver strictly alternate: no row's lease starts before
    # the previous row has been sent.
    # (plus one final claim that finds nothing due)
    assert events == ["claim:1", "deliver"] * 3 + ["claim:1"]


# --- BE-M6: body limit ------------------------------------------------------

def test_fake_bearer_does_not_raise_upload_ceiling():
    from app.api.body_limit import _has_credentials, body_limit_bytes

    assert not _has_credentials({"authorization": "Bearer forged"})
    assert not _has_credentials({"cookie": "automl_access=forged"})
    limit = body_limit_bytes(
        "/api/sessions/upload", "POST", "multipart/form-data",
        authenticated=_has_credentials({"authorization": "Bearer forged"}),
    )
    assert limit == settings.MAX_UNAUTHENTICATED_BODY_MB * 1024 * 1024

    from app.services.auth_service import create_access_token

    token = create_access_token({"sub": "user-1", "type": "access"})
    assert _has_credentials({"authorization": f"Bearer {token}"})
    refresh = create_access_token({"sub": "user-1", "type": "refresh"})
    assert not _has_credentials({"authorization": f"Bearer {refresh}"})


def test_spool_idle_timeout_rejects_slowloris(monkeypatch):
    from app.api import body_limit

    monkeypatch.setattr(body_limit, "_RECEIVE_IDLE_TIMEOUT_SECONDS", 0.05)
    statuses = []

    async def app(scope, receive, send):  # pragma: no cover - must not run
        raise AssertionError("downstream must not be called")

    async def receive():
        await asyncio.sleep(10)
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    scope = {
        "type": "http", "method": "POST", "path": "/api/sessions/upload",
        "headers": [(b"content-type", b"multipart/form-data")],
    }
    asyncio.run(body_limit.BodyLimitMiddleware(app)(scope, receive, send))
    assert statuses == [408]
    assert body_limit._SPOOL_BUDGET._active == 0
    assert body_limit._SPOOL_BUDGET._bytes == 0


def test_spool_slot_released_before_downstream_processing():
    from app.api import body_limit

    observed = {}

    async def app(scope, receive, send):
        observed["active_during_processing"] = body_limit._SPOOL_BUDGET._active
        while True:
            message = await receive()
            if not message.get("more_body"):
                break
        observed["bytes_after_replay"] = body_limit._SPOOL_BUDGET._bytes
        await send({"type": "http.response.start", "status": 200,
                    "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = [False]

    async def receive():
        if sent[0]:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent[0] = True
        return {"type": "http.request", "body": b"x" * 100,
                "more_body": False}

    async def send(message):
        pass

    scope = {
        "type": "http", "method": "POST", "path": "/api/chat",
        "headers": [(b"content-type", b"application/json")],
    }
    asyncio.run(body_limit.BodyLimitMiddleware(app)(scope, receive, send))
    assert observed["active_during_processing"] == 0
    assert observed["bytes_after_replay"] == 0


# --- BE-M8: legacy sidecars + publish failure --------------------------------

def _legacy_sidecar(path: Path, kind: str = "model") -> None:
    """Write a pre-binding sidecar (no _bound_path) with a valid MAC."""
    from app.core import artifact_signing

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata: dict = {}
    record = {
        "version": 1,
        "kind": kind,
        "metadata": metadata,
        "sha256": sha256,
        "hmac_sha256": artifact_signing._mac(path, sha256, kind, metadata),
    }
    artifact_signing.signature_path(path).write_text(json.dumps(record))


def test_legacy_unbound_sidecar_rejected_on_remote(tmp_path, monkeypatch):
    from app.core.artifact_signing import (
        ArtifactTrustError,
        read_verified_artifact_bytes,
    )

    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"payload")
    _legacy_sidecar(artifact)
    monkeypatch.setattr(settings, "DEPLOYMENT_MODE", "local")
    assert read_verified_artifact_bytes(artifact, kind="model") == b"payload"
    monkeypatch.setattr(settings, "DEPLOYMENT_MODE", "remote")
    monkeypatch.setattr(settings, "ARTIFACT_SIGNING_KEY", "k" * 40)
    # Re-sign legacy under the remote key so only binding is missing.
    _legacy_sidecar(artifact)
    with pytest.raises(ArtifactTrustError):
        read_verified_artifact_bytes(artifact, kind="model")


def test_publish_failure_restores_previous_pair(tmp_path, monkeypatch):
    import os

    from app.core import artifact_signing
    from app.core.artifact_signing import (
        publish_signed_artifact,
        read_verified_artifact_bytes,
        sign_artifact,
    )

    final = tmp_path / "cache.pkl"
    final.write_bytes(b"old-data")
    sign_artifact(final, kind="model")
    temp = tmp_path / ".tmp-new"
    temp.write_bytes(b"new-data")

    real_replace = os.replace

    def failing_replace(src, dst):
        if Path(dst) == final and Path(src) == temp:
            raise OSError("cross-device")
        return real_replace(src, dst)

    monkeypatch.setattr(artifact_signing.os, "replace", failing_replace)
    with pytest.raises(OSError):
        publish_signed_artifact(temp, final, kind="model")
    monkeypatch.undo()
    # Previous pair intact and verifiable.
    assert read_verified_artifact_bytes(final, kind="model") == b"old-data"


# --- BE-M9: external storage roots -------------------------------------------

def test_external_configured_root_downloadable(tmp_path, monkeypatch):
    from app.api.routes.artifacts import _owned_artifact_location
    from app.utils.artifact_paths import resolve_artifact_path

    storage = tmp_path / "storage"
    external_reports = tmp_path / "elsewhere" / "reports"
    external_reports.mkdir(parents=True)
    storage.mkdir()
    report = external_reports / "abc123-report.pdf"
    report.write_bytes(b"pdf")
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", external_reports)

    resolved = resolve_artifact_path(
        str(report), artifact_label="Report",
        permitted_root=settings.STORAGE_DIR,
    )
    assert resolved == report.resolve()
    assert _owned_artifact_location(
        resolved, "session-1", {"storage_id": "abc123"}
    )
    # A narrow session root is NOT widened to configured roots.
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        resolve_artifact_path(
            str(report), artifact_label="Report",
            permitted_root=storage / "sessions" / "session-1",
        )


# --- BE-M10: invite quota survives audit retention ---------------------------

def test_invite_use_rows_survive_audit_purge():
    from app.db.models import (
        AuditLog,
        Base,
        EmailOutbox,
        GoogleOAuthState,
        NotebookOAuthState,
        OneTimeToken,
        RefreshSession,
    )
    from app.services.maintenance import _prune_expired_auth_state

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[
        AuditLog.__table__, EmailOutbox.__table__,
        GoogleOAuthState.__table__, NotebookOAuthState.__table__,
        OneTimeToken.__table__, RefreshSession.__table__,
    ])
    old = datetime.now(timezone.utc) - timedelta(days=400)
    with Session(engine) as db:
        db.add(AuditLog(event="auth.invite_used", target="abc",
                        created_at=old))
        db.add(AuditLog(event="auth.register", target=None, created_at=old))
        db.commit()
        _prune_expired_auth_state(db, datetime.now(timezone.utc))
        events = db.scalars(select(AuditLog.event)).all()
    assert events == ["auth.invite_used"]


def test_invite_registration_serializes_on_sqlite_lock(monkeypatch):
    """The register route holds the invite lock for invite mode."""
    from app.api.routes import auth
    from app.schemas.user import UserCreate

    monkeypatch.setattr(settings, "REGISTRATION_MODE", "invite")
    monkeypatch.setattr(settings, "REGISTRATION_INVITE_CODES", ["code-1"])
    seen = {}

    def fake_register(payload, db):
        seen["locked"] = auth._INVITE_REGISTRATION_LOCK.locked()
        return {"ok": True}

    monkeypatch.setattr(auth, "_register", fake_register)
    payload = UserCreate(
        email="beta@example.com", password="correct horse battery",
        terms_accepted=True, invite_code="code-1",
    )
    assert auth.register(payload, db=None) == {"ok": True}
    assert seen["locked"] is True
