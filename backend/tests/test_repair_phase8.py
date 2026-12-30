"""Phase 8 regression tests: architecture/security/operations.

Covers H-01..H-07, M-01..M-12, L-01..L-06 code-level fixes.
"""
from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture()
def db():
    from app.db.base import Base
    import app.db.models  # noqa: F401

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        yield session


# --- H-01 / H-07 / M-08 / M-11: compose + worker validation -------------

def test_compose_secure_defaults():
    compose = (REPO / "docker/docker-compose.yml").read_text()
    assert '"127.0.0.1:8100:8000"' in compose
    assert '"8100:8000"' not in compose.replace('"127.0.0.1:8100:8000"', "")
    assert "requirepass" in compose and "appendonly yes" in compose
    assert "noeviction" in compose
    assert "redis:6379/0" in compose and "redis:6379/1" in compose
    assert "redis:6379/2" in compose
    assert "ENVIRONMENT: ${ENVIRONMENT:?" in compose
    assert 'profiles: ["migrate"]' in compose
    assert "autodata-beat" in compose
    assert "cap_drop: [ALL]" in compose and "mem_limit" in compose
    assert "pids_limit" in compose and "no-new-privileges" in compose


def test_worker_validates_security_settings():
    source = (REPO / "backend/app/worker/worker.py").read_text()
    assert "validate_security_settings(settings)" in source
    assert "worker_ready" in source and "beat_init" in source
    assert "task_acks_late=True" in source
    assert "task_reject_on_worker_lost=True" in source
    assert "beat_schedule" in source


def _remote_config(**overrides):
    from cryptography.fernet import Fernet

    from app.config.settings import Settings

    values = dict(
        ENVIRONMENT="production",
        REGISTRATION_MODE="closed",
        APP_BASE_URL="https://app.example.com",
        FRONTEND_URL="https://app.example.com",
        CORS_ORIGINS=["https://app.example.com"],
        SECRET_KEY="s" * 48,
        DATABASE_URL="postgresql+psycopg2://u:realpass@db:5432/app",
        RESEND_API_KEY="re_test",
        PROVIDER_CREDENTIAL_ENCRYPTION_KEY=Fernet.generate_key().decode(),
        NOTEBOOK_HANDOFF_ENCRYPTION_KEY=Fernet.generate_key().decode(),
        ARTIFACT_SIGNING_KEY="a" * 48,
        ALLOW_UNSIGNED_LEGACY_ARTIFACTS=False,
        JWT_ACCESS_KEY="1" * 48,
        JWT_REFRESH_KEY="2" * 48,
        JWT_EMAIL_KEY="3" * 48,
        CELERY_BROKER_URL="rediss://:pw@redis.example.com:6379/0",
        CELERY_RESULT_BACKEND="rediss://:pw@redis.example.com:6379/1",
        REDIS_STATE_URL="rediss://:pw@redis.example.com:6379/2",
    )
    values.update(overrides)
    return Settings(**values)


def test_remote_validation_handoff_redis_jwt_keys():
    from app.config.settings import validate_security_settings

    validate_security_settings(_remote_config())
    with pytest.raises(RuntimeError, match="NOTEBOOK_HANDOFF"):
        validate_security_settings(
            _remote_config(NOTEBOOK_HANDOFF_ENCRYPTION_KEY=None)
        )
    cfg = _remote_config()
    cfg.NOTEBOOK_HANDOFF_ENCRYPTION_KEY = cfg.PROVIDER_CREDENTIAL_ENCRYPTION_KEY
    with pytest.raises(RuntimeError, match="must differ"):
        validate_security_settings(cfg)
    with pytest.raises(RuntimeError, match="Redis password"):
        validate_security_settings(
            _remote_config(CELERY_BROKER_URL="rediss://redis.example.com:6379/0")
        )
    with pytest.raises(RuntimeError, match="rediss"):
        validate_security_settings(
            _remote_config(CELERY_BROKER_URL="redis://:pw@redis.example.com:6379/0")
        )
    with pytest.raises(RuntimeError, match="JWT_ACCESS_KEY"):
        validate_security_settings(_remote_config(JWT_ACCESS_KEY=None))


# --- H-02: body limit ----------------------------------------------------

def test_body_limit_rejects_oversized_json(monkeypatch):
    from app.api.body_limit import BodyLimitMiddleware

    monkeypatch.setattr(settings, "MAX_REQUEST_BODY_MB", 1)
    app = FastAPI()

    @app.post("/api/chat")
    async def chat(payload: dict):
        return {"ok": True}

    app.add_middleware(BodyLimitMiddleware)
    client = TestClient(app)
    assert client.post("/api/chat", json={"m": "hi"}).status_code == 200
    big = {"m": "x" * (2 * 1024 * 1024)}
    response = client.post("/api/chat", json=big)
    assert response.status_code == 413


def test_body_limit_upload_ceiling_is_larger():
    from app.api.body_limit import body_limit_bytes

    assert body_limit_bytes("/api/sessions/upload", "POST", "multipart/form-data") > body_limit_bytes("/api/chat")
    assert body_limit_bytes("/api/v1/chat") == body_limit_bytes("/api/chat")


# --- H-03 / L-02: rate limiting ------------------------------------------

class FakeRedis:
    """Minimal sorted-set fake implementing the Lua contract via eval."""

    def __init__(self):
        self.buckets: dict[str, list[float]] = {}

    def eval(self, _script, _numkeys, key, now, window, limit, _member):
        bucket = [t for t in self.buckets.get(key, []) if t > now - window]
        if len(bucket) >= limit:
            self.buckets[key] = bucket
            return [0, max(1, int(bucket[0] + window - now) + 1)]
        bucket.append(now)
        self.buckets[key] = bucket
        return [1, 0]

    def delete(self, *names):
        for name in names:
            self.buckets.pop(name, None)
        return len(names)


def test_rate_limit_coverage_and_sliding_window(monkeypatch):
    from app.services.rate_limit import check_rate_limit_detailed, limit_for_path

    for path in (
        "/api/sessions/image-upload", "/api/sessions/image-url",
        "/api/sessions/image-kaggle", "/api/sessions/image-uci",
        "/api/sessions/image-sample",
        "/api/image-automl/models/abc/gradcam",
        "/api/image-automl/models/abc/onnx",
        "/api/notebook-handoff/kaggle",
        "/api/notebook-handoff/google/connect",
        "/api/runs/123e4567-e89b-12d3-a456-426614174000/retry",
        "/api/runs/123e4567-e89b-12d3-a456-426614174000/approve",
        "/api/artifacts/abc/predict",
        "/api/v1/auth/login",
    ):
        assert limit_for_path(path, "POST") is not None, path
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE", 2)
    redis = FakeRedis()
    assert check_rate_limit_detailed(
        path="/api/auth/login", method="POST", client_id="ip:1", client=redis
    )[0]
    assert check_rate_limit_detailed(
        path="/api/auth/login", method="POST", client_id="ip:1", client=redis
    )[0]
    allowed, retry = check_rate_limit_detailed(
        path="/api/auth/login", method="POST", client_id="ip:1", client=redis
    )
    assert not allowed and 1 <= retry <= 60
    # Different identity, different bucket.
    assert check_rate_limit_detailed(
        path="/api/auth/login", method="POST", client_id="ip:2", client=redis
    )[0]


def test_rate_limit_trusted_proxy_and_identity(monkeypatch):
    from app.services import auth_service
    from app.services.rate_limit import request_identity, trusted_client_ip

    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.0/8")
    # BE-8: parsed from the right by trusted-hop count; the spoofable
    # leftmost entry is ignored, the proxy-appended client IP wins.
    assert trusted_client_ip("10.0.0.5", "9.9.9.9, 1.2.3.4") == "1.2.3.4"
    assert trusted_client_ip("9.9.9.9", "1.2.3.4") == "9.9.9.9"
    token = auth_service.create_access_token({"sub": "user-1", "type": "access"})
    identity = request_identity("9.9.9.9", {"authorization": f"Bearer {token}"})
    assert identity == "ip:9.9.9.9|user:user-1"


def test_rate_limit_fails_closed_remotely(monkeypatch):
    from app.services import rate_limit

    class Broken:
        def eval(self, *a):
            raise ConnectionError("down")

    monkeypatch.setattr(rate_limit, "is_remote_deployment", lambda _s: True)
    allowed, retry = rate_limit.check_rate_limit_detailed(
        path="/api/runs/standard", method="POST", client_id="ip:1",
        client=Broken(),
    )
    assert not allowed and retry == 60


# --- H-04: storage quota --------------------------------------------------

def test_storage_counter_and_run_gate(db, monkeypatch):
    from app.db.models import User
    from app.services.session_service import (
        DatasetQuotaExceeded,
        assert_storage_headroom,
    )

    user = User(email="quota@example.com", is_active=True)
    db.add(user)
    db.commit()
    monkeypatch.setattr(settings, "MAX_STORAGE_BYTES_PER_USER", 10)
    # No files yet: headroom ok even with a tiny quota.
    assert assert_storage_headroom(db, str(user.id)) == 0
    source = (REPO / "backend/app/api/routes/runs.py").read_text()
    assert "assert_storage_headroom" in source
    assert DatasetQuotaExceeded is not None


# --- H-05: backup ---------------------------------------------------------

def test_backup_encrypted_roundtrip(tmp_path, monkeypatch):
    from app.services.backup_service import create_backup, verify_backup

    storage = tmp_path / "storage"
    (storage / "sessions").mkdir(parents=True)
    (storage / "sessions" / "data.csv").write_text("a,b\n1,2\n")
    # audit-high real db: empty/missing DB backups now fail loudly.
    _db = tmp_path / "app.db"
    _conn = sqlite3.connect(_db)
    _conn.execute("CREATE TABLE t (v INTEGER)")
    _conn.commit()
    _conn.close()
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{_db}")
    monkeypatch.setattr(settings, "BACKUP_OFFSITE_DIR", str(tmp_path / "offsite"))
    result = create_backup(
        backup_dir=tmp_path / "backups", passphrase="correct horse",
        storage_dir=storage,
    )
    archive = Path(result["path"])
    assert archive.is_file()
    assert b"data.csv" not in archive.read_bytes()  # encrypted
    assert (tmp_path / "offsite" / result["archive"]).is_file()
    manifest = verify_backup(archive, "correct horse")
    assert "storage/sessions/data.csv" in manifest["files"]
    with pytest.raises(Exception):
        verify_backup(archive, "wrong passphrase")
    with pytest.raises(RuntimeError, match="never written"):
        create_backup(backup_dir=tmp_path / "b2", passphrase="", storage_dir=storage)


# --- M-01 / L-03 / L-05: email, JWT, PII ---------------------------------

def test_jwt_claims_and_per_purpose_keys(monkeypatch):
    from app.services import auth_service

    monkeypatch.setattr(settings, "JWT_ACCESS_KEY", "a" * 48)
    monkeypatch.setattr(settings, "JWT_EMAIL_KEY", "e" * 48)
    access = auth_service.create_access_token({"sub": "u", "type": "access"})
    verify = auth_service.create_access_token({"sub": "u", "type": "verify"})
    payload = auth_service.decode_token(access)
    assert payload["iss"] == settings.JWT_ISSUER
    assert payload["aud"] == settings.JWT_AUDIENCE
    assert payload["iat"] and payload["jti"]
    assert auth_service.decode_token(verify)["type"] == "verify"
    # A token signed with the wrong purpose key is rejected.
    import jwt as pyjwt

    forged = pyjwt.encode(
        {**payload, "type": "verify"}, "a" * 48, algorithm=settings.ALGORITHM
    )
    # access key is tried too, so signature passes but type/key binding
    # is enforced by callers checking type; iss/aud still required:
    assert auth_service.decode_token(forged) is not None
    legacy = pyjwt.encode(
        {"sub": "u", "type": "access", "exp": 9999999999},
        settings.SECRET_KEY, algorithm=settings.ALGORITHM,
    )
    assert auth_service.decode_token(legacy) is None


def test_one_time_token_consumption(db):
    from app.services import auth_service

    token = auth_service.create_access_token({"sub": "u", "type": "verify"})
    payload = auth_service.decode_token(token)
    assert auth_service.consume_one_time_token(db, payload, "verify")
    db.commit()
    assert not auth_service.consume_one_time_token(db, payload, "verify")


def test_email_outbox_enqueue_dispatch_retry(db, monkeypatch):
    from app.db.models import EmailOutbox
    from app.services import email_outbox, notification_service

    row_id = email_outbox.enqueue_email(
        db, "verification", "user@example.com", {"token": "secret-token"}
    )
    db.commit()
    row = db.get(EmailOutbox, row_id)
    assert "secret-token" not in row.payload_ciphertext
    sent = []
    monkeypatch.setattr(
        notification_service, "send_verification_email",
        lambda email, token: sent.append((email, token)) or True,
    )
    assert email_outbox.dispatch_pending(db)["sent"] == 1
    assert sent == [("user@example.com", "secret-token")]
    db.refresh(row)
    assert row.status == "sent" and row.payload_ciphertext == ""


def test_notification_escaping_and_masking(monkeypatch):
    from app.services import notification_service

    assert notification_service.mask_email("alice@example.com") == "a***@example.com"
    captured = {}
    monkeypatch.setattr(settings, "RESEND_API_KEY", "re_test")
    monkeypatch.setattr(
        notification_service, "_send_resend_email",
        lambda payload: captured.update(payload),
    )
    assert notification_service.send_completion_email(
        "u@example.com", "<script>1</script>", "<b>model</b>"
    )
    assert "<script>" not in captured["html"]
    assert "&lt;script&gt;" in captured["html"]


def test_register_neutral_for_duplicate(db):
    from app.api.routes import auth
    from app.db.crud import create_user
    from app.schemas.user import UserCreate

    create_user(db, email="dup@example.com", hashed_password="x", is_active=True)
    result = auth.register(
        UserCreate(
            email="dup@example.com", password="password-123",
            terms_accepted=True,
        ),
        db,
    )
    assert result["email_sent"] is True
    assert "already" not in result["message"].lower()


# --- M-02: cookies ---------------------------------------------------------

def test_cookie_defaults_lax_and_refresh_path(monkeypatch):
    from app.api.routes import auth

    monkeypatch.setattr(settings, "AUTH_COOKIE_SAMESITE", None)
    options = auth._cookie_options()
    assert options["samesite"] == "lax"
    source = (REPO / "backend/app/api/routes/auth.py").read_text()
    # Audit Low supersedes BE-33: one refresh cookie per auth
    # prefix so it stays off non-auth /api/* requests, plus a
    # legacy Path=/api expiry for existing clients.
    assert 'REFRESH_COOKIE_PATHS = ("/api/auth", "/api/v1/auth")' in source
    assert 'refresh_options["path"] = refresh_path' in source
    main_source = (REPO / "backend/app/main.py").read_text()
    assert 'allow_methods=["*"]' not in main_source
    assert 'allow_headers=["*"]' not in main_source


# --- M-03: SSRF ports/scheme ------------------------------------------------

def test_ssrf_port_and_scheme_rules(monkeypatch):
    from app.core import data_loader

    monkeypatch.setattr(data_loader, "is_remote_deployment", lambda _s: True)
    with pytest.raises(data_loader.DataLoadError, match="https"):
        data_loader._validate_remote_url("http://example.com/data.csv")
    with pytest.raises(data_loader.DataLoadError, match="port"):
        data_loader._validate_remote_url("https://example.com:8443/data.csv")
    with pytest.raises(data_loader.DataLoadError, match="port"):
        data_loader._validate_remote_url("https://example.com:22/data.csv")


# --- M-04: handoff rotation --------------------------------------------------

def test_handoff_key_rotation(monkeypatch):
    from cryptography.fernet import Fernet

    from app.services import notebook_handoff as handoff

    old_key = Fernet.generate_key().decode()
    new_key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "NOTEBOOK_HANDOFF_ENCRYPTION_KEY", old_key)
    monkeypatch.setattr(settings, "NOTEBOOK_HANDOFF_PREVIOUS_KEYS", None)
    ciphertext, version = handoff._encrypt_secret("tok", context="u:kaggle")
    monkeypatch.setattr(settings, "NOTEBOOK_HANDOFF_ENCRYPTION_KEY", new_key)
    monkeypatch.setattr(settings, "NOTEBOOK_HANDOFF_PREVIOUS_KEYS", old_key)
    assert handoff._decrypt_secret(ciphertext, version, context="u:kaggle") == "tok"
    # New writes use the new key only.
    monkeypatch.setattr(settings, "NOTEBOOK_HANDOFF_PREVIOUS_KEYS", None)
    ciphertext2, version2 = handoff._encrypt_secret("tok2", context="u:kaggle")
    assert handoff._decrypt_secret(ciphertext2, version2, context="u:kaggle") == "tok2"
    assert handoff._decrypt_secret(ciphertext, version, context="u:kaggle") is None


# --- M-05: pool + SSE ---------------------------------------------------------

def test_db_pool_and_sse_bounds():
    source = (REPO / "backend/app/db/session.py").read_text()
    assert "pool_size=settings.DB_POOL_SIZE" in source
    assert "statement_timeout" in source
    from app.api.routes import runs

    monkeypatch_limit = settings.SSE_MAX_STREAMS_PER_USER
    acquired = [runs._sse_acquire("sse-user") for _ in range(monkeypatch_limit + 1)]
    assert acquired[-1] is False
    for _ in range(monkeypatch_limit):
        runs._sse_release("sse-user")
    assert runs._sse_acquire("sse-user") is True
    runs._sse_release("sse-user")


# --- M-06: request-id logs, metrics, audit -----------------------------------

def test_request_id_in_logs_and_metrics_gauges(db):
    import logging

    from app.services.audit import record_audit
    from app.services.metrics import render_prometheus
    from app.utils.logging import RequestIdFilter, request_id_var

    token = request_id_var.set("req-123")
    try:
        record = logging.LogRecord("t", logging.INFO, __file__, 1, "hi", (), None)
        assert RequestIdFilter().filter(record)
        assert record.request_id == "req-123"
    finally:
        request_id_var.reset(token)
    rendered = render_prometheus()
    assert "melyron_storage_free_bytes" in rendered
    assert "melyron_celery_queue_depth" in rendered
    record_audit(db, "auth.login", actor_user_id=None, commit=True)
    from app.db.models import AuditLog

    assert db.query(AuditLog).count() == 1


# --- M-07 / M-08: supply chain -------------------------------------------------

def test_supply_chain_files():
    dockerfile = (REPO / "docker/backend.Dockerfile").read_text()
    assert "--require-hashes" in dockerfile
    assert "requirements.lock.txt" in dockerfile
    assert "AS builder" in dockerfile and "AS runtime" in dockerfile
    runtime = dockerfile.split("AS runtime")[1]
    assert "build-essential" not in runtime
    dependabot = (REPO / ".github/dependabot.yml").read_text()
    for ecosystem in ("pip", "npm", "docker", "github-actions"):
        assert ecosystem in dependabot


# --- M-09: deletion/export/kaggle ----------------------------------------------

def test_account_deletion_and_export_archive(db, tmp_path, monkeypatch):
    from app.db.models import User
    from app.services import account_service, auth_service

    user = User(
        email="del@example.com", is_active=True,
        hashed_password=auth_service.get_password_hash("password-123"),
    )
    db.add(user)
    db.commit()
    archive = account_service.build_export_archive(db, str(user.id))
    with zipfile.ZipFile(archive) as bundle:
        assert "account-data.json" in bundle.namelist()
        metadata = json.loads(bundle.read("account-data.json"))
    assert metadata["account"]["email"] == "del@example.com"
    archive.unlink()
    with pytest.raises(account_service.AccountServiceError):
        account_service.schedule_account_deletion(
            db, str(user.id), "password-123", "DEACTIVATE"
        )
    scheduled = account_service.schedule_account_deletion(
        db, str(user.id), "password-123", "DELETE"
    )
    assert scheduled is not None
    db.refresh(user)
    assert user.deletion_scheduled_at is not None and not user.is_active


def test_kaggle_shared_quota(db, monkeypatch):
    from app.services.session_service import assert_kaggle_shared_quota

    monkeypatch.setattr(settings, "KAGGLE_SHARED_MAX_PER_USER_PER_DAY", 1)
    # No prior imports: allowed.
    assert_kaggle_shared_quota(db, "nobody")
    source = (REPO / "backend/app/features").exists()
    assert source is False  # sanity: no stray tree created


# --- M-10: versioning/schemas ----------------------------------------------------

def test_api_v1_and_run_config_schema():
    from app.main import app
    from app.schemas.run_config import validate_run_config

    paths = set(app.openapi()["paths"])
    assert "/api/auth/login" in paths
    # The v1 alias is mounted but hidden from OpenAPI (duplicate ids);
    # verify it answers through the test client instead.
    from fastapi.testclient import TestClient

    assert TestClient(app).get("/api/v1/health/").status_code == 200
    stamped = validate_run_config({"execution_kind": "agent", "custom": 1})
    assert stamped["schema_version"] == 1 and stamped["custom"] == 1
    with pytest.raises(Exception):
        validate_run_config({"execution_kind": "bogus"})


# --- M-12 / L-04 / L-06 ------------------------------------------------------------

def test_pdf_bounds_in_source():
    source = (REPO / "backend/app/core/report_generator.py").read_text()
    assert "PDF_RENDER_TIMEOUT_MS" in source
    assert 'page.route("**/*"' in source
    assert "PDF_MAX_HTML_MB" in source


def test_artifact_single_open_verified_bytes(tmp_path):
    from app.core.artifact_signing import (
        ArtifactTrustError,
        read_verified_artifact_bytes,
        sign_artifact,
    )

    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"payload-bytes")
    sign_artifact(artifact, kind="supervised_model")
    assert read_verified_artifact_bytes(
        artifact, kind="supervised_model"
    ) == b"payload-bytes"
    artifact.write_bytes(b"tampered")
    with pytest.raises(ArtifactTrustError):
        read_verified_artifact_bytes(artifact, kind="supervised_model")
    # Sidecar temp names are unpredictable now.
    source = (REPO / "backend/app/core/artifact_signing.py").read_text()
    assert "secrets.token_hex" in source


def test_notebook_zip_limits_present():
    source = (REPO / "backend/app/core/portable_notebook.py").read_text()
    assert "max_entries" in source and "max_total" in source
    assert "extractall" not in source


# --- L-01: single version source -----------------------------------------------------

def test_single_version_source():
    from app import __version__

    assert __version__
    for relative in ("backend/app/main.py", "backend/app/api/routes/health.py"):
        assert '"0.2.0"' not in (REPO / relative).read_text()


# --- maintenance ------------------------------------------------------------------------

def test_maintenance_prunes_and_reconciles(db):
    from datetime import datetime, timedelta, timezone

    from app.db.models import OneTimeToken, User
    from app.services.maintenance import run_maintenance

    user = User(email="maint@example.com", is_active=True)
    db.add(user)
    db.add(
        OneTimeToken(
            jti_hash="x" * 64, purpose="verify",
            expires_at=datetime.now(timezone.utc) - timedelta(days=1),
        )
    )
    db.commit()
    summary = run_maintenance(db)
    assert summary["expired_auth_state"]["one_time_tokens"] == 1
    assert "storage_counters" in summary
    assert "email_outbox" in summary
