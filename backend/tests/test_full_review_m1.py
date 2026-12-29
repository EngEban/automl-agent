"""BATCH M1 regression tests: backend mediums BE-7/8/9/10/12/19/24/25/26/27/28."""
from __future__ import annotations

import io
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.config.settings import Settings, settings, validate_security_settings


class FakeRedis:
    """Sorted-set fake for the sliding-window Lua contract."""

    def __init__(self):
        self.buckets: dict[str, list[float]] = {}

    def eval(self, _script, _numkeys, key, now, window, limit, member):
        bucket = [t for t in self.buckets.get(key, []) if t > now - window]
        if len(bucket) >= limit:
            self.buckets[key] = bucket
            return [0, max(1, int(bucket[0] + window - now) + 1)]
        if member:  # empty member = peek, do not record
            bucket.append(now)
        self.buckets[key] = bucket
        return [1, 0]

    def delete(self, key):
        self.buckets.pop(key, None)
        return 1


# --- BE-8: X-Forwarded-For parsed from the right by trusted-hop count ---

def test_xff_spoofed_prefix_ignored_with_one_trusted_hop(monkeypatch):
    from app.services.rate_limit import trusted_client_ip

    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.0/8")
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 1)
    # Client sent "1.1.1.1"; the trusted proxy appended the real peer.
    assert trusted_client_ip("10.0.0.5", "1.1.1.1, 203.0.113.7") == "203.0.113.7"
    assert trusted_client_ip("10.0.0.5", "203.0.113.7") == "203.0.113.7"
    # Untrusted peer: header ignored entirely.
    assert trusted_client_ip("9.9.9.9", "203.0.113.7") == "9.9.9.9"


def test_xff_two_trusted_hops_and_zero_hops(monkeypatch):
    from app.services.rate_limit import trusted_client_ip

    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.0/8")
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 2)
    # spoof, real-client (appended by proxy1), proxy1 (appended by proxy2)
    assert (
        trusted_client_ip("10.0.0.6", "1.1.1.1, 203.0.113.7, 10.0.0.5")
        == "203.0.113.7"
    )
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 0)
    assert trusted_client_ip("10.0.0.6", "203.0.113.7") == "10.0.0.6"
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 1)
    # Garbage in the trusted position falls back to the peer.
    assert trusted_client_ip("10.0.0.6", "1.1.1.1, not-an-ip") == "10.0.0.6"


# --- BE-7: user-only bucket for authenticated expensive actions ---

def test_authenticated_expensive_bucket_survives_ip_rotation(monkeypatch):
    from app.services.rate_limit import check_rate_limit_detailed

    monkeypatch.setattr(settings, "RATE_LIMIT_EXPENSIVE_PER_MINUTE", 2)
    redis = FakeRedis()
    for ip in ("1.2.3.4", "5.6.7.8"):
        allowed, _ = check_rate_limit_detailed(
            path="/api/runs/standard", method="POST",
            client_id=f"ip:{ip}|user:user-1", client=redis,
        )
        assert allowed
    allowed, retry = check_rate_limit_detailed(
        path="/api/runs/standard", method="POST",
        client_id="ip:9.10.11.12|user:user-1", client=redis,
    )
    assert not allowed and retry >= 1
    # A different user behind the same NAT IP has its own bucket.
    allowed, _ = check_rate_limit_detailed(
        path="/api/runs/standard", method="POST",
        client_id="ip:1.2.3.4|user:user-2", client=redis,
    )
    assert allowed


def test_login_failure_bucket_is_per_account_not_per_ip(monkeypatch):
    from app.services.rate_limit import (
        clear_login_failures,
        login_failure_status,
        record_login_failure,
    )

    monkeypatch.setattr(settings, "RATE_LIMIT_LOGIN_FAILURE_LIMIT", 3)
    redis = FakeRedis()
    for _ in range(3):
        assert login_failure_status("Victim@Example.com", client=redis)[0]
        record_login_failure("victim@example.com", client=redis)
    allowed, retry = login_failure_status("victim@example.com", client=redis)
    assert not allowed and retry >= 1
    # Other accounts unaffected; the stored key must not leak the email.
    assert login_failure_status("other@example.com", client=redis)[0]
    assert all("victim" not in key for key in redis.buckets)
    clear_login_failures("victim@example.com", client=redis)
    assert login_failure_status("victim@example.com", client=redis)[0]


# --- BE-9/BE-10: expensive GETs + default mutation classification ---

@pytest.mark.parametrize(
    "path,method,category",
    [
        ("/api/artifacts/{id}/report", "GET", "expensive"),
        ("/api/artifacts/{id}/report-html", "GET", "expensive"),
        ("/api/artifacts/{id}/notebook", "GET", "expensive"),
        ("/api/artifacts/{id}/runs/{id}/notebook/export", "GET", "expensive"),
        ("/api/artifacts/{id}/dataset", "GET", "expensive"),
        ("/api/artifacts/{id}/cleaned-dataset", "GET", "expensive"),
        ("/api/artifacts/{id}/artifact/{id}/download", "GET", "expensive"),
        ("/api/auth/account/export", "GET", "expensive"),
        ("/api/auth/account/export/archive", "GET", "expensive"),
        ("/api/models/{id}/download", "GET", "expensive"),
        ("/api/sessions/{id}/image-export", "GET", "expensive"),
        ("/api/sessions/{id}/image-preview", "GET", "expensive"),
        ("/api/visualizations/{id}", "GET", "expensive"),
        ("/api/visualizations/{id}/clustering", "GET", "expensive"),
        ("/api/analysis/download/report/{id}", "GET", "expensive"),
        # Mutations named in BE-10
        ("/api/auth/account/profile", "PATCH", "mutation"),
        ("/api/auth/push-subscription", "POST", "mutation"),
        ("/api/settings/ai-providers/profiles", "POST", "mutation"),
        ("/api/settings/ai-providers/profiles/{id}", "PATCH", "mutation"),
        ("/api/settings/ai-providers/profiles/{id}", "DELETE", "mutation"),
        ("/api/settings/ai-providers/assignments", "PUT", "mutation"),
        ("/api/models/{id}/promote", "POST", "mutation"),
        ("/api/models/{id}/archive", "POST", "mutation"),
        ("/api/sessions/{id}/archive", "POST", "mutation"),
        ("/api/runs/targetless", "POST", "expensive"),
        ("/api/auth/login", "POST", "auth"),
        ("/api/health/", "GET", None),
        ("/api/auth/me", "GET", None),
    ],
)
def test_route_classification_table(path, method, category):
    from app.services.rate_limit import classify_path, limit_for_path

    assert classify_path(path, method) == category
    assert (limit_for_path(path, method) is not None) == (category is not None)


def test_every_mutating_route_is_classified():
    """Route inventory: a new mutating route must not slip in unclassified."""
    from app.main import app
    from app.services.rate_limit import classify_path

    unclassified = []
    seen = set()
    # OpenAPI paths are the resolved route inventory (app.routes may
    # hold lazy included-router placeholders).
    for path, operations in app.openapi()["paths"].items():
        for method in operations:
            verb = method.upper()
            if verb not in {"POST", "PUT", "PATCH", "DELETE"}:
                continue
            key = (verb, path)
            if key in seen:
                continue
            seen.add(key)
            if classify_path(path, verb) is None:
                unclassified.append(key)
    assert seen, "route inventory must not be empty"
    assert unclassified == []


# --- BE-28: pooled Redis client + bounded local buckets ---

def test_state_client_is_pooled_and_reused(monkeypatch):
    from app.services import rate_limit

    monkeypatch.setattr(settings, "REDIS_STATE_URL", "redis://localhost:6479/2")
    first = rate_limit._state_client()
    assert rate_limit._state_client() is first
    assert first.connection_pool.max_connections >= 4
    monkeypatch.setattr(settings, "REDIS_STATE_URL", "redis://localhost:6479/3")
    assert rate_limit._state_client() is not first


def test_local_buckets_are_pruned_and_capped(monkeypatch):
    from app.services import rate_limit

    monkeypatch.setattr(settings, "RATE_LIMIT_LOCAL_MAX_BUCKETS", 5)
    rate_limit._local_buckets.clear()
    now = time.time()
    rate_limit._local_buckets["stale"] = [now - 3600]
    for index in range(20):
        rate_limit._local_sliding(f"key-{index}", 10, now)
    assert "stale" not in rate_limit._local_buckets
    assert len(rate_limit._local_buckets) <= 5
    rate_limit._local_buckets.clear()


# --- BE-12: URL download total deadline + throughput floor ---

def _download_with_fake_clock(monkeypatch, chunks, advance_per_chunk, **settings_over):
    import httpx

    from app.core import data_loader

    clock = {"now": 1000.0}

    class TrickleStream(httpx.SyncByteStream):
        def __iter__(self):
            for chunk in chunks:
                clock["now"] += advance_per_chunk
                yield chunk

    def handler(request):
        return httpx.Response(200, stream=TrickleStream())

    monkeypatch.setattr(
        data_loader, "_validate_remote_url", lambda url: "93.184.216.34"
    )
    for name, value in settings_over.items():
        monkeypatch.setattr(settings, name, value)
    content = io.BytesIO()
    return data_loader.download_url_to_temp(
        "https://example.com/data.csv",
        content,
        transport=httpx.MockTransport(handler),
        clock=lambda: clock["now"],
    )


def test_url_download_total_deadline_aborts_trickle(monkeypatch):
    from app.core.data_loader import DataSourceTimeout

    with pytest.raises(DataSourceTimeout):
        _download_with_fake_clock(
            monkeypatch,
            [b"x" * 1024] * 50,
            advance_per_chunk=10.0,  # 500s total, each read well under 60s
            URL_DOWNLOAD_TOTAL_TIMEOUT_SECONDS=120,
            URL_DOWNLOAD_MIN_THROUGHPUT_BPS=1,
            URL_DOWNLOAD_THROUGHPUT_GRACE_SECONDS=10_000,
        )


def test_url_download_throughput_floor_aborts_slow_drip(monkeypatch):
    from app.core.data_loader import DataSourceTimeout

    with pytest.raises(DataSourceTimeout):
        _download_with_fake_clock(
            monkeypatch,
            [b"x"] * 50,  # 1 byte per fake second
            advance_per_chunk=1.0,
            URL_DOWNLOAD_TOTAL_TIMEOUT_SECONDS=100_000,
            URL_DOWNLOAD_MIN_THROUGHPUT_BPS=1024,
            URL_DOWNLOAD_THROUGHPUT_GRACE_SECONDS=5,
        )


def test_url_download_fast_transfer_still_succeeds(monkeypatch):
    result = _download_with_fake_clock(
        monkeypatch,
        [b"a,b\n1,2\n"],
        advance_per_chunk=0.1,
        URL_DOWNLOAD_TOTAL_TIMEOUT_SECONDS=120,
        URL_DOWNLOAD_MIN_THROUGHPUT_BPS=1024,
        URL_DOWNLOAD_THROUGHPUT_GRACE_SECONDS=5,
    )
    assert result == "https://example.com/data.csv"


# --- BE-19: refresh-response ciphertext expiry ---

def test_stored_refresh_response_expires_and_is_cleared():
    from app.api.routes.auth import _stored_refresh_response
    from app.services import auth_service

    now = datetime.now(timezone.utc)
    ciphertext = auth_service.encrypt_refresh_response(
        {"access_token": "a", "refresh_token": "r"}
    )
    fresh = SimpleNamespace(
        refresh_response_ciphertext=ciphertext,
        refresh_request_hash="h",
        refresh_response_expires_at=now + timedelta(seconds=60),
    )
    assert _stored_refresh_response(fresh, now) == {
        "access_token": "a",
        "refresh_token": "r",
    }
    stale = SimpleNamespace(
        refresh_response_ciphertext=ciphertext,
        refresh_request_hash="h",
        refresh_response_expires_at=now - timedelta(seconds=1),
    )
    assert _stored_refresh_response(stale, now) is None
    assert stale.refresh_response_ciphertext is None
    assert stale.refresh_request_hash is None
    # Legacy row: ciphertext without an expiry is treated as expired.
    legacy = SimpleNamespace(
        refresh_response_ciphertext=ciphertext,
        refresh_request_hash="h",
        refresh_response_expires_at=None,
    )
    assert _stored_refresh_response(legacy, now) is None
    assert legacy.refresh_response_ciphertext is None


def test_maintenance_clears_expired_refresh_ciphertext():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db.base import Base
    from app.db.models import RefreshSession, User
    from app.services.maintenance import _prune_expired_auth_state

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    user = User(email="m1@example.com", hashed_password="x", is_active=True)
    db.add(user)
    db.commit()
    now = datetime.now(timezone.utc)
    row = RefreshSession(
        user_id=str(user.id),
        current_jti_hash="a" * 64,
        refresh_request_hash="b" * 64,
        refresh_response_ciphertext="ciphertext",
        refresh_response_expires_at=now - timedelta(seconds=5),
        expires_at=now + timedelta(days=7),
    )
    db.add(row)
    db.commit()
    counts = _prune_expired_auth_state(db, now)
    db.refresh(row)
    assert row.refresh_response_ciphertext is None
    assert row.refresh_request_hash is None
    assert counts["refresh_response_ciphertexts"] == 1
    db.close()


# --- BE-24: SQLite pragmas ---

def test_sqlite_pragmas_and_foreign_key_cascade(tmp_path):
    from sqlalchemy import text

    from app.db.session import build_engine

    engine = build_engine(f"sqlite:///{tmp_path / 'm1.db'}")
    with engine.begin() as conn:
        assert conn.scalar(text("PRAGMA foreign_keys")) == 1
        assert conn.scalar(text("PRAGMA journal_mode")).lower() == "wal"
        assert conn.scalar(text("PRAGMA busy_timeout")) >= 1000
        conn.execute(text("CREATE TABLE parent (id INTEGER PRIMARY KEY)"))
        conn.execute(text(
            "CREATE TABLE child (id INTEGER PRIMARY KEY, "
            "parent_id INTEGER REFERENCES parent(id) ON DELETE CASCADE)"
        ))
        conn.execute(text("INSERT INTO parent VALUES (1)"))
        conn.execute(text("INSERT INTO child VALUES (1, 1)"))
        conn.execute(text("DELETE FROM parent WHERE id = 1"))
        assert conn.scalar(text("SELECT COUNT(*) FROM child")) == 0
    engine.dispose()


def test_sqlite_memory_db_skips_wal():
    from sqlalchemy import text

    from app.db.session import build_engine

    engine = build_engine("sqlite://")
    with engine.connect() as conn:
        assert conn.scalar(text("PRAGMA foreign_keys")) == 1
        assert conn.scalar(text("PRAGMA journal_mode")).lower() != "wal"
    engine.dispose()


# --- BE-25: settings derivation + validation matrix ---

def test_storage_dir_derives_subdirs_unless_explicit(tmp_path, monkeypatch):
    # conftest pins every subdir via env; explicit env must win, so
    # clear it to exercise derivation from STORAGE_DIR alone.
    for name in ("UPLOAD_DIR", "REPORT_DIR", "FIGURE_DIR", "MODEL_DIR"):
        monkeypatch.delenv(name, raising=False)
    derived = Settings(STORAGE_DIR=tmp_path / "store")
    assert derived.UPLOAD_DIR == tmp_path / "store" / "uploads"
    assert derived.REPORT_DIR == tmp_path / "store" / "reports"
    assert derived.FIGURE_DIR == tmp_path / "store" / "figures"
    assert derived.MODEL_DIR == tmp_path / "store" / "models"
    explicit = Settings(
        STORAGE_DIR=tmp_path / "store", UPLOAD_DIR=tmp_path / "elsewhere"
    )
    assert explicit.UPLOAD_DIR == tmp_path / "elsewhere"
    assert explicit.REPORT_DIR == tmp_path / "store" / "reports"


def test_registration_mode_validated_and_normalized():
    assert Settings(REGISTRATION_MODE=" Invite ").REGISTRATION_MODE == "invite"
    with pytest.raises(Exception, match="REGISTRATION_MODE"):
        Settings(REGISTRATION_MODE="sometimes")


def _remote_settings(tmp_path, **overrides):
    from cryptography.fernet import Fernet

    values = {
        "ENVIRONMENT": "production",
        "REGISTRATION_MODE": "closed",
        "SECRET_KEY": "s" * 48,
        "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": Fernet.generate_key().decode(),
        "ARTIFACT_SIGNING_KEY": "k" * 48,
        "DATABASE_URL": "postgresql+psycopg2://u:p@db.example.org/automl",
        "APP_BASE_URL": "https://api.example.org",
        "FRONTEND_URL": "https://app.example.org",
        "CORS_ORIGINS": ["https://app.example.org"],
        "RESEND_API_KEY": "re_test",
        "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": Fernet.generate_key().decode(),
        "JWT_ACCESS_KEY": "1" * 48,
        "JWT_REFRESH_KEY": "2" * 48,
        "JWT_EMAIL_KEY": "3" * 48,
        "CELERY_BROKER_URL": "rediss://:pw@redis.example.org:6379/0",
        "CELERY_RESULT_BACKEND": "rediss://:pw@redis.example.org:6379/1",
        "REDIS_STATE_URL": "rediss://:pw@redis.example.org:6379/2",
        "STORAGE_DIR": tmp_path / "store",
    }
    values.update(overrides)
    return Settings(**values)


def test_remote_requires_https_app_and_frontend_urls(tmp_path):
    validate_security_settings(_remote_settings(tmp_path))
    with pytest.raises(RuntimeError, match="FRONTEND_URL"):
        validate_security_settings(
            _remote_settings(tmp_path, FRONTEND_URL="http://app.example.org")
        )
    with pytest.raises(RuntimeError, match="APP_BASE_URL"):
        validate_security_settings(
            _remote_settings(tmp_path, APP_BASE_URL="http://api.example.org")
        )


def test_samesite_none_requires_secure_cookie(tmp_path):
    with pytest.raises(RuntimeError, match="SameSite=None"):
        validate_security_settings(
            _remote_settings(
                tmp_path,
                AUTH_COOKIE_SAMESITE="none",
                AUTH_COOKIE_SECURE=False,
            )
        )
    # Remote default Secure=true satisfies SameSite=None.
    validate_security_settings(
        _remote_settings(tmp_path, AUTH_COOKIE_SAMESITE="none")
    )
    # Locally, SameSite=None without explicit Secure is also refused.
    local = Settings(
        ENVIRONMENT="development",
        APP_BASE_URL="http://localhost:8100",
        FRONTEND_URL="http://localhost:3000",
        CORS_ORIGINS=["http://localhost:3000"],
        AUTH_COOKIE_SAMESITE="none",
        STORAGE_DIR=tmp_path / "store",
    )
    with pytest.raises(RuntimeError, match="SameSite=None"):
        validate_security_settings(local)


# --- BE-26: authoritative quota check forces fresh usage under lock ---

def test_finish_create_forces_fresh_storage_usage(monkeypatch):
    import pandas as pd
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db.base import Base
    from app.db.models import User
    from app.services import session_service

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    user = User(email="quota@example.com", hashed_password="x", is_active=True)
    db.add(user)
    db.commit()

    calls = {}

    def fake_usage(_db, _user_id, *, force=False):
        calls["force"] = force
        return settings.MAX_STORAGE_BYTES_PER_USER  # full

    monkeypatch.setattr(session_service, "user_storage_usage_bytes", fake_usage)
    with pytest.raises(session_service.DatasetQuotaExceeded):
        session_service._finish_create(
            db,
            user_id=str(user.id),
            name="m1",
            source_type="upload",
            source_path="",
            df=pd.DataFrame({"a": [1]}),
            target_column=None,
            notes=None,
            original_filename="m1.csv",
        )
    assert calls["force"] is True
    db.close()


# --- BE-27: Celery worker recycling per profile ---

def test_celery_worker_recycling_config():
    from app.worker.worker import celery_app, worker_recycling_config

    training = worker_recycling_config("training")
    light = worker_recycling_config("light")
    assert 0 < training["worker_max_tasks_per_child"] < light[
        "worker_max_tasks_per_child"
    ]
    assert training["worker_max_memory_per_child"] > light[
        "worker_max_memory_per_child"
    ] > 0
    # The live app conf carries the configured profile's values.
    assert celery_app.conf.worker_max_tasks_per_child is not None
    assert celery_app.conf.worker_max_memory_per_child is not None
