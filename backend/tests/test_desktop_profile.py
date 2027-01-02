"""Desktop profile + unified queue/state interface tests.

Both profiles are covered: desktop/SQLite (no Redis/Postgres) and the
unchanged web defaults (Postgres + Redis, remote guards intact).
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.config.settings import (
    Settings,
    desktop_profile_defaults,
    is_desktop_environment,
    is_remote_deployment,
    validate_security_settings,
)
from app.services import rate_limit
from app.services.run_lease import (
    finish_execution_lease,
    inspect_execution_lease,
    register_execution_lease,
    renew_execution_lease,
)
from app.services.state_store import (
    SqliteLeaseStore,
    backend_kind,
    sqlite_path_from_url,
)


def desktop_settings(tmp_path: Path, **overrides) -> Settings:
    import base64

    values = desktop_profile_defaults(tmp_path, port=54321)
    # The sidecar generates these into secrets.env before Settings is
    # imported; desktop validation refuses to boot without them.
    values.update(
        {
            "SECRET_KEY": "s" * 48,
            "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": base64.urlsafe_b64encode(
                b"P" * 32
            ).decode(),
            "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": base64.urlsafe_b64encode(
                b"N" * 32
            ).decode(),
            "ARTIFACT_SIGNING_KEY": "a" * 48,
            "REFRESH_RESPONSE_ENCRYPTION_KEY": "r" * 48,
            "MELYRON_DESKTOP_LAUNCH_SECRET": "l" * 64,
            "MELYRON_DESKTOP_INSTANCE_ID": "i" * 32,
        }
    )
    values.update(overrides)
    return Settings(**values)


def test_web_defaults_unchanged() -> None:
    # Field defaults (the test process env overrides instance values).
    fields = Settings.model_fields
    assert fields["ENVIRONMENT"].default == "development"
    assert fields["DATABASE_URL"].default.startswith("postgresql")
    assert backend_kind(fields["CELERY_BROKER_URL"].default) == "redis"
    assert backend_kind(fields["CELERY_RESULT_BACKEND"].default) == "redis"
    assert backend_kind(fields["REDIS_STATE_URL"].default) == "redis"
    assert not is_desktop_environment(Settings(ENVIRONMENT="development"))


def test_desktop_profile_is_local_sqlite(tmp_path) -> None:
    config = desktop_settings(tmp_path)
    assert is_desktop_environment(config)
    assert not is_remote_deployment(config)
    assert config.DATABASE_URL.startswith("sqlite:///")
    assert config.STORAGE_DIR == tmp_path / "storage"
    assert backend_kind(config.CELERY_BROKER_URL) == "sqlite"
    assert backend_kind(config.CELERY_RESULT_BACKEND) == "sqlite"
    assert backend_kind(config.REDIS_STATE_URL) == "sqlite"
    # Startup guard: desktop must boot without mail/Redis/Postgres,
    # with its generated per-install secrets.
    validate_security_settings(config)
    # Every Tauri webview origin must be allowed or the packaged app
    # cannot reach its own sidecar (Windows http/https, Linux tauri://).
    assert {
        "http://tauri.localhost",
        "https://tauri.localhost",
        "tauri://localhost",
    } <= set(config.CORS_ORIGINS)
    assert config.REGISTRATION_MODE == "closed"
    assert config.ENABLE_API_DOCS is False
    assert config.ENABLE_METRICS is False
    assert config.IMAGE_TRAIN_MAX_DATALOADER_WORKERS == 0


def test_desktop_with_public_urls_is_still_remote(tmp_path) -> None:
    # The local classification must not become a hardening bypass: a
    # desktop profile exposed with public URLs is remote again.
    config = desktop_settings(
        tmp_path,
        APP_BASE_URL="https://api.example.org",
        FRONTEND_URL="https://app.example.org",
        CORS_ORIGINS=["https://app.example.org"],
    )
    assert is_remote_deployment(config)
    with pytest.raises(RuntimeError):
        validate_security_settings(config)


def test_backend_kind_and_sqlite_paths(tmp_path) -> None:
    assert backend_kind("redis://localhost:6379/0") == "redis"
    assert backend_kind("rediss://example.org/0") == "redis"
    assert backend_kind("sqla+sqlite:////tmp/broker.db") == "sqlite"
    assert backend_kind("db+sqlite:////tmp/results.db") == "sqlite"
    assert backend_kind("memory://") == "memory"
    assert backend_kind("") == "other"
    assert sqlite_path_from_url(f"sqlite:///{tmp_path}/state.db") == tmp_path / "state.db"
    assert sqlite_path_from_url("sqlite:///:memory:") is None
    assert sqlite_path_from_url("redis://localhost/0") is None


def test_sqlite_lease_lifecycle(tmp_path) -> None:
    store = SqliteLeaseStore(tmp_path / "state.db")
    kw = {"lease_ms": 45_000, "retention_seconds": 3600}
    assert store.register("run1", "task1", "attempt1", **kw)
    # Same attempt re-register and competing attempt both refused.
    assert not store.register("run1", "task1", "attempt1", **kw)
    assert not store.register("run1", "task2", "attempt2", **kw)
    status = store.inspect("run1", "task1", lease_ms=45_000, retention_seconds=3600)
    assert (status.state, status.attempt_id) == ("active", "attempt1")
    # Wrong task/attempt fencing.
    assert store.inspect("run1", "other", lease_ms=45_000, retention_seconds=3600).state == "unknown"
    assert not store.renew("run1", "task1", "attempt2", **kw)
    assert store.renew("run1", "task1", "attempt1", **kw)
    assert store.finish("run1", "task1", "attempt1", retention_seconds=3600)
    status = store.inspect("run1", "task1", lease_ms=45_000, retention_seconds=3600)
    assert status.state == "finished"
    # A finished lease can be taken over by a new attempt.
    assert store.register("run1", "task2", "attempt2", **kw)
    assert store.inspect("missing", "t", lease_ms=1, retention_seconds=1).state == "missing"


def test_sqlite_lease_expiry_takeover(tmp_path) -> None:
    store = SqliteLeaseStore(tmp_path / "state.db")
    assert store.register(
        "run1", "task1", "attempt1", lease_ms=50, retention_seconds=3600
    )
    time.sleep(0.08)
    status = store.inspect("run1", "task1", lease_ms=50, retention_seconds=3600)
    assert status.state == "expired"
    assert store.register(
        "run1", "task2", "attempt2", lease_ms=50, retention_seconds=3600
    )


def test_run_lease_adapter_uses_sqlite_profile(tmp_path, monkeypatch) -> None:
    import importlib

    settings_module = importlib.import_module('app.config.settings')

    config = desktop_settings(tmp_path)
    monkeypatch.setattr(settings_module.settings, "REDIS_STATE_URL", config.REDIS_STATE_URL)
    assert register_execution_lease("run9", "task9", "attempt9")
    assert not register_execution_lease("run9", "taskX", "attemptX")
    assert renew_execution_lease("run9", "task9", "attempt9")
    status = inspect_execution_lease("run9", "task9")
    assert (status.state, status.attempt_id) == ("active", "attempt9")
    assert finish_execution_lease("run9", "task9", "attempt9")
    assert inspect_execution_lease("run9", "task9").state == "finished"


def test_rate_limit_sqlite_profile_uses_local_buckets(tmp_path, monkeypatch) -> None:
    import importlib

    settings_module = importlib.import_module('app.config.settings')

    config = desktop_settings(tmp_path)
    monkeypatch.setattr(settings_module.settings, "REDIS_STATE_URL", config.REDIS_STATE_URL)
    # If this probed Redis it would fail/timeout; local buckets enforce.
    allowed, _retry, token = rate_limit._reserve_bucket(
        "desktop-test-key", 1, 60.0
    )
    assert allowed and token
    allowed_again, retry, _ = rate_limit._reserve_bucket(
        "desktop-test-key", 1, 60.0
    )
    assert not allowed_again and retry >= 1


def test_desktop_entry_env_parity_and_secrets(tmp_path) -> None:
    import desktop_entry

    env = desktop_entry.desktop_env(tmp_path, 54321)
    defaults = desktop_profile_defaults(tmp_path, port=54321)
    for key, value in defaults.items():
        expected = (
            '["http://tauri.localhost","https://tauri.localhost",'
            '"tauri://localhost","http://127.0.0.1:54321"]'
            if key == "CORS_ORIGINS"
            else str(value).lower()
            if isinstance(value, bool)
            else str(value)
        )
        assert env[key] == expected, key

    secrets_first = desktop_entry.ensure_secrets(tmp_path)
    assert len(secrets_first["SECRET_KEY"]) >= 32
    # Fernet keys decode to 32 bytes.
    import base64

    assert len(base64.urlsafe_b64decode(secrets_first["PROVIDER_CREDENTIAL_ENCRYPTION_KEY"])) == 32
    # Second run loads the same secrets, never regenerates over data.
    assert desktop_entry.ensure_secrets(tmp_path) == secrets_first
