"""Focused tests for production startup security validation."""
from __future__ import annotations

import base64
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from cryptography.fernet import Fernet

import app.main as main_module
from app.config.settings import Settings, validate_security_settings
from app.services import provider_credentials
from app.services.provider_credentials import (
    decrypt_provider_credential,
    encrypt_provider_credential,
)


VALID_SECRET = "a" * 32
VALID_ENCRYPTION_KEY = Fernet.generate_key().decode("ascii")
VALID_DATABASE_URL = "postgresql+psycopg2://automl:automl-secret@db.example.com/automl"
WRONG_LENGTH_FERNET_KEY = base64.urlsafe_b64encode(b"x" * 16).decode("ascii")


def isolated_settings(tmp_path, **overrides) -> Settings:
    values = {
        "ENVIRONMENT": "development",
        "REGISTRATION_MODE": "closed",
        "SECRET_KEY": VALID_SECRET,
        "PROVIDER_CREDENTIAL_ENCRYPTION_KEY": VALID_ENCRYPTION_KEY,
        "ARTIFACT_SIGNING_KEY": "k" * 48,
        "DATABASE_URL": VALID_DATABASE_URL,
        "APP_BASE_URL": "https://api.example.org",
        "FRONTEND_URL": "https://app.example.org",
        "CORS_ORIGINS": ["https://app.example.org"],
        # Remote deployments require mail for verification/reset (CR2-20).
        "RESEND_API_KEY": "re_test_key",
        # Phase 8 remote requirements: independent handoff key,
        # per-purpose JWT keys, authenticated TLS Redis.
        "NOTEBOOK_HANDOFF_ENCRYPTION_KEY": Fernet.generate_key().decode("ascii"),
        "JWT_ACCESS_KEY": "1" * 48,
        "JWT_REFRESH_KEY": "2" * 48,
        "JWT_EMAIL_KEY": "3" * 48,
        "CELERY_BROKER_URL": "rediss://:pw@redis.example.org:6379/0",
        "CELERY_RESULT_BACKEND": "rediss://:pw@redis.example.org:6379/1",
        "REDIS_STATE_URL": "rediss://:pw@redis.example.org:6379/2",
        "UPLOAD_DIR": tmp_path / "uploads",
        "REPORT_DIR": tmp_path / "reports",
        "FIGURE_DIR": tmp_path / "figures",
        "MODEL_DIR": tmp_path / "models",
    }
    values.update(overrides)
    return Settings(**values)


def test_development_environment_is_allowed(tmp_path) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="development",
        APP_BASE_URL="http://localhost:8100",
        FRONTEND_URL="http://localhost:3000",
        CORS_ORIGINS=["http://localhost:3000"],
        SECRET_KEY="CHANGE_ME",
        PROVIDER_CREDENTIAL_ENCRYPTION_KEY=None,
        DATABASE_URL="postgresql+psycopg2://postgres:postgres@localhost/automl",
    )

    validate_security_settings(config)


@pytest.mark.parametrize("secret", ["CHANGE_ME", "too-short"])
def test_production_rejects_default_or_weak_jwt_secret(tmp_path, secret) -> None:
    config = isolated_settings(tmp_path, ENVIRONMENT="production", SECRET_KEY=secret)

    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        validate_security_settings(config)


def test_production_rejects_missing_encryption_key(tmp_path) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        PROVIDER_CREDENTIAL_ENCRYPTION_KEY=None,
    )

    with pytest.raises(RuntimeError, match="PROVIDER_CREDENTIAL_ENCRYPTION_KEY is required"):
        validate_security_settings(config)


@pytest.mark.parametrize(
    "encryption_key",
    [
        "x" * 32,
        "not-base64-%%%",
        WRONG_LENGTH_FERNET_KEY,
    ],
    ids=["32-character-non-key", "invalid-base64", "decoded-length-not-32-bytes"],
)
def test_production_rejects_invalid_fernet_keys_without_echoing_them(
    tmp_path, encryption_key, caplog
) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        PROVIDER_CREDENTIAL_ENCRYPTION_KEY=encryption_key,
    )

    with pytest.raises(RuntimeError, match="valid Fernet key") as error:
        validate_security_settings(config)

    assert encryption_key not in str(error.value)
    assert encryption_key not in caplog.text


def test_development_allows_missing_key_but_rejects_a_configured_invalid_key(tmp_path) -> None:
    missing = isolated_settings(
        tmp_path,
        ENVIRONMENT="development",
        APP_BASE_URL="http://localhost:8100",
        FRONTEND_URL="http://localhost:3000",
        CORS_ORIGINS=["http://localhost:3000"],
        PROVIDER_CREDENTIAL_ENCRYPTION_KEY=None,
    )
    validate_security_settings(missing)

    invalid_key = "x" * 32
    configured = isolated_settings(
        tmp_path,
        ENVIRONMENT="development",
        APP_BASE_URL="http://localhost:8100",
        FRONTEND_URL="http://localhost:3000",
        CORS_ORIGINS=["http://localhost:3000"],
        PROVIDER_CREDENTIAL_ENCRYPTION_KEY=invalid_key,
    )
    with pytest.raises(RuntimeError, match="valid Fernet key") as error:
        validate_security_settings(configured)
    assert invalid_key not in str(error.value)


def test_production_rejects_default_database_credentials(tmp_path) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        DATABASE_URL="postgresql+psycopg2://postgres:postgres@localhost/automl",
    )

    with pytest.raises(RuntimeError, match="Default DB password"):
        validate_security_settings(config)


def test_production_accepts_valid_security_configuration(tmp_path) -> None:
    config = isolated_settings(tmp_path, ENVIRONMENT="production")

    validate_security_settings(config)


def test_valid_startup_key_encrypts_and_decrypts_provider_credentials(tmp_path, monkeypatch) -> None:
    key = Fernet.generate_key().decode("ascii")
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        PROVIDER_CREDENTIAL_ENCRYPTION_KEY=key,
    )
    validate_security_settings(config)
    monkeypatch.setattr(provider_credentials.settings, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY", key)

    ciphertext, version = encrypt_provider_credential("fixture-provider-secret")

    assert ciphertext.startswith("enc:v1:")
    assert version == "v1"
    assert decrypt_provider_credential(ciphertext, version) == "fixture-provider-secret"


def test_development_application_startup_creates_storage_directories(tmp_path, monkeypatch) -> None:
    config = isolated_settings(tmp_path, ENVIRONMENT="development", APP_BASE_URL="http://localhost:8100", FRONTEND_URL="http://localhost:3000", CORS_ORIGINS=["http://localhost:3000"])
    monkeypatch.setattr(main_module, "settings", config)

    with TestClient(main_module.app):
        pass

    for directory in (config.UPLOAD_DIR, config.REPORT_DIR, config.FIGURE_DIR, config.MODEL_DIR):
        assert directory.is_dir()


def test_production_application_startup_rejects_invalid_configuration(tmp_path, monkeypatch) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        SECRET_KEY="CHANGE_ME",
    )
    monkeypatch.setattr(main_module, "settings", config)

    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        with TestClient(main_module.app):
            pass


def test_security_validation_runs_exactly_once_during_application_startup(tmp_path, monkeypatch) -> None:
    config = isolated_settings(tmp_path, ENVIRONMENT="development")
    validator = Mock()
    ensure_dirs = Mock()
    monkeypatch.setattr(main_module, "settings", config)
    monkeypatch.setattr(main_module, "validate_security_settings", validator)

    def fake_ensure_dirs(_config) -> None:
        ensure_dirs()

    monkeypatch.setattr(Settings, "ensure_dirs", fake_ensure_dirs)

    with TestClient(main_module.app):
        pass

    validator.assert_called_once_with(config)
    ensure_dirs.assert_called_once_with()


@pytest.mark.parametrize("environment", ["production", "prod", "staging", "beta", ""])
def test_remote_like_environments_reject_example_secret(tmp_path, environment) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT=environment,
        SECRET_KEY="CHANGE_ME_IN_PRODUCTION_USE_A_STRONG_32_CHAR_SECRET",
    )
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        validate_security_settings(config)


def test_remote_public_url_rejects_placeholder_even_in_development(tmp_path) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="development",
        APP_BASE_URL="https://api.example.org",
        FRONTEND_URL="https://app.example.org",
        CORS_ORIGINS=["https://app.example.org"],
        SECRET_KEY="CHANGE_ME_IN_PRODUCTION_USE_A_STRONG_32_CHAR_SECRET",
    )
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        validate_security_settings(config)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"ALGORITHM": "none"}, "ALGORITHM"),
        ({"ALGORITHM": "RS256"}, "ALGORITHM"),
        ({"CORS_ORIGINS": ["*"]}, "CORS_ORIGINS"),
        ({"CORS_ORIGINS": ["http://app.example.org"]}, "CORS_ORIGINS"),
        ({"AUTH_COOKIE_SECURE": False}, "AUTH_COOKIE_SECURE"),
        ({"AUTH_COOKIE_SAMESITE": "sometimes"}, "AUTH_COOKIE_SAMESITE"),
        ({"REFRESH_RESPONSE_ENCRYPTION_KEY": "short"}, "REFRESH_RESPONSE_ENCRYPTION_KEY"),
    ],
)
def test_remote_deployment_rejects_insecure_settings(tmp_path, overrides, match) -> None:
    values = {
        "ENVIRONMENT": "staging",
        "APP_BASE_URL": "https://api.example.org",
        "FRONTEND_URL": "https://app.example.org",
        "CORS_ORIGINS": ["https://app.example.org"],
    }
    values.update(overrides)
    # Some values (AUTH_COOKIE_SAMESITE, BE-25) are now rejected at
    # Settings construction; the rest at validate_security_settings.
    with pytest.raises((RuntimeError, ValueError), match=match):
        config = isolated_settings(tmp_path, **values)
        validate_security_settings(config)


def test_remote_deployment_accepts_hardened_settings(tmp_path) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="staging",
        APP_BASE_URL="https://api.example.org",
        FRONTEND_URL="https://app.example.org",
        CORS_ORIGINS=["https://app.example.org"],
        AUTH_COOKIE_SECURE=True,
        AUTH_COOKIE_SAMESITE="lax",
        REFRESH_RESPONSE_ENCRYPTION_KEY="r" * 48,
    )
    validate_security_settings(config)
