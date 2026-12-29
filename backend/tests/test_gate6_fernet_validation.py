"""Gate 6: Fernet key validation & encryption safety.

Rotation/previous keys must be validated at startup exactly like the
active key: a malformed entry must fail clearly (naming its variable,
never echoing the value) instead of passing startup and breaking only
when a credential is used. A malformed active handoff key must never
silently encrypt via the per-context derived-key path.
"""
from __future__ import annotations

import pytest
from cryptography.fernet import Fernet

from app.config.settings import validate_security_settings
from app.services import notebook_handoff, provider_credentials
from tests.test_security_settings import isolated_settings

MALFORMED = "not-a-fernet-key-%%%"


def test_startup_rejects_malformed_provider_previous_key(tmp_path) -> None:
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        PROVIDER_CREDENTIAL_PREVIOUS_KEYS=MALFORMED,
    )
    with pytest.raises(RuntimeError, match="PROVIDER_CREDENTIAL_PREVIOUS_KEYS") as error:
        validate_security_settings(config)
    assert MALFORMED not in str(error.value)


def test_startup_rejects_malformed_provider_previous_key_in_list(tmp_path) -> None:
    good = Fernet.generate_key().decode("ascii")
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        PROVIDER_CREDENTIAL_PREVIOUS_KEYS=f"{good},{MALFORMED}",
    )
    with pytest.raises(RuntimeError, match="PROVIDER_CREDENTIAL_PREVIOUS_KEYS"):
        validate_security_settings(config)


def test_startup_accepts_valid_provider_previous_keys(tmp_path) -> None:
    keys = ",".join(Fernet.generate_key().decode("ascii") for _ in range(2))
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        PROVIDER_CREDENTIAL_PREVIOUS_KEYS=keys,
    )
    validate_security_settings(config)


def test_startup_rejects_malformed_handoff_rotation_entry(tmp_path) -> None:
    good = Fernet.generate_key().decode("ascii")
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        NOTEBOOK_HANDOFF_ENCRYPTION_KEY=f"{good},{MALFORMED}",
    )
    with pytest.raises(RuntimeError, match="NOTEBOOK_HANDOFF_ENCRYPTION_KEY") as error:
        validate_security_settings(config)
    assert MALFORMED not in str(error.value)


def test_startup_accepts_valid_handoff_rotation_list(tmp_path) -> None:
    keys = ",".join(Fernet.generate_key().decode("ascii") for _ in range(2))
    config = isolated_settings(
        tmp_path,
        ENVIRONMENT="production",
        NOTEBOOK_HANDOFF_ENCRYPTION_KEY=keys,
    )
    validate_security_settings(config)


def test_provider_runtime_error_names_previous_keys_variable(monkeypatch) -> None:
    monkeypatch.setattr(
        provider_credentials.settings,
        "PROVIDER_CREDENTIAL_ENCRYPTION_KEY",
        Fernet.generate_key().decode("ascii"),
    )
    monkeypatch.setattr(
        provider_credentials.settings,
        "PROVIDER_CREDENTIAL_PREVIOUS_KEYS",
        MALFORMED,
    )
    with pytest.raises(
        provider_credentials.ProviderCredentialConfigurationError,
        match="PROVIDER_CREDENTIAL_PREVIOUS_KEYS",
    ) as error:
        provider_credentials.encrypt_provider_credential("fixture-secret")
    assert MALFORMED not in str(error.value)


def test_handoff_context_encrypt_refuses_malformed_active_key(monkeypatch) -> None:
    monkeypatch.setattr(
        notebook_handoff.settings, "NOTEBOOK_HANDOFF_ENCRYPTION_KEY", MALFORMED
    )
    monkeypatch.setattr(
        notebook_handoff.settings, "NOTEBOOK_HANDOFF_PREVIOUS_KEYS", None
    )
    monkeypatch.setattr(
        notebook_handoff.settings, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY", None
    )
    assert notebook_handoff.encryption_configured() is False
    assert notebook_handoff._encrypt_secret("fixture-token", context="user:google") is None


def test_handoff_context_round_trip_with_valid_key(monkeypatch) -> None:
    monkeypatch.setattr(
        notebook_handoff.settings,
        "NOTEBOOK_HANDOFF_ENCRYPTION_KEY",
        Fernet.generate_key().decode("ascii"),
    )
    monkeypatch.setattr(
        notebook_handoff.settings, "NOTEBOOK_HANDOFF_PREVIOUS_KEYS", None
    )
    monkeypatch.setattr(
        notebook_handoff.settings, "PROVIDER_CREDENTIAL_ENCRYPTION_KEY", None
    )
    encrypted = notebook_handoff._encrypt_secret("fixture-token", context="user:google")
    assert encrypted is not None
    ciphertext, version = encrypted
    assert "fixture-token" not in ciphertext
    assert (
        notebook_handoff._decrypt_secret(ciphertext, version, context="user:google")
        == "fixture-token"
    )
    # Transplanted to another context it must not decrypt.
    assert (
        notebook_handoff._decrypt_secret(ciphertext, version, context="other:google")
        is None
    )
