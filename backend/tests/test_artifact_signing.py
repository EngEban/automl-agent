import pytest

from app.config.settings import settings
from app.core.artifact_signing import ArtifactTrustError, sign_artifact, verify_artifact


def test_signed_artifact_verifies_and_tamper_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ARTIFACT_SIGNING_KEY", "a" * 48)
    path = tmp_path / "model.pkl"
    path.write_bytes(b"trusted")
    sign_artifact(path, kind="supervised_model", metadata={"task_type": "classification"})
    assert verify_artifact(
        path, kind="supervised_model", expected_metadata={"task_type": "classification"}
    )
    path.write_bytes(b"tampered")
    with pytest.raises(ArtifactTrustError):
        verify_artifact(path, kind="supervised_model")


def test_unsigned_legacy_rejected_when_required(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REQUIRE_SIGNED_ARTIFACTS", True)
    path = tmp_path / "legacy.pkl"
    path.write_bytes(b"legacy")
    with pytest.raises(ArtifactTrustError, match="Unsigned legacy"):
        verify_artifact(path, kind="supervised_model")


def test_wrong_kind_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ARTIFACT_SIGNING_KEY", "b" * 48)
    path = tmp_path / "model.pkl"
    path.write_bytes(b"trusted")
    sign_artifact(path, kind="supervised_model")
    with pytest.raises(ArtifactTrustError, match="kind"):
        verify_artifact(path, kind="targetless_artifact")
