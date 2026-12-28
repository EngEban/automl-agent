"""Authenticated sidecar signatures for pickle/joblib artifacts.

Pickle deserialization is code execution. A checksum beside a file proves
nothing; an HMAC with a server-side key proves the file was produced by a
trusted Melyron process and has not changed since signing.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
from pathlib import Path
from typing import Any

from app.config.settings import is_remote_deployment, settings

logger = logging.getLogger(__name__)
_SIGNATURE_VERSION = 1


class ArtifactTrustError(RuntimeError):
    """An artifact must not reach pickle/joblib deserialization."""


def _signing_key() -> bytes:
    configured = (settings.ARTIFACT_SIGNING_KEY or "").strip()
    if configured:
        return configured.encode("utf-8")
    if is_remote_deployment(settings):
        raise ArtifactTrustError(
            "ARTIFACT_SIGNING_KEY is required for remotely accessible deployments."
        )
    # Local-only compatibility: domain-separated derivation, never the raw JWT key.
    return hmac.new(
        settings.SECRET_KEY.encode("utf-8"),
        b"melyron-artifact-signing-v1",
        hashlib.sha256,
    ).digest()


def signature_path(path: Path) -> Path:
    return path.with_name(path.name + ".sig.json")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    return json.loads(json.dumps(metadata or {}, sort_keys=True, default=str))


def _mac(path: Path, sha256: str, kind: str, metadata: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "version": _SIGNATURE_VERSION,
            "file_name": path.name,
            "sha256": sha256,
            "kind": kind,
            "metadata": metadata,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hmac.new(_signing_key(), payload, hashlib.sha256).hexdigest()


def sign_artifact(
    path: Path, *, kind: str, metadata: dict[str, Any] | None = None
) -> Path:
    """Sign a finished artifact file and atomically write its sidecar."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ArtifactTrustError("Only a regular artifact file can be signed.")
    canonical = _canonical_metadata(metadata)
    sha256 = _file_sha256(path)
    record = {
        "version": _SIGNATURE_VERSION,
        "kind": kind,
        "metadata": canonical,
        "sha256": sha256,
        "hmac_sha256": _mac(path, sha256, kind, canonical),
    }
    sidecar = signature_path(path)
    temporary = sidecar.with_name(
        f".{sidecar.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    )
    temporary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    os.replace(temporary, sidecar)
    return sidecar


def verify_artifact(
    path: Path,
    *,
    kind: str,
    expected_metadata: dict[str, Any] | None = None,
) -> bool:
    """Verify before deserialization. Returns True when signed and valid.

    Unsigned legacy artifacts return False only in explicitly local mode;
    remote deployments and REQUIRE_SIGNED_ARTIFACTS reject them.
    """
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ArtifactTrustError("Artifact is not a regular file.")
    max_bytes = int(settings.MAX_ARTIFACT_SIZE_MB) * 1024 * 1024
    if path.stat().st_size > max_bytes:
        raise ArtifactTrustError("Artifact exceeds the configured maximum size.")
    sidecar = signature_path(path)
    if not sidecar.is_file() or sidecar.is_symlink():
        if is_remote_deployment(settings) or settings.REQUIRE_SIGNED_ARTIFACTS:
            raise ArtifactTrustError(
                "Unsigned legacy artifact rejected. Retrain or re-export it "
                "with a supported Melyron release."
            )
        logger.warning(
            "Loading unsigned legacy artifact in local mode; retrain/re-export "
            "it and enable REQUIRE_SIGNED_ARTIFACTS."
        )
        return False
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactTrustError("Artifact signature is unreadable.") from exc
    if not isinstance(record, dict) or record.get("version") != _SIGNATURE_VERSION:
        raise ArtifactTrustError("Artifact signature version is unsupported.")
    if record.get("kind") != kind:
        raise ArtifactTrustError("Artifact signature kind does not match.")
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ArtifactTrustError("Artifact signature metadata is malformed.")
    for key, value in _canonical_metadata(expected_metadata).items():
        if metadata.get(key) != value:
            raise ArtifactTrustError("Artifact signature metadata does not match.")
    sha256 = _file_sha256(path)
    if record.get("sha256") != sha256:
        raise ArtifactTrustError("Artifact content does not match its signature.")
    expected_mac = _mac(path, sha256, kind, metadata)
    if not hmac.compare_digest(str(record.get("hmac_sha256") or ""), expected_mac):
        raise ArtifactTrustError("Artifact signature verification failed.")
    return True


def read_verified_artifact_bytes(
    path: Path,
    *,
    kind: str,
    expected_metadata: dict[str, Any] | None = None,
) -> bytes:
    """Read + verify an artifact from a single open handle (L-04).

    The bytes returned are exactly the bytes whose hash was checked,
    closing the verify-then-reopen TOCTOU window. Unsigned legacy
    artifacts follow the same local-only rule as ``verify_artifact``.
    """
    path = Path(path)
    if path.is_symlink():
        raise ArtifactTrustError("Artifact is not a regular file.")
    max_bytes = int(settings.MAX_ARTIFACT_SIZE_MB) * 1024 * 1024
    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        if stat.st_size > max_bytes:
            raise ArtifactTrustError(
                "Artifact exceeds the configured maximum size."
            )
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ArtifactTrustError("Artifact exceeds the configured maximum size.")
    sidecar = signature_path(path)
    if not sidecar.is_file() or sidecar.is_symlink():
        if is_remote_deployment(settings) or settings.REQUIRE_SIGNED_ARTIFACTS:
            raise ArtifactTrustError(
                "Unsigned legacy artifact rejected. Retrain or re-export it "
                "with a supported Melyron release."
            )
        logger.warning("Loading unsigned legacy artifact in local mode.")
        return data
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactTrustError("Artifact signature is unreadable.") from exc
    if not isinstance(record, dict) or record.get("version") != _SIGNATURE_VERSION:
        raise ArtifactTrustError("Artifact signature version is unsupported.")
    if record.get("kind") != kind:
        raise ArtifactTrustError("Artifact signature kind does not match.")
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ArtifactTrustError("Artifact signature metadata is malformed.")
    for key, value in _canonical_metadata(expected_metadata).items():
        if metadata.get(key) != value:
            raise ArtifactTrustError("Artifact signature metadata does not match.")
    sha256 = hashlib.sha256(data).hexdigest()
    if record.get("sha256") != sha256:
        raise ArtifactTrustError("Artifact content does not match its signature.")
    expected_mac = _mac(path, sha256, kind, metadata)
    if not hmac.compare_digest(str(record.get("hmac_sha256") or ""), expected_mac):
        raise ArtifactTrustError("Artifact signature verification failed.")
    return data
