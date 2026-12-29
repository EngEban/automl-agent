"""Authenticated sidecar signatures for pickle/joblib artifacts.

Pickle deserialization is code execution. A checksum beside a file proves
nothing; an HMAC with a server-side key proves the file was produced by a
trusted Melyron process and has not changed since signing.

Binding (BE-14): newly signed artifacts carry ``_bound_path`` in the
signed metadata — the storage-relative path the artifact was signed
for — plus whatever owner/session/run metadata the sign site supplies.
Verification rejects a file+sidecar transplanted to a different bound
path, and rejects expected owner/session metadata that does not match.
Legacy sidecars signed before binding existed have no ``_bound_path``.
BE-M8: on remotely accessible deployments they no longer verify at
all (an unbound pair is transplantable between users, which is
exactly the multi-tenant case binding exists for; retrain/re-export
to re-sign with binding). Locally they still verify as a migration
path and are re-signed with binding the next time the producing flow
rewrites them. Likewise, expected metadata that a legacy sidecar
simply does not record is a rejection on remote deployments, not a
pass. Callers that know the expected owner/session should pass
``expected_metadata``.

Unsigned legacy artifacts (BE-17) are rejected by default everywhere.
They load only when the operator explicitly set
``ALLOW_UNSIGNED_LEGACY_ARTIFACTS=true`` with
``REQUIRE_SIGNED_ARTIFACTS=false`` on a non-remote deployment.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.config.settings import is_remote_deployment, settings

logger = logging.getLogger(__name__)
_SIGNATURE_VERSION = 1
_BOUND_PATH_KEY = "_bound_path"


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


def _bound_path_value(path: Path) -> str:
    """Storage-relative identity a signature is bound to (BE-14).

    Inside STORAGE_DIR the relative path encodes the owning session /
    run directory, so transplanting file+sidecar elsewhere fails.
    Outside storage (tests, temp worker files) only the file name is
    stable, so that is the binding.
    """
    resolved = Path(path).resolve(strict=False)
    try:
        return resolved.relative_to(
            Path(settings.STORAGE_DIR).resolve(strict=False)
        ).as_posix()
    except ValueError:
        return resolved.name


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
    path: Path,
    *,
    kind: str,
    metadata: dict[str, Any] | None = None,
    bound_path: Path | None = None,
) -> Path:
    """Sign a finished artifact file and atomically write its sidecar.

    ``bound_path`` is the final published location when ``path`` is a
    temporary file about to be renamed there (BE-15 publish flow);
    the MAC binds to that destination, not the temp name.
    """
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ArtifactTrustError("Only a regular artifact file can be signed.")
    canonical = _canonical_metadata(metadata)
    canonical[_BOUND_PATH_KEY] = _bound_path_value(bound_path or path)
    sha256 = _file_sha256(path)
    # The MAC file_name must be the bound (published) name so a temp
    # file signed for publication verifies under its final name.
    mac_path = Path(bound_path) if bound_path is not None else path
    record = {
        "version": _SIGNATURE_VERSION,
        "kind": kind,
        "metadata": canonical,
        "sha256": sha256,
        "hmac_sha256": _mac(mac_path, sha256, kind, canonical),
    }
    sidecar = signature_path(path)
    temporary = sidecar.with_name(
        f".{sidecar.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, sidecar)
    return sidecar


def _unsigned_legacy_allowed() -> bool:
    """BE-17 gate: explicit acknowledgement, local only."""
    return (
        not is_remote_deployment(settings)
        and not settings.REQUIRE_SIGNED_ARTIFACTS
        and bool(getattr(settings, "ALLOW_UNSIGNED_LEGACY_ARTIFACTS", False))
    )


def _check_record(
    path: Path,
    *,
    kind: str,
    sha256: str,
    expected_metadata: dict[str, Any] | None,
) -> bool:
    """Validate the sidecar against content hash. False = unsigned legacy."""
    sidecar = signature_path(path)
    if not sidecar.is_file() or sidecar.is_symlink():
        if _unsigned_legacy_allowed():
            logger.warning(
                "Loading unsigned legacy artifact under explicit "
                "ALLOW_UNSIGNED_LEGACY_ARTIFACTS acknowledgement; "
                "retrain/re-export it and turn the flag off."
            )
            return False
        raise ArtifactTrustError(
            "Unsigned legacy artifact rejected. Retrain or re-export it "
            "with a supported Melyron release, or (local installs only) "
            "set ALLOW_UNSIGNED_LEGACY_ARTIFACTS=true with "
            "REQUIRE_SIGNED_ARTIFACTS=false to acknowledge loading it."
        )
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
    bound = metadata.get(_BOUND_PATH_KEY)
    if bound is None and is_remote_deployment(settings):
        # BE-M8: unbound legacy sidecar on a remote (multi-user)
        # deployment — transplantable, so it must not verify.
        raise ArtifactTrustError(
            "Legacy artifact signature without location binding is "
            "not accepted on this deployment. Retrain or re-export it."
        )
    if bound is not None and bound != _bound_path_value(path):
        raise ArtifactTrustError(
            "Artifact signature is bound to a different location."
        )
    for key, value in _canonical_metadata(expected_metadata).items():
        # Pre-binding legacy sidecars may not record the key at all;
        # locally absence is the documented migration case, but on
        # remote deployments absence must not pass an ownership check
        # the caller explicitly asked for (BE-M8).
        if key not in metadata:
            if is_remote_deployment(settings):
                raise ArtifactTrustError(
                    "Artifact signature metadata does not match."
                )
            continue
        if metadata.get(key) != value:
            raise ArtifactTrustError("Artifact signature metadata does not match.")
    if record.get("sha256") != sha256:
        raise ArtifactTrustError("Artifact content does not match its signature.")
    expected_mac = _mac(path, sha256, kind, metadata)
    if not hmac.compare_digest(str(record.get("hmac_sha256") or ""), expected_mac):
        raise ArtifactTrustError("Artifact signature verification failed.")
    return True


def _max_bytes(max_bytes: int | None) -> int:
    configured = int(settings.MAX_ARTIFACT_SIZE_MB) * 1024 * 1024
    if max_bytes is not None:
        return min(configured, int(max_bytes))
    return configured


def verify_artifact(
    path: Path,
    *,
    kind: str,
    expected_metadata: dict[str, Any] | None = None,
) -> bool:
    """Verify before deserialization. Returns True when signed and valid.

    Prefer ``read_verified_artifact_bytes`` at load sites: verifying a
    path and then reopening it leaves a swap window (BE-15).
    """
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ArtifactTrustError("Artifact is not a regular file.")
    if path.stat().st_size > _max_bytes(None):
        raise ArtifactTrustError("Artifact exceeds the configured maximum size.")
    return _check_record(
        path, kind=kind, sha256=_file_sha256(path),
        expected_metadata=expected_metadata,
    )


def read_verified_artifact_bytes(
    path: Path,
    *,
    kind: str,
    expected_metadata: dict[str, Any] | None = None,
    max_bytes: int | None = None,
) -> bytes:
    """Read + verify an artifact from a single open handle (BE-15).

    The bytes returned are exactly the bytes whose hash was checked,
    closing the verify-then-reopen TOCTOU window. Deserialize from
    these bytes, never by reopening ``path``.
    """
    path = Path(path)
    if path.is_symlink():
        raise ArtifactTrustError("Artifact is not a regular file.")
    limit = _max_bytes(max_bytes)
    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        if stat.st_size > limit:
            raise ArtifactTrustError(
                "Artifact exceeds the configured maximum size."
            )
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ArtifactTrustError("Artifact exceeds the configured maximum size.")
    _check_record(
        path, kind=kind, sha256=hashlib.sha256(data).hexdigest(),
        expected_metadata=expected_metadata,
    )
    return data


@contextmanager
def _publish_lock(final_path: Path) -> Iterator[None]:
    """Serialize signed publication per destination across processes."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = final_path.parent / f".{final_path.name}.publish.lock"
    handle = lock_path.open("a+b")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass
        handle.close()


def publish_signed_artifact(
    temporary_path: Path,
    final_path: Path,
    *,
    kind: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Sign a temp file for its destination, then publish atomically.

    BE-15: the old flow renamed data into place and signed afterwards,
    leaving a window where the published cache was unsigned (and a
    concurrent reader could discard/rebuild it, or a swap could be
    signed). Here the temp file is signed bound to the final path,
    then sidecar and data are renamed under a per-destination lock so
    concurrent publishers cannot interleave a mismatched pair; the
    final pair is always one publisher's valid signed artifact.

    BE-M8: sidecar-first means a failed data rename would otherwise
    leave the *previous* artifact with the new sidecar — destroying a
    valid published pair. The previous sidecar is therefore backed up
    first and restored if the data rename fails. (Either rename order
    has a mismatched-pair window for lock-free readers; verification
    fails closed in that window, and sidecar-first never leaves
    unsigned data at the final path.)
    """
    temporary_path = Path(temporary_path)
    final_path = Path(final_path)
    with _publish_lock(final_path):
        sidecar = sign_artifact(
            temporary_path, kind=kind, metadata=metadata,
            bound_path=final_path,
        )
        final_sidecar = signature_path(final_path)
        previous_sidecar = None
        if final_sidecar.is_file() and not final_sidecar.is_symlink():
            previous_sidecar = final_sidecar.read_bytes()
        os.replace(sidecar, final_sidecar)
        try:
            os.replace(temporary_path, final_path)
        except BaseException:
            # Restore the previous pair's sidecar (or remove the new
            # one) so the still-present previous data verifies again.
            try:
                if previous_sidecar is None:
                    final_sidecar.unlink(missing_ok=True)
                else:
                    restore = final_sidecar.with_name(
                        f".{final_sidecar.name}.{os.getpid()}."
                        f"{secrets.token_hex(8)}.tmp"
                    )
                    restore.write_bytes(previous_sidecar)
                    os.replace(restore, final_sidecar)
            except OSError:
                logger.warning(
                    "Could not restore previous artifact sidecar for %s",
                    final_path.name,
                )
            raise
    return final_path
