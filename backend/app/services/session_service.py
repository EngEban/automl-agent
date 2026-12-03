"""
Session orchestration: create a session, load the dataset, persist it.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
import shutil
import threading
import time
import tempfile
import uuid
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit
from typing import Any, Iterator

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.data_loader import (
    SUPPORTED_EXTENSIONS,
    describe,
    load_from_bytes,
    load_from_path,
    load_from_url,
    preview_from_url,
)
from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.db.crud import create_session, get_active_run_for_session
from app.db.models import (
    AnalysisRun,
    Artifact,
    Experiment,
    Message,
    ModelVersion,
    Operation,
    Session as SessionModel,
)
from app.core.connectors.kaggle import KaggleConnector, normalize_kaggle_reference
from app.services.account_service import lock_active_user
from app.services.uci_import_service import (
    consume_uci_preview,
    consume_url_preview,
    store_url_preview,
)

logger = logging.getLogger(__name__)

SESSIONS_DIR = settings.STORAGE_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
_UPLOAD_LOCKS_GUARD = threading.Lock()
_UPLOAD_THREAD_LOCKS: dict[str, threading.Lock] = {}


class UploadIdempotencyConflict(Exception):
    """An upload key was already associated with a different owner or request."""


class UploadOperationInProgress(Exception):
    """Another request or reconciler currently owns this upload operation."""


class UploadRecoveryError(Exception):
    """A recovery marker is invalid and cannot be safely acted on."""


class SessionNotFound(Exception):
    """The requested session does not exist for the authenticated owner."""


class SessionMutationConflict(Exception):
    """The session has active work or dependent history that must be preserved."""


class SessionStorageUnsafe(Exception):
    """A session storage path cannot be safely modified."""


class SessionMutationUnavailable(Exception):
    """The session change could not be committed safely."""


def normalize_session_name(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Dataset name must be text.")
    normalized = name.strip()
    if (
        not normalized
        or len(normalized) > 255
        or any(unicodedata.category(character) == "Cc" for character in normalized)
    ):
        raise ValueError("Dataset name must contain 1 to 255 printable characters.")
    return normalized


def _canonical_session_id(session_id: str) -> str:
    try:
        canonical = str(uuid.UUID(session_id))
    except (AttributeError, TypeError, ValueError) as exc:
        raise SessionNotFound from exc
    if canonical != session_id:
        raise SessionNotFound
    return canonical


def _session_has_preserved_dependents(db: DBSession, session_id: str) -> bool:
    checks = (
        select(AnalysisRun.id).where(AnalysisRun.session_id == session_id),
        select(Experiment.id).where(Experiment.session_id == session_id),
        select(ModelVersion.id)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .where(Experiment.session_id == session_id),
        select(Artifact.id).where(Artifact.session_id == session_id),
        select(Message.id).where(Message.session_id == session_id),
        select(Operation.id).where(Operation.session_id == session_id),
    )
    return any(db.scalar(statement.limit(1)) is not None for statement in checks)


def _safe_session_storage_paths(
    session: SessionModel,
) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    """Return checked roots and dataset-owned paths; never follow child symlinks."""
    storage_root = Path(settings.STORAGE_DIR).resolve(strict=False)
    sessions_candidate = Path(settings.STORAGE_DIR) / "sessions"
    session_dir: Path | None = None
    sessions_root: Path | None = None
    if sessions_candidate.is_symlink():
        raise SessionStorageUnsafe
    if sessions_candidate.exists():
        sessions_root = sessions_candidate.resolve(strict=True)
        try:
            sessions_root.relative_to(storage_root)
        except ValueError as exc:
            raise SessionStorageUnsafe from exc
        session_dir = sessions_root / session.id
        if session_dir.is_symlink():
            raise SessionStorageUnsafe
        if session_dir.exists():
            try:
                resolved = session_dir.resolve(strict=True)
                resolved.relative_to(sessions_root)
            except (OSError, RuntimeError, ValueError) as exc:
                raise SessionStorageUnsafe from exc
            if not resolved.is_dir():
                raise SessionStorageUnsafe

    upload_root: Path | None = None
    upload_source: Path | None = None
    if session.source_type == "upload":
        upload_candidate = Path(settings.UPLOAD_DIR)
        if upload_candidate.is_symlink():
            raise SessionStorageUnsafe
        if upload_candidate.exists():
            upload_root = upload_candidate.resolve(strict=True)
            try:
                upload_root.relative_to(storage_root)
            except ValueError as exc:
                raise SessionStorageUnsafe from exc
            suffix = Path(session.source_path).suffix.lower()
            expected = upload_root / f"{session.id}{suffix}"
            supplied = Path(session.source_path)
            if (
                suffix not in SUPPORTED_EXTENSIONS
                or supplied.is_symlink()
                or supplied.resolve(strict=False) != expected.resolve(strict=False)
            ):
                raise SessionStorageUnsafe
            if supplied.exists():
                if not supplied.is_file():
                    raise SessionStorageUnsafe
                upload_source = expected
    return sessions_root, session_dir, upload_root, upload_source


def _session_deletion_marker(session_id: str, token: str) -> str:
    return f".{session_id}.deleting-{token}"


def _restore_session_deletion_moves(moves: list[tuple[Path, Path]]) -> bool:
    restored = True
    for tombstone, original in reversed(moves):
        try:
            if tombstone.exists() and not original.exists():
                os.replace(tombstone, original)
            elif tombstone.exists():
                restored = False
        except OSError as exc:
            logger.warning(
                "Could not restore a session storage move (error_type=%s)",
                type(exc).__name__,
            )
            restored = False
    return restored


def _cleanup_session_deletion_moves(moves: list[tuple[Path, Path]]) -> bool:
    pending = False
    for tombstone, original in moves:
        try:
            if tombstone.is_dir() and not tombstone.is_symlink():
                shutil.rmtree(tombstone)
            elif tombstone.exists() and not tombstone.is_symlink():
                tombstone.unlink()
        except OSError as exc:
            logger.warning(
                "Session storage cleanup is pending (error_type=%s)",
                type(exc).__name__,
            )
        pending = pending or tombstone.exists()
    return pending


def rename_owned_session(
    db: DBSession, *, session_id: str, user_id: str, name: str
) -> SessionModel:
    canonical_id = _canonical_session_id(session_id)
    normalized_name = normalize_session_name(name)
    session = db.scalars(
        select(SessionModel)
        .where(
            SessionModel.id == canonical_id,
            SessionModel.user_id == user_id,
        )
        .with_for_update()
    ).first()
    if session is None:
        raise SessionNotFound
    session.name = normalized_name
    try:
        db.commit()
        db.refresh(session)
    except Exception as exc:
        db.rollback()
        raise SessionMutationUnavailable from exc
    return session


def delete_owned_session(
    db: DBSession, *, session_id: str, user_id: str
) -> bool:
    """Delete only dependency-free sessions and preserve recoverable storage markers."""
    canonical_id = _canonical_session_id(session_id)
    session = db.scalars(
        select(SessionModel)
        .where(
            SessionModel.id == canonical_id,
            SessionModel.user_id == user_id,
        )
        .with_for_update()
    ).first()
    if session is None:
        raise SessionNotFound

    active_session_states = {"pending", "processing", "running", "cancelling"}
    if (
        session.status.casefold() in active_session_states
        or get_active_run_for_session(db, canonical_id, user_id) is not None
    ):
        raise SessionMutationConflict("active")
    if _session_has_preserved_dependents(db, canonical_id):
        raise SessionMutationConflict("dependencies")

    sessions_root, session_dir, upload_root, upload_source = _safe_session_storage_paths(session)
    token = uuid.uuid4().hex
    moves: list[tuple[Path, Path]] = []
    try:
        if upload_source is not None and upload_root is not None:
            upload_tombstone = upload_root / (
                _session_deletion_marker(canonical_id, token) + upload_source.suffix
            )
            os.replace(upload_source, upload_tombstone)
            moves.append((upload_tombstone, upload_source))
        if session_dir is not None and sessions_root is not None and session_dir.exists():
            session_tombstone = sessions_root / _session_deletion_marker(canonical_id, token)
            os.replace(session_dir, session_tombstone)
            moves.append((session_tombstone, session_dir))
        db.delete(session)
        db.commit()
    except Exception as exc:
        try:
            db.rollback()
            remaining = db.get(SessionModel, canonical_id)
        except Exception as lookup_exc:
            raise SessionMutationUnavailable from lookup_exc
        if remaining is not None:
            _restore_session_deletion_moves(moves)
            raise SessionMutationUnavailable from exc
        # A commit acknowledgement may be lost after the row was removed.
        # In that case, keep the deletion outcome and finish cleanup safely.

    return _cleanup_session_deletion_moves(moves)


def reconcile_session_deletion_storage(db: DBSession) -> None:
    """Restore pre-commit moves or finish post-commit cleanup on a later list call."""
    sessions_candidate = Path(settings.STORAGE_DIR) / "sessions"
    uploads_candidate = Path(settings.UPLOAD_DIR)
    for root_candidate, is_session_root in (
        (sessions_candidate, True),
        (uploads_candidate, False),
    ):
        if root_candidate.is_symlink() or not root_candidate.is_dir():
            continue
        root = root_candidate.resolve(strict=True)
        for tombstone in root.glob(".*.deleting-*"):
            if tombstone.is_symlink():
                continue
            marker_name = tombstone.name[1:]
            try:
                session_id, marker_suffix = marker_name.split(".deleting-", 1)
            except ValueError:
                continue
            try:
                canonical_id = str(uuid.UUID(session_id))
            except (TypeError, ValueError, AttributeError):
                continue
            if canonical_id != session_id:
                continue
            suffix = ""
            token = marker_suffix
            if not is_session_root:
                suffix = Path(tombstone.name).suffix.lower()
                if suffix not in SUPPORTED_EXTENSIONS or not marker_suffix.endswith(suffix):
                    continue
                token = marker_suffix[:-len(suffix)]
            if len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
                continue
            try:
                # Deletion holds this same row lock while storage is moved and
                # the database row is committed. Waiting here prevents a list
                # request from restoring a tombstone in the middle of an
                # in-flight deletion.
                owner_session = db.scalars(
                    select(SessionModel)
                    .where(SessionModel.id == canonical_id)
                    .with_for_update()
                ).first()
            except Exception as exc:
                db.rollback()
                logger.warning(
                    "Session storage reconciliation deferred (error_type=%s)",
                    type(exc).__name__,
                )
                return

            try:
                resolved = tombstone.resolve(strict=True)
                resolved.relative_to(root)
            except (OSError, RuntimeError, ValueError):
                continue

            if owner_session is None:
                try:
                    if is_session_root and resolved.is_dir():
                        shutil.rmtree(resolved)
                    elif not is_session_root and resolved.is_file():
                        resolved.unlink()
                except OSError as exc:
                    logger.warning(
                        "Session storage cleanup remains pending (error_type=%s)",
                        type(exc).__name__,
                    )
                continue

            if is_session_root:
                if not resolved.is_dir():
                    continue
                original = root / canonical_id
                if not original.exists() and not original.is_symlink():
                    try:
                        os.replace(resolved, original)
                    except OSError as exc:
                        logger.warning(
                            "Session storage recovery deferred (error_type=%s)",
                            type(exc).__name__,
                        )
                continue

            if owner_session.source_type != "upload":
                continue
            if not resolved.is_file():
                continue
            source_suffix = Path(owner_session.source_path).suffix.lower()
            if source_suffix not in SUPPORTED_EXTENSIONS or source_suffix != suffix:
                continue
            original = root / f"{canonical_id}{source_suffix}"
            if (
                Path(owner_session.source_path).resolve(strict=False) == original.resolve(strict=False)
                and not original.exists()
                and not original.is_symlink()
            ):
                try:
                    os.replace(resolved, original)
                except OSError as exc:
                    logger.warning(
                        "Uploaded source recovery deferred (error_type=%s)",
                        type(exc).__name__,
                    )


def _upload_recovery_directories() -> tuple[Path, Path, Path]:
    upload_root = Path(settings.UPLOAD_DIR).resolve()
    upload_root.mkdir(parents=True, exist_ok=True)
    recovery_root = upload_root / ".upload-recovery"
    if recovery_root.is_symlink():
        raise UploadRecoveryError
    recovery_root.mkdir(exist_ok=True)
    recovery_root = recovery_root.resolve(strict=True)
    recovery_root.relative_to(upload_root)

    operations_dir = recovery_root / "operations"
    locks_dir = recovery_root / "locks"
    for directory in (operations_dir, locks_dir):
        if directory.is_symlink():
            raise UploadRecoveryError
        directory.mkdir(exist_ok=True)
        directory.resolve(strict=True).relative_to(recovery_root)
    return recovery_root, operations_dir, locks_dir


def _operation_key_hash(idempotency_key: str) -> str:
    return hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve(strict=False))
    with _UPLOAD_LOCKS_GUARD:
        return _UPLOAD_THREAD_LOCKS.setdefault(key, threading.Lock())


@contextmanager
def _upload_operation_lock(idempotency_key: str) -> Iterator[None]:
    """Take a cross-process, nonblocking lock shared by uploads and cleanup."""
    _, _, locks_dir = _upload_recovery_directories()
    lock_path = locks_dir / f"{_operation_key_hash(idempotency_key)}.lock"
    local_lock = _thread_lock_for(lock_path)
    if not local_lock.acquire(blocking=False):
        raise UploadOperationInProgress

    handle = None
    platform_lock_acquired = False
    try:
        if lock_path.is_symlink():
            raise UploadRecoveryError
        handle = lock_path.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            platform_lock_acquired = True
        except OSError as exc:
            raise UploadOperationInProgress from exc
        yield
    finally:
        if handle is not None:
            if platform_lock_acquired:
                try:
                    handle.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    logger.warning("Could not release an upload operation lock")
            handle.close()
        local_lock.release()


def _manifest_path(idempotency_key: str) -> Path:
    _, operations_dir, _ = _upload_recovery_directories()
    return operations_dir / f"{_operation_key_hash(idempotency_key)}.json"


def _write_upload_manifest(
    *,
    idempotency_key: str,
    request_hash: str,
    user_id: str,
    session_id: str,
    stored_name: str,
) -> Path:
    path = _manifest_path(idempotency_key)
    manifest = {
        "version": 1,
        "idempotency_key": idempotency_key,
        "request_hash": request_hash,
        "user_id": user_id,
        "session_id": session_id,
        "stored_name": stored_name,
    }
    fd, temp_name = tempfile.mkstemp(prefix=".upload-manifest-", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(manifest, output, sort_keys=True, separators=(",", ":"))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            Path(temp_name).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove a temporary upload recovery marker")
        raise
    return path


def _read_upload_manifest(path: Path, expected_key_hash: str) -> dict[str, Any]:
    try:
        if path.is_symlink() or not path.is_file():
            raise UploadRecoveryError
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("version") != 1:
            raise UploadRecoveryError
        key = manifest.get("idempotency_key")
        request_hash = manifest.get("request_hash")
        owner_id = manifest.get("user_id")
        session_id = manifest.get("session_id")
        stored_name = manifest.get("stored_name")
        if (
            not isinstance(key, str)
            or _operation_key_hash(key) != expected_key_hash
            or not isinstance(request_hash, str)
            or len(request_hash) != 64
            or any(char not in "0123456789abcdef" for char in request_hash)
        ):
            raise UploadRecoveryError
        if not isinstance(owner_id, str) or str(uuid.UUID(owner_id)) != owner_id:
            raise UploadRecoveryError
        if not isinstance(session_id, str) or str(uuid.UUID(session_id)) != session_id:
            raise UploadRecoveryError
        if not isinstance(stored_name, str) or Path(stored_name).name != stored_name:
            raise UploadRecoveryError
        suffix = Path(stored_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS or stored_name != f"{session_id}{suffix}":
            raise UploadRecoveryError
        return manifest
    except UploadRecoveryError:
        raise
    except Exception as exc:
        raise UploadRecoveryError from exc


def _safe_manifest_artifact_paths(manifest: dict[str, Any]) -> tuple[Path, Path]:
    upload_root = Path(settings.UPLOAD_DIR).resolve()
    stored = upload_root / manifest["stored_name"]
    sessions_root = Path(SESSIONS_DIR).resolve()
    session_dir = sessions_root / manifest["session_id"]
    if stored.is_symlink() or session_dir.is_symlink():
        raise UploadRecoveryError
    if stored.resolve(strict=False).parent != upload_root:
        raise UploadRecoveryError
    session_dir.resolve(strict=False).relative_to(sessions_root)
    if stored.exists() and not stored.is_file():
        raise UploadRecoveryError
    if session_dir.exists() and not session_dir.is_dir():
        raise UploadRecoveryError
    return stored, session_dir


def _remove_manifest_artifacts(manifest: dict[str, Any]) -> None:
    stored, session_dir = _safe_manifest_artifact_paths(manifest)
    if stored.is_file() and not stored.is_symlink():
        stored.unlink(missing_ok=True)
    if session_dir.is_dir() and not session_dir.is_symlink():
        shutil.rmtree(session_dir)


def _remove_upload_manifest(path: Path | None) -> None:
    if path is None:
        return
    try:
        if not path.is_symlink():
            path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove an upload recovery marker")


def reconcile_abandoned_uploads(
    db: DBSession,
    *,
    grace_period_seconds: int | None = None,
    now: float | None = None,
) -> dict[str, int]:
    """Remove old upload artifacts only after DB absence is confirmed under lock."""
    counts = {
        "preserved": 0,
        "removed": 0,
        "recent": 0,
        "active": 0,
        "invalid": 0,
        "database_unavailable": 0,
    }
    grace = (
        settings.UPLOAD_RECONCILIATION_GRACE_SECONDS
        if grace_period_seconds is None
        else grace_period_seconds
    )
    current_time = time.time() if now is None else now
    try:
        _, operations_dir, _ = _upload_recovery_directories()
        manifests = sorted(operations_dir.glob("*.json"))
    except Exception as exc:
        logger.warning("Upload reconciliation could not inspect recovery storage (error_type=%s)", type(exc).__name__)
        return counts

    for path in manifests:
        if path.is_symlink() or not path.is_file():
            counts["invalid"] += 1
            continue
        try:
            if current_time - path.stat().st_mtime < grace:
                counts["recent"] += 1
                continue
            manifest = _read_upload_manifest(path, path.stem)
            with _upload_operation_lock(manifest["idempotency_key"]):
                if not path.exists() or path.is_symlink():
                    continue
                if current_time - path.stat().st_mtime < grace:
                    counts["recent"] += 1
                    continue
                manifest = _read_upload_manifest(path, path.stem)
                stored, _ = _safe_manifest_artifact_paths(manifest)
                by_id = db.get(SessionModel, manifest["session_id"])
                by_key = db.scalars(
                    select(SessionModel).where(
                        SessionModel.upload_idempotency_key == manifest["idempotency_key"]
                    )
                ).first()
                by_source = db.scalars(
                    select(SessionModel.id).where(SessionModel.source_path == str(stored))
                ).first()

                if by_id is not None:
                    matches = (
                        str(by_id.user_id) == manifest["user_id"]
                        and by_id.upload_idempotency_key == manifest["idempotency_key"]
                        and by_id.upload_request_hash == manifest["request_hash"]
                        and Path(by_id.source_path).resolve(strict=False) == stored.resolve(strict=False)
                    )
                    if matches:
                        _remove_upload_manifest(path)
                    counts["preserved"] += 1
                    continue
                if by_source is not None:
                    counts["preserved"] += 1
                    continue
                if by_key is not None and (
                    str(by_key.user_id) != manifest["user_id"]
                    or by_key.upload_request_hash != manifest["request_hash"]
                ):
                    counts["preserved"] += 1
                    continue

                _remove_manifest_artifacts(manifest)
                _remove_upload_manifest(path)
                counts["removed"] += 1
        except UploadOperationInProgress:
            counts["active"] += 1
        except UploadRecoveryError as exc:
            logger.warning("Upload reconciliation skipped an invalid marker (error_type=%s)", type(exc).__name__)
            counts["invalid"] += 1
        except Exception as exc:
            try:
                db.rollback()
            except Exception:
                pass
            logger.warning("Upload reconciliation deferred (error_type=%s)", type(exc).__name__)
            counts["database_unavailable"] += 1
            return counts
    return counts


def _existing_upload_for_key(
    db: DBSession,
    *,
    user_id: str,
    idempotency_key: str,
    request_hash: str,
) -> SessionModel | None:
    existing = db.scalars(
        select(SessionModel).where(
            SessionModel.upload_idempotency_key == idempotency_key
        )
    ).first()
    if existing is None:
        return None
    if (
        str(existing.user_id) != str(user_id)
        or existing.upload_request_hash != request_hash
    ):
        raise UploadIdempotencyConflict
    return existing


def _remove_upload_artifacts(stored: Path, session_id: str) -> None:
    try:
        stored.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove a failed upload file")
    shutil.rmtree(SESSIONS_DIR / session_id, ignore_errors=True)


def _session_dir(session_id: str) -> Path:
    p = SESSIONS_DIR / session_id
    p.mkdir(parents=True, exist_ok=True)
    return p

def _clean_json(obj: Any) -> Any:
    """Recursively convert NaN and Inf to None so PostgreSQL can store it as JSON."""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    elif isinstance(obj, np.generic):
        return obj.item()
    return obj


def create_session_from_url(
    db: DBSession, *, user_id: str, name: str, url: str,
    target_column: str | None = None, notes: str | None = None,
    delimiter: str = "auto", has_header: bool = True,
    archive_member: str | None = None,
    expected_sha256: str | None = None,
    preview_id: str | None = None,
) -> SessionModel:
    """Create from a validated preview when supplied, otherwise load the URL."""
    name = normalize_session_name(name)
    if preview_id is not None:
        preview = consume_url_preview(
            user_id=user_id,
            preview_id=preview_id,
            url=url,
            delimiter=delimiter,
            has_header=has_header,
            archive_member=archive_member,
        )
        df = preview.frame
    elif (
        delimiter == "auto"
        and has_header
        and archive_member is None
        and expected_sha256 is None
    ):
        df = load_from_url(url)
    else:
        df = load_from_url(
            url,
            delimiter=delimiter,
            has_header=has_header,
            archive_member=archive_member,
            expected_sha256=expected_sha256,
        )
    original_filename = Path(unquote(urlsplit(url).path)).name or name or "data.csv"
    return _finish_create(
        db, user_id=user_id, name=name, source_type="url", source_path=url,
        df=df, target_column=target_column, notes=notes,
        original_filename=original_filename,
    )


def create_session_from_uci(
    db: DBSession,
    *,
    user_id: str,
    name: str,
    preview_id: str,
    target_column: str | None = None,
    notes: str | None = None,
) -> SessionModel:
    """Persist a previously previewed UCI dataset without fetching it again."""
    name = normalize_session_name(name)
    result = consume_uci_preview(
        user_id=user_id,
        preview_id=preview_id,
        target_column=target_column,
    )
    return _finish_create(
        db,
        user_id=user_id,
        name=name,
        source_type="uci",
        source_path=result.repository_url,
        df=result.frame,
        target_column=target_column,
        notes=notes,
        original_filename=f"uci-{result.uci_id}.csv",
        source_metadata={
            "uci": {
                "uci_id": result.uci_id,
                "repository_url": result.repository_url,
                "metadata": result.metadata,
                "variables": result.variables,
                "id_columns": result.id_columns,
            }
        },
    )


def preview_session_from_url(
    *,
    user_id: str,
    url: str,
    delimiter: str = "auto",
    has_header: bool = True,
    archive_member: str | None = None,
) -> tuple[Any | None, list[str], str, str | None]:
    """Fetch and inspect a URL without creating or persisting a session."""
    frame, members, source_sha256 = preview_from_url(
        url,
        delimiter=delimiter,
        has_header=has_header,
        archive_member=archive_member,
    )
    preview_id = None
    if frame is not None:
        preview_id = store_url_preview(
            user_id=user_id,
            url=url,
            delimiter=delimiter,
            has_header=has_header,
            archive_member=archive_member,
            source_sha256=source_sha256,
            frame=frame,
        )
    return frame, members, source_sha256, preview_id


def create_session_from_upload(
    db: DBSession,
    *,
    user_id: str,
    name: str,
    content: bytes | None = None,
    original_filename: str | None = None,
    filename: str | None = None,
    temporary_path: str | Path | None = None,
    target_column: str | None = None,
    notes: str | None = None,
    idempotency_key: str | None = None,
    request_hash: str | None = None,
) -> SessionModel:
    """Load from raw bytes, cache raw pickle, persist the session row."""
    name = normalize_session_name(name)
    # ``filename`` remains as a backwards-compatible alias for existing callers.
    supplied_filename = original_filename or filename or "data.csv"
    safe_filename = Path(str(supplied_filename).replace("\\", "/")).name
    safe_filename = "".join(
        "_"
        if ord(character) < 32 or ord(character) == 127 or character in '<>:"|?*'
        else character
        for character in safe_filename
    ).rstrip(" .")
    if safe_filename in {"", ".", ".."}:
        safe_filename = "data.csv"

    if (content is None) == (temporary_path is None):
        raise ValueError("Provide exactly one of content or temporary_path.")
    if (idempotency_key is None) != (request_hash is None):
        raise ValueError("Upload idempotency key and request hash must be supplied together.")

    if idempotency_key is not None:
        with _upload_operation_lock(idempotency_key):
            return _create_session_from_upload_locked(
                db,
                user_id=user_id,
                name=name,
                safe_filename=safe_filename,
                content=content,
                temporary_path=temporary_path,
                target_column=target_column,
                notes=notes,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
            )
    return _create_session_from_upload_locked(
        db,
        user_id=user_id,
        name=name,
        safe_filename=safe_filename,
        content=content,
        temporary_path=temporary_path,
        target_column=target_column,
        notes=notes,
        idempotency_key=None,
        request_hash=None,
    )


def _create_session_from_upload_locked(
    db: DBSession,
    *,
    user_id: str,
    name: str,
    safe_filename: str,
    content: bytes | None,
    temporary_path: str | Path | None,
    target_column: str | None,
    notes: str | None,
    idempotency_key: str | None,
    request_hash: str | None,
) -> SessionModel:
    manifest_path: Path | None = None
    prior_manifest: dict[str, Any] | None = None
    if idempotency_key is not None and request_hash is not None:
        existing = _existing_upload_for_key(
            db,
            user_id=user_id,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
        )
        if existing is not None:
            _clear_committed_upload_manifest(
                idempotency_key=idempotency_key,
                request_hash=request_hash,
                user_id=user_id,
                session_id=existing.id,
            )
            return existing
        manifest_path = _manifest_path(idempotency_key)
        if manifest_path.exists():
            prior_manifest = _read_upload_manifest(
                manifest_path, _operation_key_hash(idempotency_key)
            )
            if (
                prior_manifest["idempotency_key"] != idempotency_key
                or prior_manifest["user_id"] != user_id
                or prior_manifest["request_hash"] != request_hash
            ):
                raise UploadIdempotencyConflict

    if temporary_path is not None:
        df = load_from_path(temporary_path, format_hint=Path(safe_filename).suffix)
    else:
        df = load_from_bytes(content, safe_filename)
    session_id = prior_manifest["session_id"] if prior_manifest else str(uuid.uuid4())
    upload_root = Path(settings.UPLOAD_DIR)
    upload_root.mkdir(parents=True, exist_ok=True)
    stored = upload_root / f"{session_id}{Path(safe_filename).suffix.lower()}"
    staged = upload_root / f".{session_id}.part"
    if prior_manifest and prior_manifest["stored_name"] != stored.name:
        raise UploadRecoveryError

    if idempotency_key is not None and request_hash is not None:
        manifest_path = _write_upload_manifest(
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            user_id=user_id,
            session_id=session_id,
            stored_name=stored.name,
        )

    stage_created = False
    try:
        with staged.open("xb") as output:
            stage_created = True
            if temporary_path is not None:
                with Path(temporary_path).open("rb") as source:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
            else:
                output.write(content)
        os.replace(staged, stored)
    except Exception:
        if stage_created:
            staged.unlink(missing_ok=True)
        _remove_upload_artifacts(stored, session_id)
        _remove_upload_manifest(manifest_path)
        raise

    try:
        return _finish_create(
            db, user_id=user_id, name=name, source_type="upload", source_path=str(stored),
            df=df, target_column=target_column, notes=notes, forced_id=session_id,
            original_filename=safe_filename,
            upload_idempotency_key=idempotency_key,
            upload_request_hash=request_hash,
            cleanup_on_db_error=idempotency_key is None,
        )
    except Exception:
        if idempotency_key is not None and request_hash is not None:
            try:
                db.rollback()
                existing = _existing_upload_for_key(
                    db,
                    user_id=user_id,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                )
            except UploadIdempotencyConflict:
                try:
                    own_session = db.get(SessionModel, session_id)
                except Exception:
                    own_session = True
                if own_session is None:
                    _remove_upload_artifacts(stored, session_id)
                    _remove_upload_manifest(manifest_path)
                raise
            except Exception:
                # Keep artifacts and their durable marker until the DB can decide.
                logger.warning("Could not resolve the outcome of an upload commit")
                raise
            if existing is not None:
                if existing.id != session_id:
                    _remove_upload_artifacts(stored, session_id)
                _remove_upload_manifest(manifest_path)
                return existing
        _remove_upload_artifacts(stored, session_id)
        _remove_upload_manifest(manifest_path)
        raise

    _remove_upload_manifest(manifest_path)
    return obj


def _clear_committed_upload_manifest(
    *,
    idempotency_key: str,
    request_hash: str,
    user_id: str,
    session_id: str,
) -> None:
    path = _manifest_path(idempotency_key)
    if not path.exists():
        return
    try:
        manifest = _read_upload_manifest(path, _operation_key_hash(idempotency_key))
    except UploadRecoveryError:
        return
    if (
        manifest["idempotency_key"] == idempotency_key
        and manifest["request_hash"] == request_hash
        and manifest["user_id"] == user_id
        and manifest["session_id"] == session_id
    ):
        _remove_upload_manifest(path)


def _finish_create(
    db: DBSession, *, user_id: str, name: str, source_type: str, source_path: str,
    df: Any, target_column: str | None, notes: str | None,
    original_filename: str,
    source_metadata: dict[str, Any] | None = None,
    forced_id: str | None = None,
    upload_idempotency_key: str | None = None,
    upload_request_hash: str | None = None,
    cleanup_on_db_error: bool = True,
    commit: bool = True,
) -> SessionModel:
    """Common finishing logic: cache pickle + create DB row."""
    # Serialize successful dataset persistence with account deactivation. A
    # long-running import may finish parsing after deactivation, but it cannot
    # create new owned data once the account is inactive.
    lock_active_user(db, user_id)
    session_id = forced_id or str(uuid.uuid4())
    sdir = _session_dir(session_id)
    
    # Save the raw dataset
    try:
        df.to_pickle(sdir / "raw.pkl")
    except Exception:
        shutil.rmtree(sdir, ignore_errors=True)
        raise

    meta = describe(df)
    meta["original_filename"] = original_filename
    if source_metadata:
        meta.update(_clean_json(source_metadata))
    # Clean the sample rows to remove NaN values before saving to PostgreSQL
    sample_data = df.head(5).to_dict(orient="records")
    meta["sample_rows"] = _clean_json(sample_data)

    try:
        obj = create_session(
            db,
            commit=commit,
            id=session_id,
            user_id=user_id,
            name=name,
            source_type=source_type,
            source_path=source_path,
            target_column=target_column,
            status="created",
            dataset_meta=meta,
            notes=notes,
            upload_idempotency_key=upload_idempotency_key,
            upload_request_hash=upload_request_hash,
        )
        logger.info("Session created: %s by user %s (%d rows)", session_id, user_id, len(df))
        return obj
    except Exception:
        if cleanup_on_db_error:
            shutil.rmtree(sdir, ignore_errors=True)
        raise


def persist_legacy_analysis_dataset(
    db: DBSession,
    *,
    session_id: str,
    df: Any,
) -> SessionModel:
    """Populate the owned session created for a legacy analysis task."""
    session = db.get(SessionModel, session_id)
    if session is None:
        raise ValueError("The analysis session is no longer available.")

    session_dir = _session_dir(session_id)
    df.to_pickle(session_dir / "raw.pkl")
    metadata = describe(df)
    prior_metadata = session.dataset_meta if isinstance(session.dataset_meta, dict) else {}
    original_filename = prior_metadata.get("original_filename")
    if original_filename:
        metadata["original_filename"] = original_filename
    metadata["sample_rows"] = _clean_json(df.head(5).to_dict(orient="records"))
    session.dataset_meta = _clean_json(metadata)
    session.status = "running"
    db.commit()
    db.refresh(session)
    return session
def create_session_from_kaggle(
    db: DBSession, *, user_id: str, name: str, kaggle_ref: str,
    target_column: str | None = None, notes: str | None = None,
) -> SessionModel:
    """Create a session by downloading a dataset from Kaggle."""
    name = normalize_session_name(name)
    normalized_reference = normalize_kaggle_reference(kaggle_ref)
    session_id = str(uuid.uuid4())
    dest_dir = _session_dir(session_id) / "kaggle_download"
    
    try:
        connector = KaggleConnector()
        provenance = connector.download_to_staging(normalized_reference, dest_dir)
        file_path = Path(provenance["file_path"])
        
        # Read the downloaded file
        df = load_from_path(file_path)
        
        # Create the session
        obj = _finish_create(
            db, user_id=user_id, name=name, source_type="kaggle", source_path=str(file_path),
            df=df, target_column=target_column, notes=notes, forced_id=session_id,
            original_filename=file_path.name, commit=False
        )
        
        # Save provenance
        from app.db.models import DatasetSource
        ds = DatasetSource(
            session_id=session_id,
            provider=provenance["provider"],
            source_id=provenance["source_id"],
            license=provenance["license"],
        )
        db.add(ds)
        db.commit()
        db.refresh(obj)
        
        return obj
    except Exception as exc:
        db.rollback()
        try:
            committed = db.get(SessionModel, session_id)
        except Exception as lookup_exc:
            logger.warning(
                "Kaggle import outcome is uncertain (error_type=%s)",
                type(lookup_exc).__name__,
            )
            raise
        if committed is None:
            shutil.rmtree(SESSIONS_DIR / session_id, ignore_errors=True)
        else:
            # The commit may have succeeded before its acknowledgement was lost.
            # Keep the files and return the committed dataset on the safe retry path.
            logger.warning("Kaggle import commit acknowledgement was unavailable")
            return committed
        logger.warning("Kaggle download failed (error_type=%s)", type(exc).__name__)
        raise
