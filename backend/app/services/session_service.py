"""
Session orchestration: create a session, load the dataset, persist it.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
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
from sqlalchemy import String, cast, func, or_, select, text
from sqlalchemy.orm import Session as DBSession

from app.core.artifact_signing import publish_signed_artifact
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
from app.core.source_url import safe_source_url, sanitize_source_path
from app.db.crud import create_session
from app.db.models import (
    AnalysisRun,
    AuditLog,
    AnalysisPlan,
    Artifact,
    DatasetSource,
    Experiment,
    Message,
    ModelVersion,
    Operation,
    PredictionHistoryModelResult,
    PredictionHistoryOperation,
    RunEvent,
    Session as SessionModel,
    SessionRecentUsage,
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


class DatasetQuotaExceeded(Exception):
    """The owner already holds the configured maximum number of datasets
    or stored bytes (mapped to HTTP 429 by the sessions routes)."""


class SessionNotFound(Exception):
    """The requested session does not exist for the authenticated owner."""


class SessionMutationConflict(Exception):
    """The session has active work or dependent history that must be preserved."""

    def __init__(self, code: str, details: dict[str, Any] | None = None):
        super().__init__(code)
        self.code = code
        self.details = details or {}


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
    if _is_link_like(Path(settings.STORAGE_DIR)):
        raise SessionStorageUnsafe
    storage_root = Path(settings.STORAGE_DIR).resolve(strict=False)
    sessions_candidate = Path(settings.STORAGE_DIR) / "sessions"
    session_dir: Path | None = None
    sessions_root: Path | None = None
    if _is_link_like(sessions_candidate):
        raise SessionStorageUnsafe
    sessions_root = sessions_candidate.resolve(strict=False)
    try:
        sessions_root.relative_to(storage_root)
    except ValueError as exc:
        raise SessionStorageUnsafe from exc
    session_dir = sessions_root / session.id
    if sessions_candidate.exists():
        if _is_link_like(session_dir):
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
        if _is_link_like(upload_candidate):
            raise SessionStorageUnsafe
        upload_root = upload_candidate.resolve(strict=False)
        try:
            upload_root.relative_to(storage_root)
        except ValueError as exc:
            raise SessionStorageUnsafe from exc
        suffix = Path(session.source_path).suffix.lower()
        expected = upload_root / f"{session.id}{suffix}"
        supplied = Path(session.source_path)
        if (
            suffix not in SUPPORTED_EXTENSIONS
            or _is_link_like(supplied)
            or supplied.resolve(strict=False) != expected.resolve(strict=False)
        ):
            raise SessionStorageUnsafe
        if supplied.exists():
            if not supplied.is_file() or _component_is_symlink(supplied, storage_root):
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
    for tombstone, _original in moves:
        try:
            if tombstone.is_dir() and not _is_link_like(tombstone):
                shutil.rmtree(tombstone)
            elif tombstone.exists() and not _is_link_like(tombstone):
                tombstone.unlink()
        except OSError as exc:
            logger.warning(
                "Session storage cleanup is pending (error_type=%s)",
                type(exc).__name__,
            )
        pending = pending or tombstone.exists()
    return pending


_ACTIVE_SESSION_STATUSES = {"pending", "processing", "running", "cancelling"}
_ARTIFACT_PATH_META_KEYS = {
    "pdf_path", "html_path", "metadata_path", "notebook_path", "cleaned_data_path",
    "figure_path", "output_path",
}


def _is_link_like(path: Path) -> bool:
    junction_check = getattr(os.path, "isjunction", None)
    return path.is_symlink() or bool(junction_check and junction_check(path))


def _configured_owned_roots(storage_root: Path) -> tuple[dict[str, Path], list[str]]:
    roots: dict[str, Path] = {}
    unsafe: list[str] = []
    if _is_link_like(Path(settings.STORAGE_DIR)):
        unsafe.append("Configured application storage root is a symbolic link")
    for label, configured in (
        ("sessions", Path(settings.STORAGE_DIR) / "sessions"),
        ("uploads", Path(settings.UPLOAD_DIR)),
        ("reports", Path(settings.REPORT_DIR)),
        ("models", Path(settings.MODEL_DIR)),
        ("figures", Path(settings.FIGURE_DIR)),
    ):
        if _is_link_like(configured):
            unsafe.append(f"Configured {label} storage root is a symbolic link")
            continue
        resolved = configured.resolve(strict=False)
        try:
            resolved.relative_to(storage_root)
        except ValueError:
            # An external configured root is not considered owned storage for
            # destructive cleanup, even if a database row points into it.
            roots[label] = resolved
            continue
        roots[label] = resolved
    return roots, unsafe


def _path_inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _component_is_symlink(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    current = root
    if _is_link_like(current):
        return True
    for part in relative.parts:
        current = current / part
        if _is_link_like(current):
            return True
    return False


def _artifact_path_values(artifact: Artifact) -> list[str]:
    values = [artifact.file_path]
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    for key, value in meta.items():
        if key not in _ARTIFACT_PATH_META_KEYS:
            continue
        if isinstance(value, str) and value:
            values.append(value)
        elif isinstance(value, list):
            values.extend(item for item in value if isinstance(item, str) and item)
    return list(dict.fromkeys(values))


def _resolve_owned_file(
    value: str,
    *,
    storage_root: Path,
    roots: dict[str, Path],
    session_dir: Path | None,
) -> tuple[Path | None, str | None]:
    try:
        supplied = Path(value)
        if not supplied.is_absolute():
            return None, "is not an absolute storage reference"
        resolved = supplied.resolve(strict=False)
    except (OSError, RuntimeError, TypeError, ValueError):
        return None, "could not be resolved safely"

    allowed = False
    allowed_root: Path | None = None
    if session_dir is not None and _path_inside(resolved, session_dir):
        allowed = True
        allowed_root = session_dir
    else:
        for label in ("reports", "models", "figures"):
            root = roots.get(label)
            if root is None or not _path_inside(root, storage_root):
                continue
            if _path_inside(resolved, root):
                allowed = True
                allowed_root = root
                break
    if not allowed or allowed_root is None:
        return None, "is outside the session's approved storage roots"
    if _component_is_symlink(supplied, allowed_root):
        return None, "contains a symbolic link"
    if resolved.exists() and not resolved.is_file():
        return None, "does not refer to a regular file"
    try:
        resolved.relative_to(storage_root)
    except ValueError:
        return None, "is outside application storage"
    return resolved, None


def _session_directory_files(session_dir: Path | None) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    unsafe: list[str] = []
    if session_dir is None or not session_dir.exists():
        return files, unsafe
    if _is_link_like(session_dir) or not session_dir.is_dir():
        return files, ["Session storage directory is not a safe directory"]
    for current, directories, filenames in os.walk(session_dir, followlinks=False):
        current_path = Path(current)
        for name in list(directories):
            candidate = current_path / name
            if _is_link_like(candidate):
                unsafe.append(f"Session storage contains a symbolic link: {candidate.relative_to(session_dir).as_posix()}")
                directories.remove(name)
        for name in filenames:
            candidate = current_path / name
            if _is_link_like(candidate):
                unsafe.append(f"Session storage contains a symbolic link: {candidate.relative_to(session_dir).as_posix()}")
            elif candidate.is_file():
                files.append(candidate.resolve(strict=True))
    return files, unsafe


def _path_reference_set(
    db: DBSession, session_id: str, candidates: set[Path]
) -> set[Path]:
    """Which of ``candidates`` are referenced by *other* sessions (P-03).

    The old implementation materialized every session/artifact/model
    path on the platform for each deletion preview. This queries only
    for the candidate paths of the session being previewed: exact
    matches (indexed columns) plus a basename-suffix fallback so a
    stored non-normalized absolute variant of the same file is still
    caught after resolution. Artifact meta paths are matched by a
    basename containment filter on the JSON text, then verified
    exactly in Python. Work is bounded by this session's file count,
    never by total platform size.
    """
    referenced: set[Path] = set()
    if not candidates:
        return referenced
    candidate_strings = sorted({str(path) for path in candidates})
    basenames = sorted({path.name for path in candidates if path.name})

    # The basename fallback is a safety net for non-normalized stored
    # variants; with thousands of distinct names (large image
    # session) the exact indexed IN match is the bounded path.
    use_basename_fallback = len(basenames) <= 200

    def _suffix_conditions(column):
        if not use_basename_fallback:
            return []
        conditions = []
        for name in basenames:
            escaped = (
                name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            conditions.append(column.like(f"%/{escaped}", escape="\\"))
        return conditions

    def _record(value) -> None:
        try:
            if isinstance(value, str) and Path(value).is_absolute():
                resolved = Path(value).resolve(strict=False)
                if resolved in candidates:
                    referenced.add(resolved)
        except (OSError, RuntimeError, TypeError, ValueError):
            return

    # Chunk IN lists so a large image session cannot build one
    # unbounded SQL statement.
    for start in range(0, len(candidate_strings), 500):
        chunk = candidate_strings[start:start + 500]
        for (value,) in db.execute(
            select(SessionModel.source_path).where(
                SessionModel.id != session_id,
                or_(
                    SessionModel.source_path.in_(chunk),
                    *_suffix_conditions(SessionModel.source_path),
                ),
            )
        ):
            _record(value)
        for (value,) in db.execute(
            select(ModelVersion.artifact_uri)
            .join(Experiment, Experiment.id == ModelVersion.experiment_id)
            .where(
                Experiment.session_id != session_id,
                or_(
                    ModelVersion.artifact_uri.in_(chunk),
                    *_suffix_conditions(ModelVersion.artifact_uri),
                ),
            )
        ):
            _record(value)
        meta_conditions = [
            cast(Artifact.meta, String).like(
                "%" + name.replace("%", "\\%").replace("_", "\\_") + "%",
                escape="\\",
            )
            for name in (basenames if use_basename_fallback else [])
        ]
        for artifact in db.scalars(
            select(Artifact).where(
                Artifact.session_id != session_id,
                or_(
                    Artifact.file_path.in_(chunk),
                    *_suffix_conditions(Artifact.file_path),
                    *meta_conditions,
                ),
            )
        ):
            for value in _artifact_path_values(artifact):
                _record(value)
        if referenced == candidates:
            break
    return referenced


def _build_session_deletion_preview(db: DBSession, session: SessionModel) -> dict[str, Any]:
    storage_root = Path(settings.STORAGE_DIR).resolve(strict=False)
    roots, unsafe = _configured_owned_roots(storage_root)
    try:
        sessions_root, session_dir, _upload_root, upload_source = _safe_session_storage_paths(session)
    except SessionStorageUnsafe:
        unsafe.append("A configured dataset storage path cannot be verified safely")
        sessions_root = roots.get("sessions")
        session_dir = sessions_root / session.id if sessions_root is not None else None
        upload_source = None
    if sessions_root is not None and session_dir is not None:
        try:
            session_dir.resolve(strict=False).relative_to(sessions_root)
        except ValueError:
            unsafe.append("Session storage directory is outside the sessions storage root")

    session_files, directory_unsafe = _session_directory_files(session_dir)
    unsafe.extend(directory_unsafe)
    runs = list(db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.session_id == session.id, AnalysisRun.requested_by == session.user_id)
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.asc())
    ))
    experiments = list(db.scalars(
        select(Experiment).where(Experiment.session_id == session.id)
        .order_by(Experiment.created_at.desc(), Experiment.id.asc())
    ))
    models = list(db.scalars(
        select(ModelVersion)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .where(Experiment.session_id == session.id)
        .order_by(ModelVersion.created_at.desc(), ModelVersion.id.asc())
    ))
    artifacts = list(db.scalars(
        select(Artifact).where(Artifact.session_id == session.id)
        .order_by(Artifact.created_at.desc(), Artifact.id.asc())
    ))

    model_paths: list[Path] = []
    model_preview: list[dict[str, Any]] = []
    for model in models:
        path, path_error = _resolve_owned_file(
            model.artifact_uri,
            storage_root=storage_root,
            roots=roots,
            session_dir=session_dir,
        )
        if path_error:
            unsafe.append(f"Model version {model.id} artifact {path_error}")
        elif path is not None:
            model_paths.append(path)
        model_preview.append({
            "id": model.id,
            "model_name": model.model_name,
            "version": model.version,
            "artifact_available": bool(path is not None and path.is_file()),
        })

    external_paths: dict[Path, set[str]] = {}
    artifact_preview: list[dict[str, Any]] = []
    artifact_resolved_paths: list[list[Path]] = []
    for artifact in artifacts:
        resolved_paths: list[Path] = []
        primary_path: Path | None = None
        for index, value in enumerate(_artifact_path_values(artifact)):
            path, path_error = _resolve_owned_file(
                value,
                storage_root=storage_root,
                roots=roots,
                session_dir=session_dir,
            )
            if path_error:
                unsafe.append(f"Artifact {artifact.id} {path_error}")
                continue
            if path is None:
                continue
            resolved_paths.append(path)
            if index == 0:
                primary_path = path
            if session_dir is None or not _path_inside(path, session_dir):
                external_paths.setdefault(path, set()).add(artifact.id)
        primary_path = primary_path or (resolved_paths[0] if resolved_paths else None)
        artifact_resolved_paths.append(resolved_paths)
        size = None
        if primary_path is not None and primary_path.is_file():
            try:
                size = primary_path.stat().st_size
            except OSError:
                pass
        meta = artifact.meta if isinstance(artifact.meta, dict) else {}
        artifact_preview.append({
            "id": artifact.id,
            "artifact_type": artifact.artifact_type,
            "name": primary_path.relative_to(storage_root).as_posix() if primary_path else Path(artifact.file_path).name,
            "run_id": meta.get("run_id") if isinstance(meta.get("run_id"), str) else None,
            "size_bytes": size,
            "shared_with_other_sessions": False,  # filled below (P-03)
        })

    # Candidate-scoped cross-reference check (P-03): only this
    # session's own files can be shared or block deletion.
    candidates: set[Path] = set(session_files)
    candidates.update(model_paths)
    candidates.update(external_paths)
    for resolved_paths in artifact_resolved_paths:
        candidates.update(resolved_paths)
    if upload_source is not None:
        try:
            candidates.add(upload_source.resolve(strict=False))
        except (OSError, RuntimeError):
            pass
    other_references = _path_reference_set(db, session.id, candidates)
    for preview_row, resolved_paths in zip(
        artifact_preview, artifact_resolved_paths, strict=False
    ):
        preview_row["shared_with_other_sessions"] = any(
            path in other_references for path in resolved_paths
        )
    for path in other_references:
        if session_dir is not None and _path_inside(path, session_dir):
            unsafe.append("A file inside this session directory is also referenced by another session")

    blocking_runs = [run for run in runs if str(run.status).casefold() in ACTIVE_RUN_STATUSES]
    active_session_status = (
        session.status if str(session.status).casefold() in _ACTIVE_SESSION_STATUSES else None
    )
    model_ids = [model.id for model in models]
    preserved_history_count = 0
    if model_ids:
        preserved_history_count = int(db.scalar(
            select(func.count(PredictionHistoryModelResult.id))
            .join(
                PredictionHistoryOperation,
                PredictionHistoryOperation.id == PredictionHistoryModelResult.operation_id,
            )
            .where(
                PredictionHistoryOperation.user_id == session.user_id,
                PredictionHistoryModelResult.model_version_ref.in_(model_ids),
            )
        ) or 0)

    direct_paths: dict[Path, bool] = {}
    if upload_source is not None:
        source_path = upload_source.resolve(strict=True)
        direct_paths[source_path] = source_path in other_references
    for path, _artifact_ids in external_paths.items():
        direct_paths[path] = path in other_references
    for path in model_paths:
        if session_dir is None or not _path_inside(path, session_dir):
            direct_paths[path] = path in other_references

    file_details: dict[Path, bool] = {path: False for path in session_files}
    file_details.update(direct_paths)
    storage_files: list[dict[str, Any]] = []
    for path, shared in sorted(file_details.items(), key=lambda row: row[0].as_posix()):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(storage_root).as_posix()
            size = path.stat().st_size
        except (OSError, ValueError):
            unsafe.append("A registered file could not be inspected safely")
            continue
        storage_files.append({
            "name": relative,
            "size_bytes": size,
            "shared_with_other_sessions": shared,
        })

    counts = {
        "dataset_sources": int(db.scalar(select(func.count(DatasetSource.id)).where(DatasetSource.session_id == session.id)) or 0),
        "recent_usage_entries": int(db.scalar(
            select(func.count(SessionRecentUsage.session_id)).where(
                SessionRecentUsage.session_id == session.id,
                SessionRecentUsage.user_id == session.user_id,
            )
        ) or 0),
        "messages": int(db.scalar(select(func.count(Message.id)).where(Message.session_id == session.id)) or 0),
        "operations": int(db.scalar(select(func.count(Operation.id)).where(Operation.session_id == session.id)) or 0),
        "run_events": int(db.scalar(
            select(func.count(RunEvent.id)).join(AnalysisRun, AnalysisRun.id == RunEvent.run_id)
            .where(AnalysisRun.session_id == session.id)
        ) or 0),
        "analysis_plans": int(db.scalar(
            select(func.count(AnalysisPlan.id)).join(AnalysisRun, AnalysisRun.id == AnalysisPlan.run_id)
            .where(AnalysisRun.session_id == session.id)
        ) or 0),
    }
    safe_unsafe = sorted(set(unsafe))
    preview: dict[str, Any] = {
        "session": {
            "id": session.id,
            "name": session.name,
            "source_type": session.source_type,
            "status": session.status,
            "archived_at": session.archived_at,
        },
        "runs": [
            {"id": run.id, "status": run.status, "current_step": run.current_step, "created_at": run.created_at}
            for run in runs
        ],
        "blocking_runs": [
            {"id": run.id, "status": run.status, "current_step": run.current_step, "created_at": run.created_at}
            for run in blocking_runs
        ],
        "experiments": [
            {"id": item.id, "name": item.name, "run_id": item.run_id, "created_at": item.created_at}
            for item in experiments
        ],
        "model_versions": model_preview,
        "artifacts": artifact_preview,
        "storage_files": storage_files,
        "record_counts": counts,
        "preserved_prediction_history_count": preserved_history_count,
        "unsafe_storage_paths": safe_unsafe,
        "active_session_status": active_session_status,
        "safe_to_delete": not safe_unsafe,
        "can_delete": not safe_unsafe and not blocking_runs and active_session_status is None,
        "confirmation_phrase": f"DELETE {session.id}",
    }
    fingerprint_payload = json.dumps(
        preview,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda value: value.isoformat() if hasattr(value, "isoformat") else str(value),
    )
    preview["dependency_fingerprint"] = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
    move_paths: list[Path] = []
    if session_dir is not None and session_dir.exists():
        move_paths.append(session_dir)
    move_paths.extend(
        path for path, shared in direct_paths.items()
        if not shared and (session_dir is None or not _path_inside(path, session_dir))
    )
    # A session directory move owns all its children, including its registered model files.
    unique_paths = list(dict.fromkeys(move_paths))
    return {"preview": preview, "move_paths": unique_paths}


def preview_owned_session_deletion(
    db: DBSession, *, session_id: str, user_id: str
) -> dict[str, Any]:
    canonical_id = _canonical_session_id(session_id)
    session = db.scalars(
        select(SessionModel).where(
            SessionModel.id == canonical_id,
            SessionModel.user_id == user_id,
        )
    ).first()
    if session is None:
        raise SessionNotFound
    return _build_session_deletion_preview(db, session)["preview"]


def archive_owned_session(db: DBSession, *, session_id: str, user_id: str) -> SessionModel:
    canonical_id = _canonical_session_id(session_id)
    session = db.scalars(
        select(SessionModel)
        .where(SessionModel.id == canonical_id, SessionModel.user_id == user_id)
        .with_for_update()
    ).first()
    if session is None:
        raise SessionNotFound
    if session.archived_at is None:
        from datetime import datetime, timezone

        session.archived_at = datetime.now(timezone.utc)
    try:
        db.commit()
        db.refresh(session)
    except Exception as exc:
        db.rollback()
        raise SessionMutationUnavailable from exc
    return session


def restore_owned_session(db: DBSession, *, session_id: str, user_id: str) -> SessionModel:
    canonical_id = _canonical_session_id(session_id)
    session = db.scalars(
        select(SessionModel)
        .where(SessionModel.id == canonical_id, SessionModel.user_id == user_id)
        .with_for_update()
    ).first()
    if session is None:
        raise SessionNotFound
    session.archived_at = None
    try:
        db.commit()
        db.refresh(session)
    except Exception as exc:
        db.rollback()
        raise SessionMutationUnavailable from exc
    return session


def rename_owned_session(
    db: DBSession, *, session_id: str, user_id: str, name: str,
    notes: str | None = None, update_notes: bool = False,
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
    if update_notes:
        session.notes = notes
    try:
        db.commit()
        db.refresh(session)
    except Exception as exc:
        db.rollback()
        raise SessionMutationUnavailable from exc
    return session


def _deletion_manifest_directory(*, create: bool) -> Path:
    storage_root = Path(settings.STORAGE_DIR).resolve(strict=False)
    if _is_link_like(Path(settings.STORAGE_DIR)):
        raise SessionStorageUnsafe
    marker_dir = storage_root / ".session-deletions"
    if _is_link_like(marker_dir):
        raise SessionStorageUnsafe
    if create:
        marker_dir.mkdir(parents=True, exist_ok=True)
    if marker_dir.exists():
        try:
            marker_dir.resolve(strict=True).relative_to(storage_root)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SessionStorageUnsafe from exc
    return marker_dir


def _write_session_deletion_manifest(
    *, session_id: str, token: str, entries: list[dict[str, str]]
) -> Path:
    marker_dir = _deletion_manifest_directory(create=True)
    manifest_path = marker_dir / f"{session_id}-{token}.json"
    payload = {"version": 1, "session_id": session_id, "token": token, "entries": entries}
    fd, temporary_name = tempfile.mkstemp(prefix=".deletion-manifest-", suffix=".part", dir=marker_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, separators=(",", ":"))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, manifest_path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return manifest_path


def _relative_storage_path(storage_root: Path, value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise SessionStorageUnsafe
    relative = Path(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise SessionStorageUnsafe
    candidate = storage_root.joinpath(*relative.parts)
    try:
        candidate.resolve(strict=False).relative_to(storage_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SessionStorageUnsafe from exc
    return candidate


def _read_session_deletion_manifest(path: Path, storage_root: Path) -> tuple[str, list[tuple[Path, Path]]] | None:
    try:
        if _is_link_like(path) or not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        session_id = data.get("session_id")
        token = data.get("token")
        if (
            not isinstance(session_id, str)
            or _canonical_session_id(session_id) != session_id
            or not isinstance(token, str)
            or len(token) != 32
            or any(char not in "0123456789abcdef" for char in token)
            or path.name != f"{session_id}-{token}.json"
            or not isinstance(data.get("entries"), list)
        ):
            return None
        entries: list[tuple[Path, Path]] = []
        for entry in data["entries"]:
            if not isinstance(entry, dict):
                return None
            original = _relative_storage_path(storage_root, entry.get("original"))
            tombstone = _relative_storage_path(storage_root, entry.get("tombstone"))
            if _is_link_like(tombstone):
                return None
            entries.append((tombstone, original))
        return session_id, entries
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
        SessionNotFound,
        SessionStorageUnsafe,
    ):
        return None


def _recover_session_deletion_manifest(
    db: DBSession, manifest_path: Path, storage_root: Path
) -> bool:
    parsed = _read_session_deletion_manifest(manifest_path, storage_root)
    if parsed is None:
        return False
    session_id, moves = parsed
    try:
        owner_session = db.scalars(
            select(SessionModel).where(SessionModel.id == session_id).with_for_update()
        ).first()
    except Exception as exc:
        db.rollback()
        logger.warning("Dataset deletion recovery deferred (error_type=%s)", type(exc).__name__)
        return False

    complete = True
    for tombstone, original in moves:
        try:
            if not tombstone.exists():
                continue
            resolved = tombstone.resolve(strict=True)
            resolved.relative_to(storage_root)
            if _is_link_like(tombstone):
                complete = False
                continue
            if owner_session is not None:
                if original.exists() or _is_link_like(original):
                    complete = False
                    continue
                original.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tombstone, original)
            elif tombstone.is_dir():
                shutil.rmtree(tombstone)
            else:
                tombstone.unlink()
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Dataset deletion recovery remains pending (error_type=%s)", type(exc).__name__)
            complete = False
    if complete:
        try:
            manifest_path.unlink(missing_ok=True)
        except OSError:
            complete = False
    return complete


def _manifest_entries_for_moves(
    paths: list[Path], *, storage_root: Path, session_id: str, token: str
) -> tuple[list[dict[str, str]], list[tuple[Path, Path]]]:
    entries: list[dict[str, str]] = []
    moves: list[tuple[Path, Path]] = []
    for index, original in enumerate(paths):
        if _is_link_like(original):
            raise SessionStorageUnsafe
        if not original.exists():
            continue
        try:
            resolved = original.resolve(strict=True)
            resolved.relative_to(storage_root)
            if _component_is_symlink(original, storage_root):
                raise SessionStorageUnsafe
            original_relative = resolved.relative_to(storage_root)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SessionStorageUnsafe from exc
        tombstone = original.parent / f".dataset-delete-{session_id}-{token}-{index}"
        if tombstone.exists() or _is_link_like(tombstone):
            raise SessionStorageUnsafe
        try:
            tombstone_relative = tombstone.relative_to(storage_root)
        except ValueError as exc:
            raise SessionStorageUnsafe from exc
        entries.append({
            "original": original_relative.as_posix(),
            "tombstone": tombstone_relative.as_posix(),
        })
        moves.append((tombstone, original))
    return entries, moves


def _remove_deletion_manifest(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Dataset deletion manifest cleanup is pending (error_type=%s)", type(exc).__name__)


def delete_owned_session(
    db: DBSession,
    *,
    session_id: str,
    user_id: str,
    confirmation_phrase: str,
    dependency_fingerprint: str,
) -> tuple[bool, int]:
    """Delete an owner session after a locked, confirmed dependency recheck."""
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
    context = _build_session_deletion_preview(db, session)
    preview = context["preview"]
    if not hmac.compare_digest(str(dependency_fingerprint), preview["dependency_fingerprint"]):
        raise SessionMutationConflict("stale_preview")
    if not hmac.compare_digest(str(confirmation_phrase), preview["confirmation_phrase"]):
        raise SessionMutationConflict("confirmation")
    if preview["unsafe_storage_paths"]:
        raise SessionStorageUnsafe
    if preview["blocking_runs"]:
        raise SessionMutationConflict(
            "active_runs",
            {"runs": preview["blocking_runs"]},
        )
    if preview["active_session_status"] is not None:
        raise SessionMutationConflict(
            "active_session",
            {"status": preview["active_session_status"]},
        )

    storage_root = Path(settings.STORAGE_DIR).resolve(strict=False)
    token = uuid.uuid4().hex
    moves: list[tuple[Path, Path]] = []
    manifest_path: Path | None = None
    try:
        entries, moves = _manifest_entries_for_moves(
            context["move_paths"],
            storage_root=storage_root,
            session_id=canonical_id,
            token=token,
        )
        manifest_path = _write_session_deletion_manifest(
            session_id=canonical_id,
            token=token,
            entries=entries,
        )
        for tombstone, original in moves:
            os.replace(original, tombstone)
        db.delete(session)
        db.commit()
    except Exception as exc:
        try:
            db.rollback()
            remaining = db.get(SessionModel, canonical_id)
        except Exception as lookup_exc:
            raise SessionMutationUnavailable from lookup_exc
        if remaining is not None:
            restored = _restore_session_deletion_moves(moves)
            if restored and manifest_path is not None:
                _remove_deletion_manifest(manifest_path)
            raise SessionMutationUnavailable from exc
        # A commit acknowledgement may be lost after the row was removed.
        # In that case, keep the deletion outcome and finish cleanup safely.
    pending = _cleanup_session_deletion_moves(moves)
    if not pending and manifest_path is not None:
        _remove_deletion_manifest(manifest_path)
    return pending, int(preview["preserved_prediction_history_count"])


def reconcile_session_deletion_storage(db: DBSession) -> None:
    """Recover lifecycle tombstones and legacy deletion markers on a later library load."""
    storage_candidate = Path(settings.STORAGE_DIR)
    if not _is_link_like(storage_candidate) and storage_candidate.is_dir():
        storage_root = storage_candidate.resolve(strict=True)
        marker_dir = storage_root / ".session-deletions"
        if marker_dir.is_dir() and not _is_link_like(marker_dir):
            for manifest_path in marker_dir.glob("*.json"):
                if _is_link_like(manifest_path):
                    continue
                _recover_session_deletion_manifest(db, manifest_path, storage_root)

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
                        SessionModel.user_id == manifest["user_id"],
                        SessionModel.upload_idempotency_key == manifest["idempotency_key"],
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
            SessionModel.user_id == user_id,
            SessionModel.upload_idempotency_key == idempotency_key,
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
    # Quota headroom before downloading/analysing (CR2-12).
    assert_storage_headroom(db, user_id)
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
        db, user_id=user_id, name=name, source_type="url",
        # Never persist credentials/signed query strings; the dataset
        # itself is cached locally, provenance keeps host/path only.
        source_path=safe_source_url(url),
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


def _counted_file_bytes(path: Path, seen: set[str]) -> int:
    """Size of one regular, non-symlink file; 0 for anything else/dupes."""
    try:
        if path.is_symlink() or not path.is_file():
            return 0
        key = str(path.resolve(strict=True))
        if key in seen:
            return 0
        seen.add(key)
        return int(path.stat().st_size)
    except OSError:
        return 0


def _counted_tree_bytes(root: Path, seen: set[str]) -> int:
    """Recursive size of regular files under root, never following links."""
    total = 0
    try:
        if root.is_symlink() or not root.is_dir():
            return 0
    except OSError:
        return 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Prune symlinked directories so usage cannot escape the tree.
        dirnames[:] = [
            name for name in dirnames if not (Path(dirpath) / name).is_symlink()
        ]
        for name in filenames:
            total += _counted_file_bytes(Path(dirpath) / name, seen)
    return total


def _is_within(path: Path, roots: tuple[Path, ...]) -> bool:
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return False
    for root in roots:
        try:
            resolved.relative_to(root.resolve(strict=False))
            return True
        except (OSError, ValueError):
            continue
    return False


# TTL cache for the storage walk (CR2-12): quota checks and the quota
# endpoint used to walk every file the user owns on every call, under
# the user-row lock. The walk now runs at most once per TTL per user;
# writes through _finish_create adjust the cached value, and the
# exact incoming-bytes check still runs under the lock.
_storage_usage_cache: dict[str, tuple[float, int]] = {}
_storage_usage_lock = threading.Lock()


def invalidate_storage_usage(user_id: str) -> None:
    with _storage_usage_lock:
        _storage_usage_cache.pop(str(user_id), None)


def _adjust_storage_usage(user_id: str, delta: int) -> None:
    with _storage_usage_lock:
        entry = _storage_usage_cache.get(str(user_id))
        if entry is not None:
            _storage_usage_cache[str(user_id)] = (
                entry[0], max(0, entry[1] + delta)
            )


def assert_storage_headroom(db: DBSession, user_id: str) -> int:
    """Reject before downloading when the user is already full."""
    used = user_storage_usage_bytes(db, user_id)
    if used >= settings.MAX_STORAGE_BYTES_PER_USER:
        raise DatasetQuotaExceeded(
            "Storage quota reached "
            f"({used} of {settings.MAX_STORAGE_BYTES_PER_USER} bytes used). "
            "Delete an existing dataset before importing another."
        )
    return used


def user_storage_usage_bytes(
    db: DBSession, user_id: str, *, force: bool = False
) -> int:
    """Bytes currently stored for one user, as enforced by the quota.

    Counted (deduplicated by resolved path, symlinks never followed):
    every regular file under each owned session directory (raw dataset
    cache, run artifacts, notebooks, Kaggle downloads), the uploaded
    original file for upload sessions, and artifact files recorded in
    the DB that live under the configured storage/upload roots.

    Not counted: database rows/JSON metadata, Redis/Celery state,
    temporary upload staging files, files outside the configured
    storage roots, and artifacts a run creates *after* import (those
    are caught by the next import's check; see EXECUTION_STATUS).
    """
    ttl = settings.STORAGE_USAGE_CACHE_SECONDS
    if ttl > 0 and not force:
        with _storage_usage_lock:
            entry = _storage_usage_cache.get(str(user_id))
        if entry is not None and time.monotonic() - entry[0] < ttl:
            return entry[1]
    seen: set[str] = set()
    total = 0
    roots = (Path(settings.STORAGE_DIR), Path(settings.UPLOAD_DIR), Path(SESSIONS_DIR))
    rows = db.execute(
        select(SessionModel.id, SessionModel.source_path).where(
            SessionModel.user_id == user_id
        )
    ).all()
    for session_id, source_path in rows:
        total += _counted_tree_bytes(Path(SESSIONS_DIR) / str(session_id), seen)
        if source_path:
            candidate = Path(source_path)
            if _is_within(candidate, roots):
                total += _counted_file_bytes(candidate, seen)
    artifact_paths = db.scalars(
        select(Artifact.file_path)
        .join(SessionModel, Artifact.session_id == SessionModel.id)
        .where(SessionModel.user_id == user_id)
    ).all()
    for file_path in artifact_paths:
        if file_path:
            candidate = Path(file_path)
            if _is_within(candidate, roots):
                total += _counted_file_bytes(candidate, seen)
    if ttl > 0:
        with _storage_usage_lock:
            _storage_usage_cache[str(user_id)] = (time.monotonic(), total)
    return total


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
    source_path = sanitize_source_path(source_path)
    # Serialize successful dataset persistence with account deactivation. A
    # long-running import may finish parsing after deactivation, but it cannot
    # create new owned data once the account is inactive.
    lock_active_user(db, user_id)
    # The user-row lock above serializes concurrent imports for this owner,
    # so the count check and the insert below are atomic per user.
    owned = int(db.scalar(
        select(func.count(SessionModel.id)).where(SessionModel.user_id == user_id)
    ) or 0)
    if owned >= settings.MAX_DATASETS_PER_USER:
        raise DatasetQuotaExceeded(
            "Dataset quota reached. Delete an existing dataset before importing another."
        )
    # Byte quota, checked under the same user-row lock so concurrent
    # imports for this owner cannot both pass. The pre-check avoids
    # writing a cache for an already-full account; the exact check
    # after writing accounts for the real pickle/upload bytes.
    # BE-26: authoritative check under the user lock must not read the
    # process-local TTL cache (another process may have written since);
    # force a fresh walk. Pre-checks elsewhere may use the cache.
    existing_bytes = user_storage_usage_bytes(db, user_id, force=True)
    if existing_bytes >= settings.MAX_STORAGE_BYTES_PER_USER:
        raise DatasetQuotaExceeded(
            "Storage quota reached "
            f"({existing_bytes} of {settings.MAX_STORAGE_BYTES_PER_USER} bytes used). "
            "Delete an existing dataset before importing another."
        )
    session_id = forced_id or str(uuid.uuid4())
    sdir = _session_dir(session_id)

    # Save the raw dataset (temp -> sign -> atomic publish, BE-15)
    try:
        tmp_cache = sdir / f".raw-{uuid.uuid4().hex}.pkl"
        try:
            df.to_pickle(tmp_cache)
            publish_signed_artifact(
                tmp_cache, sdir / "raw.pkl", kind="dataset_cache",
                metadata={
                    "session_id": str(session_id),
                    "owner_id": str(user_id),
                },
            )
        finally:
            tmp_cache.unlink(missing_ok=True)
    except Exception:
        shutil.rmtree(sdir, ignore_errors=True)
        raise

    seen: set[str] = set()
    incoming_bytes = _counted_tree_bytes(sdir, seen)
    source_candidate = Path(source_path)
    roots = (Path(settings.STORAGE_DIR), Path(settings.UPLOAD_DIR), Path(SESSIONS_DIR))
    if _is_within(source_candidate, roots):
        incoming_bytes += _counted_file_bytes(source_candidate, seen)
    if existing_bytes + incoming_bytes > settings.MAX_STORAGE_BYTES_PER_USER:
        # Roll back only the new session directory; an uploaded original
        # outside it is removed by the upload caller's cleanup path.
        shutil.rmtree(sdir, ignore_errors=True)
        raise DatasetQuotaExceeded(
            "Storage quota reached "
            f"({existing_bytes + incoming_bytes} of "
            f"{settings.MAX_STORAGE_BYTES_PER_USER} bytes would be used). "
            "Delete an existing dataset before importing another."
        )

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
        _adjust_storage_usage(user_id, incoming_bytes)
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
    tmp_cache = session_dir / f".raw-{uuid.uuid4().hex}.pkl"
    try:
        df.to_pickle(tmp_cache)
        publish_signed_artifact(
            tmp_cache, session_dir / "raw.pkl", kind="dataset_cache",
            metadata={
                "session_id": str(session_id),
                "owner_id": str(session.user_id),
            },
        )
    finally:
        tmp_cache.unlink(missing_ok=True)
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
# Fresh-review M3: attempt reservations serialize per user. On
# PostgreSQL an advisory transaction lock does this across
# processes; SQLite has no advisory locks, so reservations also
# take this process lock (SQLite deployments are single-process
# here, mirroring the invite-registration lock in auth routes).
_KAGGLE_RESERVATION_LOCK = threading.Lock()
_KAGGLE_ATTEMPT_EVENT = "kaggle.shared_attempt"


def _kaggle_attempt_target(user_id: str) -> str:
    digest = hashlib.sha256(str(user_id).encode()).hexdigest()[:32]
    return f"kaggle:{digest}"


def assert_kaggle_shared_quota(db: DBSession, user_id: str) -> None:
    """Reserve one shared-Kaggle attempt against the daily cap (M3).

    Import uses server credentials, so one user must not be able to
    exhaust or get the operator account banned. Notebook handoff
    already uses the user's own token and is not capped here.

    Previously this only *counted successful sessions*: parallel
    imports all passed the check before any session existed, and
    failed downloads were free, so the shared account could be
    hammered without limit. It now atomically records the attempt
    in the existing audit-log table (schema-free ledger, hashed
    target, no dataset reference stored) and commits it before
    returning, so concurrent and failed attempts count exactly
    once. Callers must invoke this before staging any writes: the
    reservation owns its transaction boundary.

    Successful imports from before the ledger existed still count:
    sessions created before this user's first ledger row are added
    (later successes are already represented by their attempt row,
    so they are not double-counted).
    """
    from datetime import datetime, timedelta, timezone

    target = _kaggle_attempt_target(user_id)
    with _KAGGLE_RESERVATION_LOCK:
        try:
            if db.bind is not None and db.bind.dialect.name == "postgresql":
                db.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
                    {"key": f"kaggle-quota:{target}"},
                )
            since = datetime.now(timezone.utc) - timedelta(days=1)
            attempts = int(db.scalar(
                select(func.count(AuditLog.id)).where(
                    AuditLog.event == _KAGGLE_ATTEMPT_EVENT,
                    AuditLog.target == target,
                    AuditLog.created_at >= since,
                )
            ) or 0)
            first_attempt_at = db.scalar(
                select(func.min(AuditLog.created_at)).where(
                    AuditLog.event == _KAGGLE_ATTEMPT_EVENT,
                    AuditLog.target == target,
                )
            )
            # Compare in Python, not SQL: SQLite stores datetimes as
            # text and a bound datetime renders with microseconds,
            # so a session created in the same second as the first
            # attempt would compare as "before" it and double-count.
            # Only enough rows to reach the cap are needed.
            legacy_rows = db.scalars(
                select(SessionModel.created_at).where(
                    SessionModel.user_id == user_id,
                    SessionModel.source_type.in_(("kaggle", "image_kaggle")),
                    SessionModel.created_at >= since,
                ).limit(settings.KAGGLE_SHARED_MAX_PER_USER_PER_DAY)
            ).all()

            def _aware(value):
                if isinstance(value, str):
                    value = datetime.fromisoformat(value)
                if value.tzinfo is None:
                    value = value.replace(tzinfo=timezone.utc)
                return value

            legacy_successes = sum(
                1 for created in legacy_rows
                if first_attempt_at is None
                or _aware(created) < _aware(first_attempt_at)
            )
            if attempts + legacy_successes >= (
                settings.KAGGLE_SHARED_MAX_PER_USER_PER_DAY
            ):
                db.rollback()
                raise DatasetQuotaExceeded(
                    "Daily Kaggle import limit reached for the shared "
                    "account. Try again tomorrow or upload the dataset "
                    "file directly."
                )
            try:
                actor_id: str | None = str(uuid.UUID(str(user_id)))
            except (ValueError, TypeError, AttributeError):
                actor_id = None
            db.add(AuditLog(
                actor_user_id=actor_id,
                event=_KAGGLE_ATTEMPT_EVENT,
                target=target,
            ))
            db.commit()
        except DatasetQuotaExceeded:
            raise
        except Exception:
            db.rollback()
            raise


def create_session_from_kaggle(
    db: DBSession, *, user_id: str, name: str, kaggle_ref: str,
    target_column: str | None = None, notes: str | None = None,
) -> SessionModel:
    """Create a session by downloading a dataset from Kaggle."""
    name = normalize_session_name(name)
    normalized_reference = normalize_kaggle_reference(kaggle_ref)
    # Reject a full account before downloading, and cap the transfer
    # at the remaining quota (CR2-12).
    assert_kaggle_shared_quota(db, user_id)
    used = assert_storage_headroom(db, user_id)
    remaining = settings.MAX_STORAGE_BYTES_PER_USER - used
    session_id = str(uuid.uuid4())
    dest_dir = _session_dir(session_id) / "kaggle_download"

    try:
        connector = KaggleConnector()
        provenance = connector.download_to_staging(
            normalized_reference, dest_dir,
            max_bytes=min(
                settings.KAGGLE_MAX_DOWNLOAD_MB * 1024 * 1024, remaining
            ),
        )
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
