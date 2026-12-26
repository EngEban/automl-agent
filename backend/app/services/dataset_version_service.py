"""Shared immutable dataset versioning for tabular and image sessions."""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.source_url import sanitize_source_path, scrub_sensitive
from app.db.models import DatasetVersion, Session as SessionModel


class DatasetVersionError(ValueError):
    pass


def explicit_dataset_fingerprint(session: SessionModel) -> str | None:
    """Content fingerprint recorded in metadata, if one exists.

    Unlike the hash-of-metadata fallback in :func:`dataset_fingerprint`
    (which changes when unrelated metadata changes), an explicit
    fingerprint identifies the dataset content itself and is safe to
    compare against a stored version row.
    """
    meta = session.dataset_meta if isinstance(session.dataset_meta, dict) else {}
    image = meta.get("image") if isinstance(meta.get("image"), dict) else {}
    for candidate in (
        image.get("dataset_fingerprint"),
        meta.get("dataset_fingerprint"),
        meta.get("fingerprint"),
        (meta.get("source") or {}).get("archive_sha256")
        if isinstance(meta.get("source"), dict)
        else None,
    ):
        if isinstance(candidate, str) and len(candidate) == 64:
            return candidate
    return None


def dataset_fingerprint(session: SessionModel) -> str:
    meta = session.dataset_meta if isinstance(session.dataset_meta, dict) else {}
    explicit = explicit_dataset_fingerprint(session)
    if explicit is not None:
        return explicit
    payload = {
        "modality": session.modality,
        "source_type": session.source_type,
        "source_path": sanitize_source_path(session.source_path),
        "target_column": session.target_column,
        "task_type": session.task_type,
        "dataset_meta": meta,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


def _snapshot_metadata(session: SessionModel, extra: dict | None) -> dict[str, Any]:
    # Never persist credentials or signed source details in a version
    # row, including legacy rows written before URL sanitisation.
    meta = copy.deepcopy(session.dataset_meta or {})
    # Scrub only provenance-shaped subtrees so ordinary dataset
    # metadata (e.g. a column literally named "token_count") survives.
    for key in ("source", "provenance", "dataset_source", "url", "source_url"):
        if key in meta:
            meta[key] = scrub_sensitive(meta[key])
    return {
        "dataset_meta": meta,
        "notes": session.notes,
        **scrub_sensitive(copy.deepcopy(extra or {})),
    }


def _fingerprint_matches(session: SessionModel, version: DatasetVersion) -> bool:
    """False only on proven content drift (explicit fingerprint differs)."""
    explicit = explicit_dataset_fingerprint(session)
    return explicit is None or version.fingerprint == explicit


def ensure_current_version(
    db: DBSession,
    session: SessionModel,
    *,
    parent_version_id: str | None = None,
    metadata: dict | None = None,
) -> DatasetVersion:
    """Return the version row describing the session's current dataset.

    A stored current version is trusted only while the dataset's
    explicit content fingerprint still matches it.  On drift the old
    row is left untouched (immutable history) and a new version
    snapshot of the actual current dataset becomes current, so runs
    pinned afterwards never claim the stale version's identity.
    """
    # Serialize version numbering on the session row first (CR2-15):
    # previously the lock in create_version came after ensure, so a
    # concurrent ensure could collide on (session, version_number).
    db.execute(
        select(SessionModel.id).where(SessionModel.id == session.id).with_for_update()
    ).scalar_one_or_none()
    current = None
    if session.current_dataset_version_id:
        current = db.get(DatasetVersion, session.current_dataset_version_id)
        if current is not None and str(current.session_id) != str(session.id):
            current = None
        elif current is not None and _fingerprint_matches(session, current):
            return current
    latest = db.scalars(
        select(DatasetVersion)
        .where(DatasetVersion.session_id == session.id)
        .order_by(DatasetVersion.version_number.desc())
    ).first()
    if latest is not None and _fingerprint_matches(session, latest):
        session.current_dataset_version_id = latest.id
        db.flush()
        return latest
    parent_id = parent_version_id or (
        str(current.id) if current is not None
        else str(latest.id) if latest is not None else None
    )
    next_number = int(
        db.scalar(
            select(func.max(DatasetVersion.version_number)).where(
                DatasetVersion.session_id == session.id
            )
        )
        or 0
    ) + 1
    version = DatasetVersion(
        session_id=session.id,
        user_id=session.user_id,
        parent_version_id=parent_id,
        version_number=next_number,
        modality=session.modality,
        source_type=session.source_type,
        source_path=sanitize_source_path(session.source_path),
        fingerprint=dataset_fingerprint(session),
        metadata_json=_snapshot_metadata(session, metadata),
    )
    db.add(version)
    db.flush()
    session.current_dataset_version_id = version.id
    db.flush()
    return version


def create_version(
    db: DBSession,
    session: SessionModel,
    *,
    metadata: dict | None = None,
    commit: bool = True,
) -> DatasetVersion:
    current = ensure_current_version(db, session)
    # Unchanged dataset: a snapshot would only duplicate metadata.
    if current.fingerprint == dataset_fingerprint(session):
        if commit:
            db.commit()
            db.refresh(current)
        return current
    count = int(
        db.scalar(
            select(func.count(DatasetVersion.id)).where(
                DatasetVersion.session_id == session.id
            )
        )
        or 0
    )
    if count >= settings.DATASET_VERSION_MAX_PER_SESSION:
        raise DatasetVersionError(
            "Dataset version limit reached for this session."
        )
    next_number = int(
        db.scalar(
            select(func.max(DatasetVersion.version_number)).where(
                DatasetVersion.session_id == session.id
            )
        )
        or 0
    ) + 1
    version = DatasetVersion(
        session_id=session.id,
        user_id=session.user_id,
        parent_version_id=current.id,
        version_number=next_number,
        modality=session.modality,
        source_type=session.source_type,
        source_path=sanitize_source_path(session.source_path),
        fingerprint=dataset_fingerprint(session),
        metadata_json=_snapshot_metadata(session, metadata),
    )
    db.add(version)
    db.flush()
    session.current_dataset_version_id = version.id
    if commit:
        db.commit()
        db.refresh(version)
    else:
        db.flush()
    return version


def list_versions(
    db: DBSession,
    *,
    session_id: str,
    user_id: str,
    limit: int = 100,
    offset: int = 0,
) -> list[DatasetVersion]:
    return list(
        db.scalars(
            select(DatasetVersion)
            .where(
                DatasetVersion.session_id == session_id,
                DatasetVersion.user_id == user_id,
            )
            .order_by(DatasetVersion.version_number.asc())
            .limit(max(1, min(limit, 500)))
            .offset(max(0, offset))
        )
    )


def get_owned_version(
    db: DBSession, *, session_id: str, version_id: str, user_id: str
) -> DatasetVersion | None:
    return db.scalars(
        select(DatasetVersion).where(
            DatasetVersion.id == version_id,
            DatasetVersion.session_id == session_id,
            DatasetVersion.user_id == user_id,
        )
    ).first()


def version_payload(
    version: DatasetVersion, *, include_metadata: bool = True
) -> dict[str, Any]:
    return {
        "id": str(version.id),
        "session_id": str(version.session_id),
        "parent_version_id": (
            str(version.parent_version_id) if version.parent_version_id else None
        ),
        "version_number": version.version_number,
        "modality": version.modality,
        "source_type": version.source_type,
        "fingerprint": version.fingerprint,
        # List payloads omit the full metadata copy by default.
        "metadata": (version.metadata_json or {}) if include_metadata else {},
        "created_at": version.created_at.isoformat() if version.created_at else None,
    }
