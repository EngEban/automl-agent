"""Asynchronous dataset import lifecycle shared by tabular and image data.

Safety invariants enforced here:

- A signed/credentialed source URL is only ever stored encrypted
  (``secret_ciphertext``); ``request_json`` keeps an allowlisted,
  sanitised copy (no userinfo, no query/fragment, no extra fields
  such as ``token``/``password`` payloads).
- State transitions are compare-and-swap updates on ``status`` (and
  the worker claim token in ``task_id``), so duplicate Celery
  deliveries, retries and cancellation races cannot create duplicate
  sessions or overwrite a cancellation.
- Enqueue is bounded per user (active jobs, creation rate, staged
  uploads) and dataset/storage quota is checked before dispatch.
- Stale queued/running/cancelling jobs are recovered by a bounded
  sweeper (see :func:`recover_stale_import_jobs`).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import shutil
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.source_url import safe_source_url, scrub_sensitive, url_has_secret
from app.db.models import DatasetImportJob, Session as SessionModel, User
from app.services.provider_credentials import (
    ProviderCredentialConfigurationError,
    decrypt_provider_credential,
    encrypt_provider_credential,
)

TERMINAL = {"cancelled", "failed", "succeeded"}
ACTIVE = {"queued", "running", "cancelling"}
# Execution heartbeat (Batch 03): a running import touches
# updated_at every interval under its claim token, so "worker died"
# (app closed mid-import) is distinguishable from "long download"
# within minutes instead of only after the Celery hard time limit.
# Ten missed beats = dead. A stale running job is reclaimed by the
# next delivery / sweeper and restarted from the retained staged
# upload or encrypted secret; attempts are capped because each
# restart re-downloads from scratch, and manual retry stays
# available after the cap.
IMPORT_HEARTBEAT_SECONDS = 30.0
IMPORT_HEARTBEAT_STALE_SECONDS = 300.0
IMPORT_MAX_AUTO_ATTEMPTS = 3
SUPPORTED = {
    ("image", "url"), ("image", "kaggle"), ("image", "uci"),
    ("image", "sample"), ("image", "upload"),
    ("tabular", "url"), ("tabular", "kaggle"), ("tabular", "upload"),
}
# Only these request fields are ever persisted; anything else a client
# sends (tokens, passwords, nested payloads) is dropped, never stored.
_ALLOWED_FIELDS = {
    "name", "notes", "target_column", "original_filename",
    "url", "kaggle_ref", "reference",
}


# In-process staged-upload reservations (CR2-13): capacity is reserved
# before any bytes are staged, so concurrent uploads cannot each pass
# the pre-check and together exceed the staged cap on disk. The DB
# check at job creation remains authoritative across processes.
_reservation_lock = threading.Lock()
_staged_reservations: dict[str, int] = {}


def reserve_staged_upload(user_id: str) -> bool:
    with _reservation_lock:
        current = _staged_reservations.get(user_id, 0)
        if current >= settings.DATASET_IMPORT_MAX_STAGED_UPLOADS_PER_USER:
            return False
        _staged_reservations[user_id] = current + 1
        return True


def release_staged_upload(user_id: str) -> None:
    with _reservation_lock:
        current = _staged_reservations.get(user_id, 0)
        if current <= 1:
            _staged_reservations.pop(user_id, None)
        else:
            _staged_reservations[user_id] = current - 1


class DatasetImportError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


class ImportCancelled(RuntimeError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _scrub_text(text: str) -> str:
    """Strip credentials/signatures from any URL embedded in a message."""
    return scrub_sensitive(text)


def _sanitize_request(
    modality: str, source_kind: str, request: dict
) -> tuple[dict, str | None, str | None, str | None]:
    """Allowlist + sanitise a request; encrypt any secret URL whole.

    Returns ``(clean_request, ciphertext, key_version, secret_url)``.
    The plaintext secret URL is returned only so the caller can fold
    it into the idempotency hash; it is never persisted.
    """
    clean: dict[str, Any] = {}
    for field in _ALLOWED_FIELDS:
        if field not in request or request[field] is None:
            continue
        value = request[field]
        if not isinstance(value, str):
            raise DatasetImportError(f"Import field '{field}' must be a string.")
        clean[field] = value
    ciphertext = key_version = secret_url = None
    url = clean.get("url")
    if isinstance(url, str) and url:
        if url_has_secret(url):
            try:
                ciphertext, key_version = encrypt_provider_credential(url)
            except ProviderCredentialConfigurationError as exc:
                raise DatasetImportError(
                    "Signed URL async import requires credential encryption to be configured; use synchronous import instead.",
                    503,
                ) from exc
            secret_url = url
            clean["url_has_secret_query"] = True
        clean["url"] = safe_source_url(url)
    # Free-text fields must not smuggle a signed URL into request_json.
    for field in ("name", "notes", "target_column", "original_filename"):
        value = clean.get(field)
        if isinstance(value, str):
            clean[field] = scrub_sensitive(value)
    for field in ("kaggle_ref", "reference"):
        value = clean.get(field)
        if isinstance(value, str) and url_has_secret(value):
            raise DatasetImportError(
                f"Import field '{field}' must not contain credentials or signed parameters."
            )
    return clean, ciphertext, key_version, secret_url


def _staged_digest(staged_path: str) -> tuple[str, int]:
    path = Path(staged_path)
    if not path.is_file():
        raise DatasetImportError("The staged upload is no longer available; upload it again.", 409)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _request_hash(
    *, modality: str, source_kind: str, clean: dict,
    secret_url: str | None, staged: tuple[str, int] | None,
) -> str:
    """Idempotency fingerprint covering the secret and staged content.

    Keyed with the credential-encryption key when configured (a secret
    URL is only accepted then), so the stored hash cannot be used to
    brute-force a low-entropy userinfo password offline.
    """
    payload = {
        "modality": modality,
        "source_kind": source_kind,
        "request": clean,
        "secret_url": secret_url,
        "staged_sha256": staged[0] if staged else None,
        "staged_size": staged[1] if staged else None,
    }
    key = (settings.PROVIDER_CREDENTIAL_ENCRYPTION_KEY or "").strip()
    # Derived purpose-separated HMAC key, never the raw encryption key.
    mac_key = hashlib.sha256(
        f"{key}:melyron-import-request-hash".encode()).digest()
    return hmac.new(
        mac_key,
        json.dumps(payload, sort_keys=True, default=str).encode(),
        hashlib.sha256,
    ).hexdigest()


def _find_existing(db: DBSession, user_id: str, idempotency_key: str) -> DatasetImportJob | None:
    return db.scalars(select(DatasetImportJob).where(
        DatasetImportJob.user_id == user_id,
        DatasetImportJob.idempotency_key == idempotency_key,
    )).first()


def _cleanup_staged_path(staged_path: str | None) -> None:
    if not staged_path:
        return
    path = Path(staged_path)
    # Only remove files under the configured upload staging root.
    try:
        path.resolve().relative_to((settings.UPLOAD_DIR / "imports").resolve())
    except (ValueError, OSError):
        return
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except OSError:
        pass


def _cleanup_staged(job: DatasetImportJob) -> None:
    _cleanup_staged_path(job.staged_path)


def assert_import_capacity(
    db: DBSession,
    user_id: str,
    *,
    staged_bytes: int = 0,
    staged_upload: bool = False,
    check_rate: bool = True,
) -> None:
    """Per-user enqueue bounds + early dataset/storage quota check."""
    active = int(db.scalar(
        select(func.count(DatasetImportJob.id)).where(
            DatasetImportJob.user_id == user_id,
            DatasetImportJob.status.in_(ACTIVE),
        )
    ) or 0)
    if active >= settings.DATASET_IMPORT_MAX_ACTIVE_PER_USER:
        raise DatasetImportError(
            "Too many dataset imports are already in progress. "
            "Wait for one to finish before starting another.",
            429,
        )
    if staged_upload:
        staged = int(db.scalar(
            select(func.count(DatasetImportJob.id)).where(
                DatasetImportJob.user_id == user_id,
                DatasetImportJob.status.in_(ACTIVE),
                DatasetImportJob.staged_path.is_not(None),
            )
        ) or 0)
        with _reservation_lock:
            reserved = _staged_reservations.get(user_id, 0)
        if staged + reserved >= settings.DATASET_IMPORT_MAX_STAGED_UPLOADS_PER_USER:
            raise DatasetImportError(
                "Too many staged uploads are already in progress.", 429
            )
    if check_rate:
        limit = settings.DATASET_IMPORT_MAX_PER_MINUTE
        recent = db.scalars(
            select(DatasetImportJob.created_at)
            .where(DatasetImportJob.user_id == user_id)
            .order_by(DatasetImportJob.created_at.desc())
            .limit(limit)
        ).all()
        cutoff = _now() - timedelta(seconds=60)
        if len(recent) >= limit and all(
            (_aware(created) or cutoff) > cutoff for created in recent
        ):
            raise DatasetImportError(
                "Dataset imports are being created too quickly. Try again shortly.",
                429,
            )
    owned = int(db.scalar(
        select(func.count(SessionModel.id)).where(SessionModel.user_id == user_id)
    ) or 0)
    if owned >= settings.MAX_DATASETS_PER_USER:
        raise DatasetImportError(
            "Dataset quota reached. Delete an existing dataset before importing another.",
            429,
        )
    from app.services.session_service import user_storage_usage_bytes

    if user_storage_usage_bytes(db, user_id) + staged_bytes > settings.MAX_STORAGE_BYTES_PER_USER:
        raise DatasetImportError(
            "Storage quota reached. Delete an existing dataset before importing another.",
            429,
        )


def _cas(
    db: DBSession,
    job_id: str,
    from_statuses: set[str],
    values: dict[str, Any],
    *,
    task_token: str | None = None,
    expected_updated_at: datetime | None = None,
) -> bool:
    """Compare-and-swap a job transition; True only for the winner."""
    stmt = update(DatasetImportJob).where(
        DatasetImportJob.id == job_id,
        DatasetImportJob.status.in_(from_statuses),
    )
    if task_token is not None:
        stmt = stmt.where(DatasetImportJob.task_id == task_token)
    if expected_updated_at is not None:
        stmt = stmt.where(
            DatasetImportJob.updated_at == expected_updated_at
        )
    result = db.execute(
        stmt.values(**values, updated_at=_now()),
        execution_options={"synchronize_session": False},
    )
    db.commit()
    db.expire_all()
    return (result.rowcount or 0) == 1


def _refresh(db: DBSession, job_id: str) -> DatasetImportJob | None:
    db.expire_all()
    return db.get(DatasetImportJob, job_id)


def _dispatch_or_fail(
    db: DBSession, job: DatasetImportJob, dispatch: Callable[[str], None]
) -> DatasetImportJob:
    try:
        dispatch(str(job.id))
    except Exception as exc:
        marked = _cas(db, str(job.id), {"queued"}, {
            "status": "failed", "error_code": "dispatch_failed",
            "error_message": "Import could not be dispatched.",
            "finished_at": _now(),
        })
        if marked:
            raise DatasetImportError("Import could not be dispatched.", 503) from exc
        # Status moved on (e.g. cancelled) while dispatching; the
        # current state wins and is not overwritten.
        refreshed = _refresh(db, str(job.id))
        return refreshed if refreshed is not None else job
    refreshed = _refresh(db, str(job.id))
    return refreshed if refreshed is not None else job


def _replay_existing(
    db: DBSession,
    existing: DatasetImportJob,
    *,
    digest: str,
    staged_path: str | None,
    dispatch: Callable[[str], None] | None,
) -> DatasetImportJob:
    """Idempotent replay: never keep a duplicate staged upload."""
    if staged_path and staged_path != existing.staged_path:
        _cleanup_staged_path(staged_path)
    if existing.request_hash != digest:
        raise DatasetImportError(
            "Idempotency key was used for a different import request.", 409
        )
    if dispatch is not None and existing.status == "queued":
        # A replay of a long-queued job is a recovery opportunity.
        recover_stale_import_jobs(
            db, user_id=str(existing.user_id), dispatch=dispatch,
            limit=1, job_id=str(existing.id),
        )
        refreshed = _refresh(db, str(existing.id))
        if refreshed is not None:
            return refreshed
    return existing


def create_import_job(
    db: DBSession,
    *,
    user_id: str,
    modality: str,
    source_kind: str,
    request: dict,
    idempotency_key: str | None = None,
    staged_path: str | None = None,
    staged_digest: tuple[str, int] | None = None,
    dispatch: Callable[[str], None] | None = None,
) -> DatasetImportJob:
    if (modality, source_kind) not in SUPPORTED:
        _cleanup_staged_path(staged_path)
        raise DatasetImportError(
            f"Asynchronous {modality} import from {source_kind} is not supported; use the synchronous workflow.",
            422,
        )
    if not str(request.get("name") or "").strip():
        _cleanup_staged_path(staged_path)
        raise DatasetImportError("Dataset name is required.")
    try:
        clean, ciphertext, key_version, secret_url = _sanitize_request(
            modality, source_kind, request
        )
        # Digest computed while staging avoids re-reading up to
        # 500MB here (CR2-13); fall back for direct service callers.
        staged = staged_digest or (
            _staged_digest(staged_path) if staged_path else None
        )
    except DatasetImportError:
        _cleanup_staged_path(staged_path)
        raise
    digest = _request_hash(
        modality=modality, source_kind=source_kind, clean=clean,
        secret_url=secret_url, staged=staged,
    )
    if idempotency_key:
        existing = _find_existing(db, user_id, idempotency_key)
        if existing is not None:
            return _replay_existing(
                db, existing, digest=digest,
                staged_path=staged_path, dispatch=dispatch,
            )
    # Serialize capacity checks per user so concurrent enqueues cannot
    # both pass the active/rate/quota bounds.
    user = db.scalars(
        select(User).where(User.id == user_id).with_for_update()
    ).first()
    if user is None or not user.is_active or user.deactivated_at is not None:
        db.rollback()
        _cleanup_staged_path(staged_path)
        raise DatasetImportError("This account is not active.", 403)
    try:
        assert_import_capacity(
            db, user_id,
            staged_bytes=staged[1] if staged else 0,
            staged_upload=bool(staged_path),
        )
    except DatasetImportError:
        db.rollback()
        _cleanup_staged_path(staged_path)
        raise
    job = DatasetImportJob(
        user_id=user_id, modality=modality, source_kind=source_kind,
        status="queued", progress_percent=0, message="Import queued.",
        request_json=clean, secret_ciphertext=ciphertext,
        secret_key_version=key_version, staged_path=staged_path,
        idempotency_key=idempotency_key, request_hash=digest,
    )
    db.add(job)
    try:
        db.commit()
    except IntegrityError:
        # Lost an idempotency race: the winner's row is authoritative.
        db.rollback()
        if idempotency_key:
            existing = _find_existing(db, user_id, idempotency_key)
            if existing is not None:
                return _replay_existing(
                    db, existing, digest=digest,
                    staged_path=staged_path, dispatch=dispatch,
                )
        _cleanup_staged_path(staged_path)
        raise DatasetImportError(
            "Idempotency key was used for a different import request.", 409
        ) from None
    db.refresh(job)
    if dispatch is not None:
        job = _dispatch_or_fail(db, job, dispatch)
    return job


def job_payload(job: DatasetImportJob) -> dict[str, Any]:
    request = dict(job.request_json or {})
    return {
        "id": str(job.id), "modality": job.modality, "source_kind": job.source_kind,
        "status": job.status, "progress_percent": job.progress_percent,
        "message": job.message, "name": request.get("name"),
        "session_id": str(job.session_id) if job.session_id else None,
        "attempt_count": job.attempt_count,
        "error_code": job.error_code, "error_message": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


def get_owned_job(db: DBSession, *, job_id: str, user_id: str) -> DatasetImportJob | None:
    return db.scalars(select(DatasetImportJob).where(
        DatasetImportJob.id == job_id, DatasetImportJob.user_id == user_id
    )).first()


def cancel_import_job(db: DBSession, job: DatasetImportJob) -> DatasetImportJob:
    job_id = str(job.id)
    for _ in range(3):
        current = _refresh(db, job_id)
        if current is None or current.status in TERMINAL or current.status == "cancelling":
            return current if current is not None else job
        if current.status == "queued":
            if _cas(db, job_id, {"queued"}, {
                "status": "cancelled", "message": "Import cancelled.",
                "finished_at": _now(),
                "secret_ciphertext": None, "secret_key_version": None,
            }):
                _cleanup_staged(current)
                refreshed = _refresh(db, job_id)
                return refreshed if refreshed is not None else current
        elif current.status == "running":
            if _cas(db, job_id, {"running"}, {
                "status": "cancelling", "message": "Cancellation requested.",
            }):
                refreshed = _refresh(db, job_id)
                return refreshed if refreshed is not None else current
    refreshed = _refresh(db, job_id)
    return refreshed if refreshed is not None else job


def retry_import_job(
    db: DBSession, job: DatasetImportJob, *, dispatch: Callable[[str], None] | None = None
) -> DatasetImportJob:
    current = _refresh(db, str(job.id)) or job
    if current.status not in {"failed", "cancelled"}:
        raise DatasetImportError("Only failed or cancelled imports can be retried.", 409)
    if current.source_kind == "upload" and not (
        current.staged_path and Path(current.staged_path).is_file()
    ):
        raise DatasetImportError("The staged upload is no longer available; upload it again.", 409)
    # Same gates as create: user lock, active check, rate, staged
    # bytes in the storage quota (CR3-10).
    user = db.scalars(
        select(User).where(User.id == current.user_id).with_for_update()
    ).first()
    if user is None or not user.is_active or user.deactivated_at is not None:
        raise DatasetImportError("This account cannot start imports.", 403)
    if (current.request_json or {}).get("url_has_secret_query") \
            and not current.secret_ciphertext:
        raise DatasetImportError(
            "The secret source URL was purged; submit the import again.", 409)
    staged_size = (
        Path(current.staged_path).stat().st_size
        if current.staged_path and Path(current.staged_path).is_file() else 0)
    assert_import_capacity(
        db, str(current.user_id),
        staged_upload=bool(current.staged_path), staged_bytes=staged_size,
        check_rate=True,
    )
    if not _cas(db, str(current.id), {"failed", "cancelled"}, {
        "status": "queued", "progress_percent": 0,
        "message": "Import queued for retry.",
        "error_code": None, "error_message": None,
        "finished_at": None, "session_id": None, "task_id": None,
    }):
        raise DatasetImportError("Only failed or cancelled imports can be retried.", 409)
    refreshed = _refresh(db, str(current.id)) or current
    if dispatch is not None:
        refreshed = _dispatch_or_fail(db, refreshed, dispatch)
    return refreshed


def recover_stale_import_jobs(
    db: DBSession,
    *,
    user_id: str | None = None,
    dispatch: Callable[[str], None] | None = None,
    limit: int = 20,
    job_id: str | None = None,
) -> dict[str, int]:
    """Bounded recovery for jobs orphaned by a crash or lost dispatch.

    - ``queued`` past the stale threshold: re-dispatched (the touch
      CAS ensures only one sweeper wins); without a dispatcher it is
      left queued rather than failed.
    - ``running`` with a stale execution heartbeat (worker died,
      e.g. app closed mid-import): re-dispatched so the next
      delivery reclaims and restarts it from the retained staged
      upload/secret; past IMPORT_MAX_AUTO_ATTEMPTS, or with no
      dispatcher past the old hard-limit lease, marked ``failed``
      with ``stale_running`` for manual retry.
    - ``cancelling`` with a stale heartbeat: finalised cancelled
      (a live worker's heartbeat keeps updated_at fresh, so this
      no longer waits out the Celery hard time limit).
    """
    counts = {"redispatched": 0, "failed": 0, "cancelled": 0}
    # Purge retained secrets from old terminal jobs (retry window).
    try:
        from datetime import timedelta as _td

        cutoff = _now() - _td(days=7)
        for old in list(db.scalars(select(DatasetImportJob).where(
                DatasetImportJob.status.in_(TERMINAL),
                DatasetImportJob.secret_ciphertext.is_not(None),
                DatasetImportJob.finished_at.is_not(None),
                DatasetImportJob.finished_at < cutoff).limit(50))):
            old.secret_ciphertext = None
            old.secret_key_version = None
        db.commit()
    except Exception:
        db.rollback()
    stmt = (
        select(DatasetImportJob)
        .where(DatasetImportJob.status.in_(ACTIVE))
        .order_by(DatasetImportJob.updated_at.asc())
        .limit(max(1, limit))
    )
    if user_id is not None:
        stmt = stmt.where(DatasetImportJob.user_id == user_id)
    if job_id is not None:
        stmt = stmt.where(DatasetImportJob.id == job_id)
    now = _now()
    for candidate in list(db.scalars(stmt)):
        updated = _aware(candidate.updated_at)
        if updated is None:
            continue
        age = (now - updated).total_seconds()
        job_id = str(candidate.id)
        if candidate.status == "queued":
            if dispatch is None or age <= settings.DATASET_IMPORT_STALE_QUEUED_SECONDS:
                continue
            if not _cas(db, job_id, {"queued"}, {"message": "Import queued."}):
                continue
            try:
                dispatch(job_id)
                counts["redispatched"] += 1
            except Exception:
                if _cas(db, job_id, {"queued"}, {
                    "status": "failed", "error_code": "dispatch_failed",
                    "error_message": "Import could not be dispatched.",
                    "finished_at": _now(),
                }):
                    counts["failed"] += 1
        elif candidate.status == "running":
            if age <= IMPORT_HEARTBEAT_STALE_SECONDS:
                continue
            exhausted = (
                candidate.attempt_count >= IMPORT_MAX_AUTO_ATTEMPTS
            )
            if dispatch is not None and not exhausted:
                # Requeue under CAS on the stale updated_at: one
                # sweeper wins, overlapping passes see a fresh
                # queued job, and the next delivery claims it
                # through the normal queued path. A zombie worker
                # that wakes up loses its token-fenced finalise.
                if not _cas(db, job_id, {"running"}, {
                    "status": "queued", "task_id": None,
                    "message": "Import queued.",
                }, expected_updated_at=candidate.updated_at):
                    continue
                try:
                    dispatch(job_id)
                    counts["redispatched"] += 1
                except Exception:
                    pass  # queued-stale sweep retries the dispatch
                continue
            if not exhausted and (
                age <= settings.DATASET_IMPORT_STALE_RUNNING_SECONDS
            ):
                # No dispatcher: only fail once the worker is
                # certainly gone (past the Celery hard limit).
                continue
            if _cas(db, job_id, {"running"}, {
                "status": "failed", "error_code": "stale_running",
                "error_message": "Import worker stopped responding; retry the import.",
                "message": "Import failed.", "finished_at": _now(),
                "session_id": None, "task_id": None,
            }, expected_updated_at=candidate.updated_at):
                counts["failed"] += 1
        elif candidate.status == "cancelling":
            if age <= IMPORT_HEARTBEAT_STALE_SECONDS:
                continue
            if _cas(db, job_id, {"cancelling"}, {
                "status": "cancelled", "message": "Import cancelled.",
                "finished_at": _now(), "session_id": None, "task_id": None,
                "secret_ciphertext": None, "secret_key_version": None,
            }, expected_updated_at=candidate.updated_at):
                _cleanup_staged(candidate)
                counts["cancelled"] += 1
    return counts


def _cleanup_created_session(db: DBSession, session: SessionModel) -> None:
    session_id = str(session.id)
    # Files first: a DB row pointing at deleted files is recoverable
    # noise; orphaned files with no row are invisible leakage.
    shutil.rmtree(settings.STORAGE_DIR / "sessions" / session_id, ignore_errors=True)
    db.delete(session)
    db.commit()


def _execute(db: DBSession, job: DatasetImportJob) -> SessionModel:
    request = dict(job.request_json or {})
    if job.secret_ciphertext:
        request["url"] = decrypt_provider_credential(job.secret_ciphertext, job.secret_key_version)
    name = str(request["name"])
    notes = request.get("notes")
    if job.modality == "image":
        from app.services import image_dataset_service, image_import_service
        if job.source_kind == "url":
            return image_import_service.create_image_session_from_url(db, user_id=job.user_id, name=name, url=request["url"], notes=notes)
        if job.source_kind == "kaggle":
            return image_import_service.create_image_session_from_kaggle(db, user_id=job.user_id, name=name, kaggle_ref=request["kaggle_ref"], notes=notes)
        if job.source_kind == "uci":
            return image_import_service.create_image_session_from_uci(db, user_id=job.user_id, name=name, reference=request["reference"], notes=notes)
        if job.source_kind == "sample":
            return image_import_service.create_image_sample_session(db, user_id=job.user_id, name=name, notes=notes)
        if not job.staged_path:
            raise DatasetImportError("The staged upload is no longer available; upload it again.", 409)
        return image_dataset_service.create_image_session_from_zip(
            db, user_id=job.user_id, name=name, archive_path=Path(job.staged_path),
            original_filename=request.get("original_filename") or "dataset.zip", notes=notes,
        )
    from app.services import session_service
    if job.source_kind == "url":
        return session_service.create_session_from_url(
            db, user_id=job.user_id, name=name, url=request["url"],
            target_column=request.get("target_column"), notes=notes,
        )
    if job.source_kind == "kaggle":
        return session_service.create_session_from_kaggle(
            db, user_id=job.user_id, name=name, kaggle_ref=request["kaggle_ref"],
            target_column=request.get("target_column"), notes=notes,
        )
    if not job.staged_path:
        raise DatasetImportError("The staged upload is no longer available; upload it again.", 409)
    return session_service.create_session_from_upload(
        db, user_id=job.user_id, name=name, temporary_path=job.staged_path,
        original_filename=request.get("original_filename") or "data.csv",
        target_column=request.get("target_column"), notes=notes,
    )


def _check_cancel(db: DBSession, job: DatasetImportJob, task_token: str) -> None:
    current = _refresh(db, str(job.id))
    if current is None or current.status in {"cancelling", "cancelled"}:
        raise ImportCancelled()
    if current.status == "running" and current.task_id != task_token:
        # Lease was recovered and reclaimed by another worker.
        raise ImportCancelled()


def _finalise_cancelled(db: DBSession, job_id: str, task_token: str) -> None:
    values = {
        "status": "cancelled", "message": "Import cancelled.",
        "session_id": None, "finished_at": _now(), "task_id": None,
        "secret_ciphertext": None, "secret_key_version": None,
    }
    if _cas(db, job_id, {"cancelling"}, values):
        return
    _cas(db, job_id, {"running"}, values, task_token=task_token)


class _ImportHeartbeat:
    """Touch updated_at under the claim token while executing.

    Runs on its own session; a touch that matches no row means the
    claim was reclaimed or the job left running/cancelling, and the
    heartbeat stops -- the executing worker's own token-fenced
    finalise CAS then loses cleanly instead of overwriting the new
    owner. Failures are swallowed: a missed beat is recoverable,
    a crashed import over a heartbeat error is not.
    """

    def __init__(self, session_factory, job_id: str, token: str,
                 interval: float) -> None:
        self._factory = session_factory
        self._job_id = job_id
        self._token = token
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._factory is None:
            return
        self._thread = threading.Thread(
            target=self._run, name="import-heartbeat", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                with self._factory() as session:
                    result = session.execute(
                        update(DatasetImportJob)
                        .where(
                            DatasetImportJob.id == self._job_id,
                            DatasetImportJob.status.in_(
                                ("running", "cancelling")
                            ),
                            DatasetImportJob.task_id == self._token,
                        )
                        .values(updated_at=_now())
                        .execution_options(synchronize_session=False)
                    )
                    session.commit()
                    if result.rowcount != 1:
                        return
            except Exception:
                continue

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval + 3.0)


def execute_import_job(
    db: DBSession,
    job_id: str,
    task_id: str | None = None,
    *,
    session_factory: Callable[[], DBSession] | None = None,
    heartbeat_seconds: float = IMPORT_HEARTBEAT_SECONDS,
) -> dict[str, Any]:
    """Claim and run one import job exactly once per queued attempt.

    A redelivery that finds the job ``running`` with a stale
    heartbeat (previous worker died: app closed, crash) reclaims
    it under a new claim token and restarts from the retained
    staged upload/secret, bounded by IMPORT_MAX_AUTO_ATTEMPTS;
    past the cap the job fails as ``stale_running`` for manual
    retry instead of crash-looping. A fresh heartbeat means a live
    worker owns it and the duplicate delivery is a no-op.
    """
    token = task_id or str(uuid.uuid4())
    claimed = _cas(db, job_id, {"queued"}, {
        "status": "running", "progress_percent": 20,
        "message": "Downloading and validating dataset.",
        "task_id": token,
        "attempt_count": DatasetImportJob.attempt_count + 1,
    })
    if not claimed:
        current = _refresh(db, job_id)
        if current is None:
            return {"status": "missing"}
        if current.status == "cancelling":
            _finalise_cancelled(db, job_id, token)
            _cleanup_staged(current)
            current = _refresh(db, job_id) or current
            return job_payload(current)
        if current.status == "running":
            updated = _aware(current.updated_at)
            stale = updated is not None and (
                _now() - updated
            ).total_seconds() > IMPORT_HEARTBEAT_STALE_SECONDS
            if stale and current.attempt_count >= IMPORT_MAX_AUTO_ATTEMPTS:
                _cas(db, job_id, {"running"}, {
                    "status": "failed", "error_code": "stale_running",
                    "error_message": (
                        "Import worker stopped responding; "
                        "retry the import."
                    ),
                    "message": "Import failed.", "finished_at": _now(),
                    "session_id": None, "task_id": None,
                }, expected_updated_at=current.updated_at)
                current = _refresh(db, job_id) or current
                return job_payload(current)
            if stale:
                # Reclaim: CAS on the exact stale updated_at so two
                # redeliveries racing a dead claim produce one owner.
                # The claim token rotates (a restored broker message
                # carries the original Celery task id, which was the
                # dead claim's token) so a zombie worker that wakes
                # up loses every token-fenced write to the new owner.
                token = f"{token}:reclaim:{uuid.uuid4().hex}"
                claimed = _cas(db, job_id, {"running"}, {
                    "status": "running", "progress_percent": 20,
                    "message": "Downloading and validating dataset.",
                    "task_id": token,
                    "attempt_count": DatasetImportJob.attempt_count + 1,
                }, expected_updated_at=current.updated_at)
            if not claimed:
                # Live owner (fresh heartbeat) or lost the reclaim
                # race: duplicate delivery is a no-op.
                return job_payload(current)
        else:
            # Terminal or cancelled: duplicate delivery is a no-op.
            return job_payload(current)
    job = _refresh(db, job_id)
    if job is None:  # pragma: no cover - row deleted mid-claim
        return {"status": "missing"}
    heartbeat = _ImportHeartbeat(
        session_factory, job_id, token, heartbeat_seconds
    )
    heartbeat.start()
    session = None
    try:
        _check_cancel(db, job, token)
        session = _execute(db, job)
        _check_cancel(db, job, token)
        if _cas(db, job_id, {"running"}, {
            "status": "succeeded", "progress_percent": 100,
            "message": "Import complete.", "session_id": session.id,
            "finished_at": _now(), "task_id": None,
            "secret_ciphertext": None, "secret_key_version": None,
        }, task_token=token):
            _cleanup_staged(job)
        else:
            # Cancellation (or lease loss) won the race: the created
            # session must not survive a cancelled import.
            _cleanup_created_session(db, session)
            _finalise_cancelled(db, job_id, token)
            _cleanup_staged(job)
    except ImportCancelled:
        if session is not None:
            _cleanup_created_session(db, session)
        _finalise_cancelled(db, job_id, token)
        _cleanup_staged(job)
    except Exception as exc:
        db.rollback()
        if session is not None:
            _cleanup_created_session(db, session)
        if not _cas(db, job_id, {"running"}, {
            "status": "failed", "message": "Import failed.",
            "error_code": getattr(exc, "code", None) or type(exc).__name__[:50],
            "error_message": _scrub_text(str(exc))[:500],
            "finished_at": _now(), "task_id": None,
        }, task_token=token):
            _finalise_cancelled(db, job_id, token)
            _cleanup_staged(job)
    finally:
        heartbeat.stop()
    current = _refresh(db, job_id)
    return job_payload(current) if current is not None else {"status": "missing"}
