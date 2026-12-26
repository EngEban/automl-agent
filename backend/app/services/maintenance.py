"""Scheduled maintenance, run by the app lifespan loop (CR2-14).

Global cleanup/recovery/retention used to hide inside unrelated GET
handlers (session list reconciled every user's deletion tombstones,
import-job list ran recovery, run history swept stale runs, version
list wrote rows). It now runs here on a schedule and at startup, so
GETs are read-only and the work is attributable in logs.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db import crud
from app.db.models import (
    AuditLog,
    DatasetImportJob,
    EmailOutbox,
    GoogleOAuthState,
    NotebookOAuthState,
    OneTimeToken,
    RefreshSession,
    FeatureSelectionBenchmarkCandidate,
    FeatureSelectionRecommendation,
    PredictionHistoryOperation,
    User,
)

logger = logging.getLogger(__name__)

_TERMINAL_IMPORT = ("cancelled", "failed", "succeeded")
_TERMINAL_RECOMMENDATION = ("expired", "rejected", "consumed", "stale")


def _prune_terminal_import_jobs(db: DBSession, now: datetime) -> dict[str, int]:
    """Clear secrets/staged files, then delete old terminal rows (CR2-13)."""
    from app.services.dataset_import_service import _cleanup_staged_path

    counts = {"secrets_cleared": 0, "rows_deleted": 0}
    secret_cutoff = now - timedelta(
        days=settings.DATASET_IMPORT_TERMINAL_SECRET_RETENTION_DAYS
    )
    rows = db.scalars(
        select(DatasetImportJob)
        .where(
            DatasetImportJob.status.in_(_TERMINAL_IMPORT),
            DatasetImportJob.finished_at.is_not(None),
            DatasetImportJob.finished_at < secret_cutoff,
        )
        .limit(500)
    ).all()
    for job in rows:
        if job.secret_ciphertext or job.staged_path:
            _cleanup_staged_path(job.staged_path)
            job.secret_ciphertext = None
            job.secret_key_version = None
            job.staged_path = None
            counts["secrets_cleared"] += 1
    if rows:
        db.commit()
    row_cutoff = now - timedelta(
        days=settings.DATASET_IMPORT_TERMINAL_RETENTION_DAYS
    )
    result = db.execute(
        delete(DatasetImportJob).where(
            DatasetImportJob.status.in_(_TERMINAL_IMPORT),
            DatasetImportJob.finished_at.is_not(None),
            DatasetImportJob.finished_at < row_cutoff,
        )
    )
    counts["rows_deleted"] = int(result.rowcount or 0)
    db.commit()
    return counts


def _prune_prediction_history(db: DBSession, now: datetime) -> int:
    cutoff = now - timedelta(days=settings.PREDICTION_HISTORY_RETENTION_DAYS)
    result = db.execute(
        delete(PredictionHistoryOperation).where(
            PredictionHistoryOperation.created_at < cutoff
        )
    )
    db.commit()
    return int(result.rowcount or 0)


def _prune_recommendations(db: DBSession, now: datetime) -> int:
    cutoff = now - timedelta(days=settings.FS_RECOMMENDATION_RETENTION_DAYS)
    # Benchmark-adopted recommendations are audit records linked by FK;
    # they are never retention-deleted while the candidate exists.
    linked = select(FeatureSelectionBenchmarkCandidate.recommendation_id).where(
        FeatureSelectionBenchmarkCandidate.recommendation_id.is_not(None)
    )
    result = db.execute(
        delete(FeatureSelectionRecommendation).where(
            FeatureSelectionRecommendation.status.in_(_TERMINAL_RECOMMENDATION),
            FeatureSelectionRecommendation.created_at < cutoff,
            FeatureSelectionRecommendation.id.not_in(linked),
        )
    )
    db.commit()
    return int(result.rowcount or 0)



def _prune_expired_auth_state(db: DBSession, now: datetime) -> dict[str, int]:
    """Expired refresh sessions / OAuth states / one-time tokens (H-06)."""
    counts = {}
    for name, model, column in (
        ("refresh_sessions", RefreshSession, RefreshSession.expires_at),
        ("google_oauth_states", GoogleOAuthState, GoogleOAuthState.expires_at),
        ("notebook_oauth_states", NotebookOAuthState, NotebookOAuthState.expires_at),
        ("one_time_tokens", OneTimeToken, OneTimeToken.expires_at),
    ):
        result = db.execute(delete(model).where(column < now))
        counts[name] = int(result.rowcount or 0)
    # Sent/failed outbox rows: payload already erased; keep 30 days.
    result = db.execute(
        delete(EmailOutbox).where(
            EmailOutbox.status.in_(("sent", "failed")),
            EmailOutbox.created_at < now - timedelta(days=30),
        )
    )
    counts["email_outbox"] = int(result.rowcount or 0)
    result = db.execute(
        delete(AuditLog).where(
            AuditLog.created_at
            < now - timedelta(days=settings.AUDIT_LOG_RETENTION_DAYS)
        )
    )
    counts["audit_logs"] = int(result.rowcount or 0)
    db.commit()
    return counts


def _reconcile_storage_counters(db: DBSession) -> dict[str, int]:
    """Refresh per-user storage counters from disk; flag over-quota (H-04)."""
    from app.services.session_service import user_storage_usage_bytes

    over = 0
    updated = 0
    for user in db.scalars(select(User).limit(1000)).all():
        used = user_storage_usage_bytes(db, str(user.id), force=True)
        if int(user.storage_bytes_used or 0) != used:
            user.storage_bytes_used = used
            updated += 1
        if used >= settings.MAX_STORAGE_BYTES_PER_USER:
            over += 1
            logger.warning(
                "User %s at/over storage quota (%d bytes); new runs/imports "
                "are refused until data is deleted", user.id, used,
            )
    db.commit()
    return {"updated": updated, "over_quota": over}


def _execute_scheduled_deletions(db: DBSession, now: datetime) -> int:
    """Hard-delete accounts past the retention window (M-09)."""
    import shutil
    from pathlib import Path

    from app.db.models import Artifact, Session as SessionModel
    from app.services.session_service import SESSIONS_DIR

    cutoff = now - timedelta(days=settings.ACCOUNT_DELETION_RETENTION_DAYS)
    users = db.scalars(
        select(User).where(
            User.deletion_scheduled_at.is_not(None),
            User.deletion_scheduled_at <= cutoff,
        ).limit(50)
    ).all()
    deleted = 0
    storage_root = Path(settings.STORAGE_DIR).resolve()
    for user in users:
        session_ids = db.scalars(
            select(SessionModel.id).where(SessionModel.user_id == user.id)
        ).all()
        artifact_paths = db.scalars(
            select(Artifact.file_path)
            .join(SessionModel, Artifact.session_id == SessionModel.id)
            .where(SessionModel.user_id == user.id)
        ).all()
        for session_id in session_ids:
            shutil.rmtree(SESSIONS_DIR / str(session_id), ignore_errors=True)
        for file_path in artifact_paths:
            if not file_path:
                continue
            candidate = Path(file_path)
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if storage_root in resolved.parents and resolved.is_file():
                resolved.unlink(missing_ok=True)
                Path(str(resolved) + ".sig").unlink(missing_ok=True)
        from app.services.audit import record_audit

        record_audit(db, "account.deleted", actor_user_id=str(user.id))
        db.delete(user)
        db.commit()
        deleted += 1
    return deleted


def run_maintenance(db: DBSession) -> dict[str, object]:
    """One bounded maintenance pass; each step is isolated."""
    from app.services import dataset_import_service, session_service

    now = datetime.now(timezone.utc)
    summary: dict[str, object] = {}

    def step(name, fn):
        try:
            summary[name] = fn()
        except Exception as exc:  # one broken step must not block others
            db.rollback()
            logger.error(
                "Maintenance step %s failed (error_type=%s)",
                name, type(exc).__name__,
            )
            summary[name] = {"error": type(exc).__name__}

    step(
        "session_deletion_reconcile",
        lambda: session_service.reconcile_session_deletion_storage(db) or "done",
    )

    def _recover_imports():
        from app.tasks.dataset_import_tasks import run_dataset_import_task

        return dataset_import_service.recover_stale_import_jobs(
            db,
            dispatch=lambda job_id: run_dataset_import_task.apply_async(
                args=[job_id]
            ),
        )

    step("import_recovery", _recover_imports)
    step("import_retention", lambda: _prune_terminal_import_jobs(db, now))
    step("prediction_history_retention", lambda: _prune_prediction_history(db, now))
    step("recommendation_retention", lambda: _prune_recommendations(db, now))

    def _sweep_runs():
        total = 0
        user_ids = db.scalars(select(User.id).limit(1000)).all()
        for user_id in user_ids:
            total += len(
                crud.sweep_stale_queued_runs(
                    db,
                    requested_by=str(user_id),
                    older_than_seconds=settings.STALE_QUEUED_RUN_SECONDS,
                )
            )
        return total

    step("stale_queued_runs", _sweep_runs)
    step("expired_auth_state", lambda: _prune_expired_auth_state(db, now))
    step("storage_counters", lambda: _reconcile_storage_counters(db))
    step("scheduled_deletions", lambda: _execute_scheduled_deletions(db, now))

    def _benchmarks():
        from app.services.feature_selection_benchmark import prune_benchmarks

        count = prune_benchmarks(db)
        db.commit()
        return count

    step("benchmark_retention", _benchmarks)

    def _outbox():
        from app.services.email_outbox import dispatch_pending

        return dispatch_pending(db)

    step("email_outbox", _outbox)
    logger.info("Maintenance pass complete: %s", summary)
    return summary
