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

from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session as DBSession

from app.config.settings import is_desktop_local, settings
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
    # BE-19: the stored refresh response contains a live refresh
    # token; clear it once its short idempotency window passes (or if
    # a legacy row has ciphertext with no expiry at all).
    result = db.execute(
        update(RefreshSession)
        .where(
            RefreshSession.refresh_response_ciphertext.is_not(None),
            or_(
                RefreshSession.refresh_response_expires_at.is_(None),
                RefreshSession.refresh_response_expires_at <= now,
            ),
        )
        .values(
            refresh_response_ciphertext=None,
            refresh_request_hash=None,
            refresh_response_expires_at=None,
        )
    )
    counts["refresh_response_ciphertexts"] = int(result.rowcount or 0)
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
    # BE-M10: invite-use rows are the invite quota counter, not just
    # audit history — purging them after the retention window reset
    # every code's quota. They are exempt from retention deletion
    # (one small row per invited registration, hash-only target).
    result = db.execute(
        delete(AuditLog).where(
            AuditLog.created_at
            < now - timedelta(days=settings.AUDIT_LOG_RETENTION_DAYS),
            AuditLog.event != "auth.invite_used",
        )
    )
    counts["audit_logs"] = int(result.rowcount or 0)
    db.commit()
    return counts


def _iter_user_id_pages(db: DBSession, *, page_size: int = 500):
    """Keyset-paginate user ids (BE-20).

    The old ``limit(1000)`` scans silently stopped reconciling /
    sweeping every user past the first thousand. Keyset on the
    primary key walks the whole table in bounded pages and is
    stable under concurrent inserts/deletes.
    """
    last_id: str | None = None
    while True:
        stmt = select(User.id).order_by(User.id.asc()).limit(page_size)
        if last_id is not None:
            stmt = stmt.where(User.id > last_id)
        page = [str(uid) for uid in db.scalars(stmt).all()]
        if not page:
            return
        yield page
        if len(page) < page_size:
            return
        last_id = page[-1]


def _reconcile_storage_counters(db: DBSession) -> dict[str, int]:
    """Refresh per-user storage counters from disk; flag over-quota (H-04)."""
    from app.services.session_service import user_storage_usage_bytes

    over = 0
    updated = 0
    for page in _iter_user_id_pages(db):
        for user_id in page:
            user = db.get(User, user_id)
            if user is None:
                continue
            used = user_storage_usage_bytes(db, user_id, force=True)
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


def _collect_user_file_plan(db: DBSession, user: User) -> dict:
    """Enumerate every file owned by ``user`` across all storage roots.

    Collection reads DB rows, so it must run before the account rows
    are deleted; the actual unlinking is deferred to
    ``_delete_collected_user_files`` so the caller can commit the DB
    deletion first (audit Low: files-first meant a failed commit
    left a live account whose files were already gone).


    BE-20: the old pass removed only session directories and artifact
    ``file_path`` rows (with a ``.sig`` suffix bug — sidecars are
    ``.sig.json``), leaving uploads, flat reports/models, image
    run directories, figures, import staging, UCI previews and
    gradcam caches behind after hard deletion. Enumeration now
    covers: session dirs, upload originals, artifact file/meta paths
    and storage_id report siblings, model-version artifacts, legacy
    task-id model/report files, image model/report run dirs, figure
    dirs, import-job staging, owner-prefixed UCI previews, and
    gradcam cache entries naming an owned session. Files still
    referenced by another user's rows are preserved. Everything is
    contained under STORAGE_DIR; symlinks are unlinked, never
    followed.
    """
    import hashlib
    import json
    from pathlib import Path

    from app.db.models import (
        AnalysisRun,
        Artifact,
        Experiment,
        ModelVersion,
        Session as SessionModel,
    )

    storage_root = Path(settings.STORAGE_DIR).resolve(strict=False)
    sessions = db.execute(
        select(SessionModel.id, SessionModel.source_path).where(
            SessionModel.user_id == user.id
        )
    ).all()
    session_ids = [str(row[0]) for row in sessions]
    runs = db.execute(
        select(AnalysisRun.id, AnalysisRun.task_id).where(
            AnalysisRun.requested_by == user.id
        )
    ).all()
    run_ids = [str(row[0]) for row in runs]
    task_ids = [str(row[1]) for row in runs if row[1]]

    candidate_files: set[Path] = set()
    candidate_dirs: set[Path] = set()

    def add_file(raw) -> None:
        if isinstance(raw, str) and raw:
            candidate_files.add(Path(raw))

    for _sid, source_path in sessions:
        add_file(source_path)
    artifact_rows = db.execute(
        select(Artifact.file_path, Artifact.meta)
        .join(SessionModel, Artifact.session_id == SessionModel.id)
        .where(SessionModel.user_id == user.id)
    ).all()
    meta_path_keys = {
        "pdf_path", "html_path", "metadata_path", "notebook_path",
        "cleaned_data_path", "figure_path", "output_path",
    }
    for file_path, meta in artifact_rows:
        add_file(file_path)
        if isinstance(meta, dict):
            for key in meta_path_keys:
                value = meta.get(key)
                if isinstance(value, str):
                    add_file(value)
                elif isinstance(value, list):
                    for item in value:
                        add_file(item)
            storage_id = meta.get("storage_id")
            if isinstance(storage_id, str) and storage_id:
                report_root = Path(settings.REPORT_DIR)
                if report_root.is_dir() and not report_root.is_symlink():
                    for sibling in report_root.glob(f"{storage_id}.*"):
                        candidate_files.add(sibling)
    model_uris = db.scalars(
        select(ModelVersion.artifact_uri)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .join(SessionModel, Experiment.session_id == SessionModel.id)
        .where(SessionModel.user_id == user.id)
    ).all()
    for uri in model_uris:
        add_file(uri)
    staged_paths = db.scalars(
        select(DatasetImportJob.staged_path).where(
            DatasetImportJob.user_id == user.id
        )
    ).all()
    imports_root = (Path(settings.UPLOAD_DIR) / "imports").resolve(
        strict=False
    )
    for staged in staged_paths:
        add_file(staged)
        if isinstance(staged, str) and staged:
            parent = Path(staged).resolve(strict=False).parent
            try:
                parent.relative_to(imports_root)
            except ValueError:
                continue
            if parent != imports_root:
                candidate_dirs.add(parent)

    for session_id in session_ids:
        candidate_dirs.add(Path(settings.STORAGE_DIR) / "sessions" / session_id)
        candidate_dirs.add(Path(settings.FIGURE_DIR) / session_id)
        upload_root = Path(settings.UPLOAD_DIR)
        if upload_root.is_dir() and not upload_root.is_symlink():
            for upload in upload_root.glob(f"{session_id}.*"):
                candidate_files.add(upload)
    for run_id in run_ids:
        candidate_dirs.add(Path(settings.MODEL_DIR) / "image" / run_id)
        candidate_dirs.add(Path(settings.REPORT_DIR) / "image" / run_id)
        candidate_dirs.add(Path(settings.FIGURE_DIR) / run_id)
    for task_id in task_ids:
        candidate_files.add(Path(settings.MODEL_DIR) / f"{task_id}.pkl")
        report_root = Path(settings.REPORT_DIR)
        if report_root.is_dir() and not report_root.is_symlink():
            for sibling in report_root.glob(f"{task_id}.*"):
                candidate_files.add(sibling)
    # UCI/URL import previews are owner-prefixed by user-id hash.
    preview_dir = Path(settings.STORAGE_DIR) / ".uci-import-previews"
    if preview_dir.is_dir() and not preview_dir.is_symlink():
        prefix = hashlib.sha256(str(user.id).encode()).hexdigest()[:16]
        for preview in preview_dir.glob(f"{prefix}-*"):
            candidate_files.add(preview)
    # Gradcam cache entries name their session in the JSON payload.
    gradcam_dir = Path(settings.REPORT_DIR) / "image" / "gradcam"
    if gradcam_dir.is_dir() and not gradcam_dir.is_symlink() and session_ids:
        owned = set(session_ids)
        for entry in gradcam_dir.glob("*.json"):
            if entry.is_symlink() or not entry.is_file():
                continue
            try:
                payload = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and str(
                payload.get("session_id")
            ) in owned:
                candidate_files.add(entry)

    # Preserve files another user's rows still reference (shared
    # legacy paths); exact-path lookup only, bounded by candidates.
    candidate_strings = sorted({str(p) for p in candidate_files})
    shared: set[str] = set()
    for start in range(0, len(candidate_strings), 500):
        chunk = candidate_strings[start:start + 500]
        shared.update(
            db.scalars(
                select(Artifact.file_path)
                .join(SessionModel, Artifact.session_id == SessionModel.id)
                .where(
                    Artifact.file_path.in_(chunk),
                    SessionModel.user_id != user.id,
                )
            ).all()
        )
        shared.update(
            db.scalars(
                select(SessionModel.source_path).where(
                    SessionModel.source_path.in_(chunk),
                    SessionModel.user_id != user.id,
                )
            ).all()
        )
        shared.update(
            db.scalars(
                select(ModelVersion.artifact_uri)
                .join(
                    Experiment,
                    ModelVersion.experiment_id == Experiment.id,
                )
                .join(
                    SessionModel,
                    Experiment.session_id == SessionModel.id,
                )
                .where(
                    ModelVersion.artifact_uri.in_(chunk),
                    SessionModel.user_id != user.id,
                )
            ).all()
        )

    # BE-M9: candidate dirs/files are built from the configured
    # UPLOAD/REPORT/FIGURE/MODEL roots, which BE-25 allows outside
    # STORAGE_DIR; containment only under STORAGE_DIR silently left
    # those files behind on account deletion.
    permitted_roots = [storage_root] + [
        Path(configured).resolve(strict=False)
        for configured in (
            settings.UPLOAD_DIR, settings.REPORT_DIR,
            settings.FIGURE_DIR, settings.MODEL_DIR,
        )
    ]

    def contained(path: Path) -> Path | None:
        try:
            resolved = path.resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            return None
        for root in permitted_roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        return None

    return {
        "dirs": candidate_dirs,
        "files": candidate_files,
        "shared": shared,
        "contained": contained,
    }


def _delete_collected_user_files(plan: dict) -> None:
    """Unlink a plan from ``_collect_user_file_plan`` (post-commit)."""
    import shutil
    from pathlib import Path

    contained = plan["contained"]
    shared = plan["shared"]
    for directory in plan["dirs"]:
        if directory.is_symlink():
            directory.unlink(missing_ok=True)
            continue
        resolved = contained(directory)
        if resolved is not None and resolved.is_dir():
            shutil.rmtree(resolved, ignore_errors=True)
    for candidate in plan["files"]:
        if str(candidate) in shared:
            continue
        if candidate.is_symlink():
            candidate.unlink(missing_ok=True)
            continue
        resolved = contained(candidate)
        if resolved is None or not resolved.is_file():
            continue
        resolved.unlink(missing_ok=True)
        # Sidecar suffix is .sig.json (the old .sig never matched).
        Path(str(resolved) + ".sig.json").unlink(missing_ok=True)
        Path(str(resolved) + ".sig").unlink(missing_ok=True)


def _execute_scheduled_deletions(db: DBSession, now: datetime) -> int:
    """Hard-delete accounts past the retention window (M-09).

    Never on desktop: account deletion is not a desktop feature (the
    endpoints 404), the desktop session clears any stale schedule,
    and maintenance must not erase the single local user's data
    before that first session happens.
    """
    if is_desktop_local(settings):
        return 0
    cutoff = now - timedelta(days=settings.ACCOUNT_DELETION_RETENTION_DAYS)
    users = db.scalars(
        select(User).where(
            User.deletion_scheduled_at.is_not(None),
            User.deletion_scheduled_at <= cutoff,
        ).limit(50)
    ).all()
    deleted = 0
    for user in users:
        # Audit Low (ordering): collect the file plan while the rows
        # exist, commit the DB deletion, and only then unlink files.
        # A failed commit now leaves the account and its files
        # intact for the next pass; a failed unlink after commit
        # leaves orphan files (logged, reclaimable) instead of a
        # live account with its data destroyed.
        plan = _collect_user_file_plan(db, user)
        user_id = str(user.id)
        from app.services.audit import record_audit

        record_audit(db, "account.deleted", actor_user_id=user_id)
        db.delete(user)
        db.commit()
        deleted += 1
        try:
            _delete_collected_user_files(plan)
        except Exception:
            logger.exception(
                "Account %s deleted but file cleanup failed; "
                "orphaned files may remain under storage roots",
                user_id,
            )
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

    def _recover_benchmarks():
        from app.services.feature_selection_benchmark import (
            recover_stale_benchmarks,
        )
        from app.tasks.feature_selection_benchmark_tasks import (
            run_feature_selection_benchmark_task,
        )

        return recover_stale_benchmarks(
            db,
            dispatch=lambda benchmark_id: (
                run_feature_selection_benchmark_task.apply_async(
                    args=[benchmark_id], task_id=benchmark_id
                )
            ),
        )

    # Benchmarks orphaned by a lost broker message (no redelivery
    # on the desktop SQLite broker) previously waited forever for
    # an idempotent replay; the lease-fenced sweeper re-dispatches
    # them like import recovery does.
    step("benchmark_recovery", _recover_benchmarks)

    def _desktop_reconciliation():
        from app.services.desktop_reconciliation import (
            reconcile_desktop_broker,
        )

        return reconcile_desktop_broker(db, now=now)

    # Desktop SQLite broker/result pruning, orphaned-delivery restore,
    # and stuck-run reconciliation; a no-op on the web profile.
    step("desktop_reconciliation", _desktop_reconciliation)
    step("import_retention", lambda: _prune_terminal_import_jobs(db, now))
    step("prediction_history_retention", lambda: _prune_prediction_history(db, now))
    step("recommendation_retention", lambda: _prune_recommendations(db, now))

    def _sweep_runs():
        total = 0
        user_ids = [
            uid for page in _iter_user_id_pages(db) for uid in page
        ]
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
        if is_desktop_local(settings):
            # No mail on desktop; a stale outbox row from an old
            # install must not be sent from the sidecar.
            return {"skipped": "desktop"}
        from app.services.email_outbox import dispatch_pending

        return dispatch_pending(db)

    step("email_outbox", _outbox)
    logger.info("Maintenance pass complete: %s", summary)
    return summary
