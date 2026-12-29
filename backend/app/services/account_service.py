"""Account security and metadata operations built on the existing user/session tables."""
from __future__ import annotations

from datetime import datetime, timezone
import re
import threading
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.db.models import (
    AIProviderProfile,
    AnalysisRun,
    Artifact,
    DatasetImportJob,
    DatasetSource,
    EmailOutbox,
    ModelVersion,
    NotebookOAuthState,
    NotebookProviderConnection,
    RefreshSession,
    Session,
    User,
    UserAgentProviderAssignment,
)
from app.services import auth_service
from app.services.model_registry import _owner_scoped_query, _serialize_item
from app.config.settings import settings
from app.utils.artifact_paths import resolve_artifact_path
from app.core.source_url import sanitize_source_path
from app.utils.emails import normalize_email


class AccountServiceError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


_SENSITIVE_EXPORT_TEXT = re.compile(
    r"(?:[a-z]:[\\/]|\\\\[^\\]+\\|file://|https?://|"
    r"\b(?:api[_ -]?key|token|password|secret|credential)\s*[:=]|"
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\b)",
    re.IGNORECASE,
)


def _safe_export_label(value: str | None, limit: int = 255) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        return None
    text = value.strip()
    if any(ord(char) < 32 for char in text) or _SENSITIVE_EXPORT_TEXT.search(text):
        return None
    return text


def lock_active_user(db: DBSession, user_id: str) -> User:
    user = db.scalars(select(User).where(User.id == user_id).with_for_update()).first()
    if user is None or not user.is_active or user.deactivated_at is not None:
        raise AccountServiceError(403, "This account is not active.")
    return user


def _locked_user(db: DBSession, user_id: str) -> User:
    user = db.scalars(select(User).where(User.id == user_id).with_for_update()).first()
    if user is None or user.deactivated_at is not None or not user.is_active:
        raise AccountServiceError(403, "This account is not active.")
    return user


def _check_password(user: User, password: str) -> None:
    if not user.hashed_password:
        raise AccountServiceError(403, "This account cannot re-authenticate with a password. Contact support.")
    if not auth_service.verify_password(password, user.hashed_password):
        raise AccountServiceError(401, "The current password is incorrect.")


def update_profile(db: DBSession, user_id: str, email: str, current_password: str) -> User:
    """Stage an email change; it applies only after the new address
    confirms via the verification link sent to it. Until then the
    current email stays the login and password-recovery address, so a
    typo cannot hand account recovery to a stranger."""
    user = _locked_user(db, user_id)
    _check_password(user, current_password)
    normalized = normalize_email(email)
    if user.google_id and normalized != normalize_email(user.email):
        raise AccountServiceError(409, "Email changes are unavailable for accounts linked to Google.")
    if normalized == normalize_email(user.email):
        user.pending_email = None
        db.commit()
        db.refresh(user)
        return user
    existing = db.scalar(
        select(User.id).where(
            (User.email == normalized) | (func.lower(User.email) == normalized),
            User.id != user.id,
        ).limit(1)
    )
    if existing is not None:
        raise AccountServiceError(409, "That email address is already in use.")
    user.pending_email = normalized
    db.commit()
    db.refresh(user)
    return user


def confirm_email_change(
    db: DBSession, user_id: str, pending_email: str,
    *, one_time_payload: dict | None = None,
) -> User:
    """Apply a staged email change after new-address confirmation.

    BE-35: when ``one_time_payload`` is given, the confirmation
    token is consumed in this same transaction, before commit — a
    replayed or racing confirmation can never apply the change
    without winning consumption, and consumption never persists
    without the change (or vice versa).
    """
    user = _locked_user(db, user_id)
    normalized = normalize_email(pending_email)
    if not user.pending_email or normalize_email(user.pending_email) != normalized:
        raise AccountServiceError(400, "Invalid or expired email change confirmation.")
    existing = db.scalar(
        select(User.id).where(
            (User.email == normalized) | (func.lower(User.email) == normalized),
            User.id != user.id,
        ).limit(1)
    )
    if existing is not None:
        user.pending_email = None
        db.commit()
        raise AccountServiceError(409, "That email address is already in use.")
    if one_time_payload is not None and not auth_service.consume_one_time_token(
        db, one_time_payload, "email_change"
    ):
        db.rollback()
        raise AccountServiceError(400, "Invalid or expired email change confirmation.")
    user.email = normalized
    user.pending_email = None
    # Email is the recovery identity; force re-login everywhere.
    now = datetime.now(timezone.utc)
    for session in db.execute(
        select(RefreshSession).where(RefreshSession.user_id == user.id)
    ).scalars():
        if session.revoked_at is None:
            session.revoked_at = now
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise AccountServiceError(409, "That email address is already in use.") from None
    db.refresh(user)
    return user

def change_password(
    db: DBSession,
    user_id: str,
    current_session_id: str,
    current_password: str,
    new_password: str,
) -> None:
    user = _locked_user(db, user_id)
    _check_password(user, current_password)
    if auth_service.verify_password(new_password, user.hashed_password):
        raise AccountServiceError(422, "Choose a password different from the current password.")
    old_hash = user.hashed_password
    new_hash = auth_service.get_password_hash(new_password)
    changed = db.execute(
        update(User)
        .where(User.id == user.id, User.hashed_password == old_hash)
        .values(hashed_password=new_hash)
    )
    if changed.rowcount != 1:
        db.rollback()
        raise AccountServiceError(409, "Account security changed in another request. Reload and try again.")
    now = datetime.now(timezone.utc)
    db.execute(
        update(RefreshSession)
        .where(RefreshSession.user_id == user.id, RefreshSession.id != current_session_id,
               RefreshSession.revoked_at.is_(None))
        .values(
            revoked_at=now,
            refresh_request_hash=None,
            refresh_response_ciphertext=None,
            refresh_response_expires_at=None,
        )
    )
    db.commit()


def list_active_sessions(
    db: DBSession, user_id: str, current_session_id: str,
    *, limit: int = 50, offset: int = 0,
) -> list[dict[str, Any]]:
    # BE-37: bounded page (the per-user session cap keeps this small,
    # but the list must never be unbounded by construction).
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    now = datetime.now(timezone.utc)
    rows = db.scalars(
        select(RefreshSession)
        .where(
            RefreshSession.user_id == user_id,
            RefreshSession.revoked_at.is_(None),
            RefreshSession.expires_at > now,
        )
        .order_by(RefreshSession.created_at.desc(), RefreshSession.id.asc())
        .limit(limit)
        .offset(offset)
    ).all()
    return [
        {
            "id": str(row.id),
            "created_at": row.created_at,
            "last_activity_at": row.updated_at,
            "expires_at": row.expires_at,
            "is_current": str(row.id) == current_session_id,
        }
        for row in rows
    ]


def revoke_session(db: DBSession, user_id: str, session_id: str, current_session_id: str) -> bool:
    if session_id == current_session_id:
        raise AccountServiceError(409, "Use Sign out to revoke the current session.")
    row = db.scalars(
        select(RefreshSession).where(
            RefreshSession.id == session_id,
            RefreshSession.user_id == user_id,
        ).with_for_update()
    ).first()
    if row is None:
        return False
    if row.revoked_at is None:
        row.revoked_at = datetime.now(timezone.utc)
        row.refresh_request_hash = None
        row.refresh_response_ciphertext = None
        row.refresh_response_expires_at = None
        db.commit()
    return True


def revoke_other_sessions(db: DBSession, user_id: str, current_session_id: str) -> int:
    now = datetime.now(timezone.utc)
    result = db.execute(
        update(RefreshSession)
        .where(
            RefreshSession.user_id == user_id,
            RefreshSession.id != current_session_id,
            RefreshSession.revoked_at.is_(None),
        )
        .values(revoked_at=now, refresh_request_hash=None, refresh_response_ciphertext=None, refresh_response_expires_at=None)
    )
    db.commit()
    return int(result.rowcount or 0)


def _file_available(path: str, session_id: str) -> bool:
    try:
        resolve_artifact_path(
            path,
            artifact_label="Export artifact",
            permitted_root=settings.STORAGE_DIR / "sessions" / session_id,
        )
        return True
    except Exception:
        return False


# Per-section ceiling for the metadata export (P-06): the export is
# built in memory, so each section is capped and any truncation is
# reported explicitly in the payload instead of silently dropping
# rows or growing without bound.
EXPORT_MAX_ROWS_PER_SECTION = 10_000


# BE-42: explicit export allowlist. The registry serializer is a UI
# projection and may grow internal fields; the account export must
# only ever emit these keys, whatever the serializer adds later.
_EXPORT_MODEL_FIELDS = (
    "id", "model_name", "version", "lifecycle_status", "modality",
    "experiment_id", "experiment_name", "experiment_created_at",
    "run_id", "session_id", "dataset_name", "task_type",
    "target_column", "created_at", "metrics", "version_count",
    "artifact_available",
)


def _export_model_projection(item: dict[str, Any]) -> dict[str, Any]:
    return {key: item.get(key) for key in _EXPORT_MODEL_FIELDS}


def export_user_metadata(db: DBSession, user_id: str) -> dict[str, Any]:
    user = db.get(User, user_id)
    if user is None:
        raise AccountServiceError(404, "Account not found.")
    cap = EXPORT_MAX_ROWS_PER_SECTION

    def _bounded(rows):
        rows = list(rows)
        return rows[:cap], len(rows) > cap

    sessions, truncated_datasets = _bounded(db.scalars(
        select(Session).where(Session.user_id == user_id)
        .order_by(Session.created_at.asc()).limit(cap + 1)
    ).all())
    session_owner = {str(row.id): str(row.user_id) for row in sessions}
    # BE-11: precompute lookup maps; the projections below used to
    # rescan sessions/assignments per row (quadratic at the caps).
    session_modality = {
        str(row.id): getattr(row, "modality", "tabular") for row in sessions
    }
    runs, truncated_runs = _bounded(db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.requested_by == user_id)
        .order_by(AnalysisRun.created_at.asc()).limit(cap + 1)
    ).all())
    model_rows, truncated_models = _bounded(db.execute(
        _owner_scoped_query(user_id)
        .order_by(ModelVersion.created_at.asc()).limit(cap + 1)
    ).all())
    artifact_rows, truncated_artifacts = _bounded(db.execute(
        select(Artifact, Session)
        .join(Session, Session.id == Artifact.session_id)
        .where(Session.user_id == user_id)
        .order_by(Artifact.created_at.asc()).limit(cap + 1)
    ).all())
    source_rows, truncated_sources = _bounded(db.execute(
        select(DatasetSource, Session)
        .join(Session, Session.id == DatasetSource.session_id)
        .where(Session.user_id == user_id)
        .order_by(DatasetSource.download_at.asc()).limit(cap + 1)
    ).all())
    profiles, truncated_profiles = _bounded(db.scalars(
        select(AIProviderProfile).where(AIProviderProfile.user_id == user_id)
        .limit(cap + 1)
    ).all())
    assignments, truncated_assignments = _bounded(db.scalars(
        select(UserAgentProviderAssignment)
        .where(UserAgentProviderAssignment.user_id == user_id).limit(cap + 1)
    ).all())
    roles_by_profile: dict[str, list[str]] = {}
    for assignment in assignments:
        roles_by_profile.setdefault(str(assignment.profile_id), []).append(
            assignment.agent_role
        )
    truncated = {
        "datasets": truncated_datasets,
        "dataset_sources": truncated_sources,
        "analysis_runs": truncated_runs,
        "models": truncated_models,
        "artifacts": truncated_artifacts,
        "ai_provider_profiles": truncated_profiles,
        "provider_assignments": truncated_assignments,
    }

    return {
        "export_version": 1,
        "truncated": truncated,
        "truncation_limit_per_section": cap,
        "scope": "Metadata only. Dataset files, model/report file contents, chat history, push tokens, credentials, and filesystem paths are excluded.",
        "account": {
            "id": str(user.id),
            "email": user.email,
            "is_active": user.is_active,
            "created_at": user.created_at,
            "deactivated_at": user.deactivated_at,
        },
        "datasets": [
            {
                "id": str(row.id),
                "name": _safe_export_label(row.name),
                "source_type": _safe_export_label(row.source_type, 50),
                "modality": _safe_export_label(getattr(row, "modality", "tabular"), 20),
                "target_column": _safe_export_label(row.target_column),
                "task_type": _safe_export_label(row.task_type, 50),
                "status": _safe_export_label(row.status, 50),
                "created_at": row.created_at,
                "updated_at": row.updated_at,
            }
            for row in sessions
        ],
        "dataset_sources": [
            {
                "dataset_id": str(session.id),
                "provider": _safe_export_label(source.provider, 50),
                # A URL-shaped source id gets the same path-secret
                # redaction as stored provenance (BE-39/BE-42).
                "source_id": _safe_export_label(
                    sanitize_source_path(source.source_id)
                    if isinstance(source.source_id, str)
                    else source.source_id
                ),
                "revision": _safe_export_label(source.revision, 100),
                "license": _safe_export_label(source.license, 100),
                "checksum": _safe_export_label(source.checksum),
                "download_at": source.download_at,
            }
            for source, session in source_rows if str(session.id) in session_owner
        ],
        "analysis_runs": [
            {
                "id": str(row.id),
                "dataset_id": str(row.session_id),
                "modality": _safe_export_label(
                    session_modality.get(str(row.session_id), "tabular"), 20
                ),
                "execution_kind": _safe_export_label(
                    (row.config_json or {}).get("execution_kind") if isinstance(row.config_json, dict) else None, 50
                ),
                "status": _safe_export_label(row.status, 50),
                "current_step": _safe_export_label(row.current_step, 100),
                "progress_percent": (
                    max(0, min(100, row.progress_percent))
                    if isinstance(row.progress_percent, (int, float))
                    else None
                ),
                "created_at": row.created_at,
                "started_at": row.started_at,
                "finished_at": row.finished_at,
                "updated_at": row.updated_at,
            }
            for row in runs if str(row.session_id) in session_owner
        ],
        "models": [
            _export_model_projection(_serialize_item(*row))
            for row in model_rows
        ],
        "artifacts": [
            {
                "id": str(artifact.id),
                "dataset_id": str(session.id),
                "type": _safe_export_label(artifact.artifact_type, 50),
                "created_at": artifact.created_at,
                "file_available": _file_available(artifact.file_path, str(session.id)),
            }
            for artifact, session in artifact_rows
        ],
        "ai_provider_profiles": [
            {
                "id": str(profile.id),
                "display_name": _safe_export_label(profile.display_name, 120),
                "provider": _safe_export_label(profile.provider_id, 50),
                "model": _safe_export_label(profile.model_identifier),
                "credential_configured": profile.credential_configured,
                "assigned_roles": sorted(
                    roles_by_profile.get(str(profile.id), [])
                ),
            }
            for profile in profiles
        ],
    }


def _wipe_account_secrets(db: DBSession, user: User) -> None:
    """Erase every stored secret for a deactivating/deleting account.

    BE-30: deactivate wiped AI-provider credentials and assignments
    but left notebook Google/Kaggle connection secrets, notebook
    OAuth state, pending email-outbox token payloads and import-job
    secrets; schedule-deletion did not even delete assignments.
    Both paths now share this wipe. Outbox rows have no user_id, so
    pending/sending rows addressed to the current or pending email
    are deleted (their payloads carry live one-time tokens).
    """
    recipients = {
        value for value in (user.email, user.pending_email) if value
    }
    user.pending_email = None
    db.execute(
        delete(UserAgentProviderAssignment).where(
            UserAgentProviderAssignment.user_id == user.id
        )
    )
    db.execute(
        update(AIProviderProfile)
        .where(AIProviderProfile.user_id == user.id)
        .values(
            credential_ciphertext=None,
            credential_key_version=None,
            connection_status=None,
            connection_error_code=None,
            last_connection_checked_at=None,
        )
    )
    db.execute(
        delete(NotebookProviderConnection).where(
            NotebookProviderConnection.user_id == user.id
        )
    )
    db.execute(
        delete(NotebookOAuthState).where(
            NotebookOAuthState.user_id == user.id
        )
    )
    if recipients:
        db.execute(
            delete(EmailOutbox).where(
                EmailOutbox.recipient.in_(recipients),
                EmailOutbox.status.in_(("pending", "sending")),
            )
        )
    db.execute(
        update(DatasetImportJob)
        .where(DatasetImportJob.user_id == user.id)
        .values(secret_ciphertext=None, secret_key_version=None)
    )


def deactivate_account(db: DBSession, user_id: str, password: str, confirmation: str) -> None:
    if confirmation != "DEACTIVATE":
        raise AccountServiceError(422, 'Type "DEACTIVATE" to confirm this action.')
    user = _locked_user(db, user_id)
    if user.hashed_password:
        _check_password(user, password)
    active_run = db.scalar(
        select(AnalysisRun.id)
        .where(
            AnalysisRun.requested_by == user.id,
            AnalysisRun.status.in_(ACTIVE_RUN_STATUSES),
        )
        .limit(1)
    )
    if active_run is not None:
        raise AccountServiceError(409, "Wait for active analysis operations to finish before deactivating this account.")

    now = datetime.now(timezone.utc)
    user.is_active = False
    user.deactivated_at = now
    user.push_subscription = None
    db.execute(
        update(RefreshSession)
        .where(RefreshSession.user_id == user.id, RefreshSession.revoked_at.is_(None))
        .values(revoked_at=now, refresh_request_hash=None, refresh_response_ciphertext=None, refresh_response_expires_at=None)
    )
    _wipe_account_secrets(db, user)
    db.commit()


def schedule_account_deletion(
    db: DBSession, user_id: str, password: str | None, confirmation: str
) -> datetime:
    """Schedule full deletion after the retention window (M-09).

    The account is deactivated immediately (sessions revoked,
    credentials wiped, like deactivate); maintenance hard-deletes
    rows and files once ACCOUNT_DELETION_RETENTION_DAYS elapse.
    Signing back in is impossible; support can cancel by clearing
    deletion_scheduled_at before the window ends.
    """
    if confirmation != "DELETE":
        raise AccountServiceError(422, 'Type "DELETE" to confirm this action.')
    user = _locked_user(db, user_id)
    if user.hashed_password:
        _check_password(user, password)
    active_run = db.scalar(
        select(AnalysisRun.id)
        .where(
            AnalysisRun.requested_by == user.id,
            AnalysisRun.status.in_(ACTIVE_RUN_STATUSES),
        )
        .limit(1)
    )
    if active_run is not None:
        raise AccountServiceError(
            409, "Wait for active analysis operations to finish first."
        )
    now = datetime.now(timezone.utc)
    user.deletion_scheduled_at = now
    user.is_active = False
    user.deactivated_at = now
    user.push_subscription = None
    db.execute(
        update(RefreshSession)
        .where(RefreshSession.user_id == user.id, RefreshSession.revoked_at.is_(None))
        .values(revoked_at=now, refresh_request_hash=None,
                refresh_response_ciphertext=None,
                refresh_response_expires_at=None)
    )
    _wipe_account_secrets(db, user)
    db.commit()
    return now


# BE-11: single-flight export builds per user (refcounted registry,
# same pattern as report locks). The synchronous ZIP build is also
# covered by the expensive-GET rate limit (M1); moving it to an
# async job with a download token remains future work — until then
# one build per user per process plus the quota bound is the cap.
_export_flights_guard = threading.Lock()
_export_flights: dict[str, list] = {}


def _acquire_export_flight(user_id: str):
    """Return a release callable, or None if a build is in flight."""
    key = str(user_id)
    with _export_flights_guard:
        entry = _export_flights.setdefault(key, [threading.Lock(), 0])
        entry[1] += 1
        lock = entry[0]
    if not lock.acquire(blocking=False):
        with _export_flights_guard:
            entry[1] -= 1
            if entry[1] <= 0:
                _export_flights.pop(key, None)
        return None

    def release() -> None:
        lock.release()
        with _export_flights_guard:
            current = _export_flights.get(key)
            if current is not None and current[0] is lock:
                current[1] -= 1
                if current[1] <= 0:
                    _export_flights.pop(key, None)

    return release


def build_export_archive(db: DBSession, user_id: str):
    """ZIP with metadata JSON + the user's own dataset/artifact files.

    Bounded by the storage quota and single-flight per user
    (BE-11); credentials/tokens/paths outside the user's session
    directories are never included (M-09). Returns a Path to a
    temp file the caller must delete.
    """
    release = _acquire_export_flight(user_id)
    if release is None:
        raise AccountServiceError(
            429,
            "An account export is already being prepared. "
            "Wait for it to finish before requesting another.",
        )
    try:
        return _build_export_archive(db, user_id)
    finally:
        release()


def _build_export_archive(db: DBSession, user_id: str):
    import json
    import tempfile
    import zipfile
    from pathlib import Path

    from fastapi.encoders import jsonable_encoder

    from app.services.session_service import SESSIONS_DIR

    metadata = export_user_metadata(db, user_id)
    metadata["scope"] = (
        "Metadata JSON plus your dataset and artifact files. "
        "Credentials, tokens and push subscriptions are excluded."
    )
    session_ids = [
        str(row)
        for row in db.scalars(
            select(Session.id).where(Session.user_id == user_id)
        ).all()
    ]
    handle = tempfile.NamedTemporaryFile(
        prefix="melyron-export-", suffix=".zip", delete=False
    )
    total = 0
    limit = settings.MAX_STORAGE_BYTES_PER_USER
    with zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "account-data.json",
            json.dumps(jsonable_encoder(metadata), indent=2),
        )
        for session_id in session_ids:
            session_dir = Path(SESSIONS_DIR) / session_id
            if not session_dir.is_dir():
                continue
            for file_path in sorted(session_dir.rglob("*")):
                if not file_path.is_file() or file_path.is_symlink():
                    continue
                if file_path.name.endswith(".sig.json"):
                    continue
                total += file_path.stat().st_size
                if total > limit:
                    handle.close()
                    Path(handle.name).unlink(missing_ok=True)
                    raise AccountServiceError(
                        413, "Export exceeds the storage quota."
                    )
                archive.write(
                    file_path,
                    arcname=f"datasets/{session_id}/"
                    + str(file_path.relative_to(session_dir)),
                )
    handle.close()
    return Path(handle.name)
