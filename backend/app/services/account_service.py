"""Account security and metadata operations built on the existing user/session tables."""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.db.models import (
    AIProviderProfile,
    AnalysisRun,
    Artifact,
    DatasetSource,
    ModelVersion,
    RefreshSession,
    Session,
    User,
    UserAgentProviderAssignment,
)
from app.services import auth_service
from app.services.model_registry import _owner_scoped_query, _serialize_item
from app.config.settings import settings
from app.utils.artifact_paths import resolve_artifact_path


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
    normalized = email.strip().lower()
    if user.google_id and normalized != user.email.strip().lower():
        raise AccountServiceError(409, "Email changes are unavailable for accounts linked to Google.")
    if normalized == user.email.strip().lower():
        user.pending_email = None
        db.commit()
        db.refresh(user)
        return user
    existing = db.scalar(
        select(User.id).where(func.lower(User.email) == normalized, User.id != user.id).limit(1)
    )
    if existing is not None:
        raise AccountServiceError(409, "That email address is already in use.")
    user.pending_email = normalized
    db.commit()
    db.refresh(user)
    return user


def confirm_email_change(db: DBSession, user_id: str, pending_email: str) -> User:
    """Apply a staged email change after new-address confirmation."""
    user = _locked_user(db, user_id)
    normalized = pending_email.strip().lower()
    if not user.pending_email or user.pending_email.strip().lower() != normalized:
        raise AccountServiceError(400, "Invalid or expired email change confirmation.")
    existing = db.scalar(
        select(User.id).where(func.lower(User.email) == normalized, User.id != user.id).limit(1)
    )
    if existing is not None:
        user.pending_email = None
        db.commit()
        raise AccountServiceError(409, "That email address is already in use.")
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
        )
    )
    db.commit()


def list_active_sessions(db: DBSession, user_id: str, current_session_id: str) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    rows = db.scalars(
        select(RefreshSession)
        .where(
            RefreshSession.user_id == user_id,
            RefreshSession.revoked_at.is_(None),
            RefreshSession.expires_at > now,
        )
        .order_by(RefreshSession.created_at.desc(), RefreshSession.id.asc())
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
        .values(revoked_at=now, refresh_request_hash=None, refresh_response_ciphertext=None)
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


def export_user_metadata(db: DBSession, user_id: str) -> dict[str, Any]:
    user = db.get(User, user_id)
    if user is None:
        raise AccountServiceError(404, "Account not found.")
    sessions = db.scalars(
        select(Session).where(Session.user_id == user_id).order_by(Session.created_at.asc())
    ).all()
    session_owner = {str(row.id): str(row.user_id) for row in sessions}
    runs = db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.requested_by == user_id)
        .order_by(AnalysisRun.created_at.asc())
    ).all()
    model_rows = db.execute(_owner_scoped_query(user_id).order_by(ModelVersion.created_at.asc())).all()
    artifact_rows = db.execute(
        select(Artifact, Session)
        .join(Session, Session.id == Artifact.session_id)
        .where(Session.user_id == user_id)
        .order_by(Artifact.created_at.asc())
    ).all()
    source_rows = db.execute(
        select(DatasetSource, Session)
        .join(Session, Session.id == DatasetSource.session_id)
        .where(Session.user_id == user_id)
        .order_by(DatasetSource.download_at.asc())
    ).all()
    profiles = db.scalars(
        select(AIProviderProfile).where(AIProviderProfile.user_id == user_id)
    ).all()
    assignments = db.scalars(
        select(UserAgentProviderAssignment).where(UserAgentProviderAssignment.user_id == user_id)
    ).all()

    return {
        "export_version": 1,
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
                "source_id": _safe_export_label(source.source_id),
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
                    next((getattr(s, "modality", "tabular") for s in sessions if str(s.id) == str(row.session_id)), "tabular"), 20
                ),
                "execution_kind": _safe_export_label(
                    (row.config_json or {}).get("execution_kind") if isinstance(row.config_json, dict) else None, 50
                ),
                "status": row.status,
                "current_step": _safe_export_label(row.current_step, 100),
                "progress_percent": row.progress_percent,
                "created_at": row.created_at,
                "started_at": row.started_at,
                "finished_at": row.finished_at,
                "updated_at": row.updated_at,
            }
            for row in runs if str(row.session_id) in session_owner
        ],
        "models": [_serialize_item(*row) for row in model_rows],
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
                    assignment.agent_role for assignment in assignments
                    if str(assignment.profile_id) == str(profile.id)
                ),
            }
            for profile in profiles
        ],
    }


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
        .values(revoked_at=now, refresh_request_hash=None, refresh_response_ciphertext=None)
    )
    db.execute(delete(UserAgentProviderAssignment).where(UserAgentProviderAssignment.user_id == user.id))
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
    db.commit()
