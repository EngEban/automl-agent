from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from sqlalchemy import select

from app.api.deps import CurrentUser, DB
from app.api.csrf import ACCESS_COOKIE
from app.api.routes.auth import _clear_auth_cookies
from app.db.models import RefreshSession
from app.schemas.account import (
    AccountProfileRead,
    AccountProfileUpdate,
    AccountSessionRead,
    DeactivateAccountRequest,
    PasswordChangeRequest,
)
from app.services import account_service, auth_service, email_outbox
from app.services.audit import record_audit


def _hide_account_on_desktop() -> None:
    """Account management does not exist on desktop.

    The single local user has no password to change, no email to
    verify, and no account to deactivate/delete through the API
    (deleting the app data directory is the desktop equivalent).
    404 for every account endpoint, before auth, so the surface is
    simply absent — matching credential auth on desktop.
    """
    from app.config.settings import is_desktop_local, settings

    if is_desktop_local(settings):
        raise HTTPException(status_code=404, detail="Not found")


router = APIRouter(dependencies=[Depends(_hide_account_on_desktop)])


def _raise_account_error(error: account_service.AccountServiceError) -> None:
    raise HTTPException(status_code=error.status_code, detail=error.detail) from None


def _current_session_id(request: Request, db: DB, user_id: str) -> str:
    token = request.headers.get("authorization", "")
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    else:
        token = request.cookies.get(ACCESS_COOKIE, "")
    payload = auth_service.decode_token(token) if token else None
    sid = payload.get("sid") if payload else None
    if (
        not payload
        or payload.get("type") != "access"
        or str(payload.get("sub")) != str(user_id)
        or not isinstance(sid, str)
        or not sid
    ):
        raise HTTPException(status_code=401, detail="Could not validate current session")
    row = db.scalars(
        select(RefreshSession).where(
            RefreshSession.id == sid,
            RefreshSession.user_id == user_id,
            RefreshSession.revoked_at.is_(None),
        )
    ).first()
    if row is None:
        raise HTTPException(status_code=401, detail="Current session has been revoked")
    expires_at = row.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= datetime.now(timezone.utc):
        raise HTTPException(status_code=401, detail="Current session has expired")
    return sid


@router.get("/profile", response_model=AccountProfileRead)
def get_profile(current_user: CurrentUser) -> AccountProfileRead:
    return AccountProfileRead.model_validate(current_user)


@router.patch("/profile", response_model=AccountProfileRead)
def patch_profile(payload: AccountProfileUpdate, request: Request, db: DB, current_user: CurrentUser):
    try:
        user = account_service.update_profile(
            db, str(current_user.id), str(payload.email), payload.current_password
        )
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    if user.pending_email:
        from app.config.settings import settings

        token = auth_service.create_access_token(
            {"sub": str(user.id), "type": "email_change", "email": user.pending_email},
            expires_minutes=settings.EMAIL_CHANGE_TOKEN_EXPIRE_MINUTES,
        )
        email_outbox.enqueue_email(
            db, "email_change", user.pending_email, {"token": token}
        )
        db.commit()
        try:
            from app.tasks.maintenance_tasks import dispatch_email_outbox_task

            dispatch_email_outbox_task.apply_async()
        except Exception:
            pass  # maintenance/beat delivers later (M-01)
    return AccountProfileRead.model_validate(user)


@router.post("/password", response_model=dict)
def patch_password(payload: PasswordChangeRequest, request: Request, db: DB, current_user: CurrentUser):
    current_sid = _current_session_id(request, db, str(current_user.id))
    try:
        account_service.change_password(
            db,
            str(current_user.id),
            current_sid,
            payload.current_password,
            payload.new_password,
        )
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    return {"message": "Password updated. Other active sessions were signed out."}


@router.get("/sessions", response_model=list[AccountSessionRead])
def get_sessions(
    request: Request, db: DB, current_user: CurrentUser,
    # BE-37 pagination must be capped at the API boundary too (the
    # service clamp alone leaves the OpenAPI contract unbounded and
    # silently accepts out-of-range values instead of 422).
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=100_000),
):
    current_sid = _current_session_id(request, db, str(current_user.id))
    return account_service.list_active_sessions(
        db, str(current_user.id), current_sid, limit=limit, offset=offset
    )


@router.delete("/sessions/{session_id}", response_model=dict)
def delete_session(session_id: str, request: Request, db: DB, current_user: CurrentUser):
    current_sid = _current_session_id(request, db, str(current_user.id))
    try:
        revoked = account_service.revoke_session(db, str(current_user.id), session_id, current_sid)
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    if not revoked:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"revoked": True}


@router.post("/sessions/revoke-others", response_model=dict)
def revoke_other_sessions(request: Request, db: DB, current_user: CurrentUser):
    current_sid = _current_session_id(request, db, str(current_user.id))
    count = account_service.revoke_other_sessions(db, str(current_user.id), current_sid)
    return {"revoked_count": count}


@router.get("/export")
def export_data(db: DB, current_user: CurrentUser):
    try:
        content = account_service.export_user_metadata(db, str(current_user.id))
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    return JSONResponse(
        content=jsonable_encoder(content),
        headers={"Content-Disposition": 'attachment; filename="melyron-account-data.json"'},
    )


@router.post("/deactivate", response_model=dict)
def deactivate(
    payload: DeactivateAccountRequest,
    request: Request,
    db: DB,
    response: Response,
    current_user: CurrentUser,
):
    try:
        account_service.deactivate_account(
            db,
            str(current_user.id),
            payload.current_password,
            payload.confirmation,
        )
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    response.status_code = 200
    _clear_auth_cookies(response)
    return {"deactivated": True, "message": "Account deactivated. Existing data remains retained."}


@router.get("/export/archive")
def export_archive(db: DB, current_user: CurrentUser):
    """Full data export: metadata + dataset/artifact files (M-09)."""
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask

    try:
        path = account_service.build_export_archive(db, str(current_user.id))
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    record_audit(
        db, "account.export_archive", actor_user_id=str(current_user.id),
        commit=True,
    )
    return FileResponse(
        path,
        media_type="application/zip",
        filename="melyron-account-export.zip",
        background=BackgroundTask(lambda: path.unlink(missing_ok=True)),
    )


@router.post("/delete", response_model=dict)
def delete_account(
    payload: DeactivateAccountRequest,
    db: DB,
    response: Response,
    current_user: CurrentUser,
):
    """Schedule full account deletion (M-09).

    Confirmation must be the literal DELETE. Data is hard-deleted
    after the retention window; the response states the window.
    """
    from app.config.settings import settings as _settings

    try:
        scheduled = account_service.schedule_account_deletion(
            db, str(current_user.id), payload.current_password,
            payload.confirmation,
        )
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    record_audit(
        db, "account.deletion_scheduled", actor_user_id=str(current_user.id),
        commit=True,
    )
    response.status_code = 200
    _clear_auth_cookies(response)
    return {
        "deletion_scheduled": True,
        "scheduled_at": scheduled.isoformat(),
        "retention_days": _settings.ACCOUNT_DELETION_RETENTION_DAYS,
        "message": (
            "Account deactivated now; all data is permanently deleted "
            f"after {_settings.ACCOUNT_DELETION_RETENTION_DAYS} days."
        ),
    }
