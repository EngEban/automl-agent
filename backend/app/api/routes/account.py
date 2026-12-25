from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request, Response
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
from app.services import account_service, auth_service, notification_service

router = APIRouter()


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
        token = auth_service.create_access_token(
            {"sub": str(user.id), "type": "email_change", "email": user.pending_email}
        )
        notification_service.send_email_change_email(user.pending_email, token)
    return AccountProfileRead.model_validate(user)


@router.post("/password")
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
def get_sessions(request: Request, db: DB, current_user: CurrentUser):
    current_sid = _current_session_id(request, db, str(current_user.id))
    return account_service.list_active_sessions(db, str(current_user.id), current_sid)


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str, request: Request, db: DB, current_user: CurrentUser):
    current_sid = _current_session_id(request, db, str(current_user.id))
    try:
        revoked = account_service.revoke_session(db, str(current_user.id), session_id, current_sid)
    except account_service.AccountServiceError as exc:
        _raise_account_error(exc)
    if not revoked:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"revoked": True}


@router.post("/sessions/revoke-others")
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
        headers={"Content-Disposition": 'attachment; filename="automl-account-data.json"'},
    )


@router.post("/deactivate")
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
