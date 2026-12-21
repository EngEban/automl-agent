"""
FastAPI dependencies.
"""
from __future__ import annotations

from typing import Annotated
from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session as DBSession

from app.db.session import get_db
from app.db.models import RefreshSession, User
from app.services.auth_service import decode_token
from app.api.csrf import ACCESS_COOKIE, MUTATING_METHODS, validate_csrf

DB = Annotated[DBSession, Depends(get_db)]

# Use HTTPBearer instead of OAuth2PasswordBearer
security_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    request: Request,
    db: DB,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security_scheme)]
) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    token = credentials.credentials if credentials is not None else request.cookies.get(ACCESS_COOKIE)
    if not token:
        raise credentials_exception

    # Only ambient browser-cookie authentication needs CSRF protection. Bearer
    # credentials are explicitly supplied by the caller and remain unaffected.
    if credentials is None and request.method.upper() in MUTATING_METHODS:
        validate_csrf(request)

    payload = decode_token(token)

    if not payload or "sub" not in payload:
        raise credentials_exception

    # Reject tokens issued for non-access purposes (e.g. email verification).
    token_type = payload.get("type")
    if token_type != "access":
        raise credentials_exception

    user_id = payload["sub"]
    user = db.get(User, user_id)

    if user is None:
        raise credentials_exception

    if not user.is_active:
        raise HTTPException(status_code=403, detail="Inactive user")
    if user.deactivated_at is not None:
        raise HTTPException(status_code=403, detail="Inactive user")

    sid = payload.get("sid")
    if not isinstance(sid, str) or not sid:
        # Legacy access tokens without a server-tracked session are intentionally
        # rejected: they cannot be revoked and may outlive the P0.3 migration.
        raise credentials_exception
    refresh_session = db.get(RefreshSession, sid)
    if (
        refresh_session is None
        or str(refresh_session.user_id) != str(user_id)
        or refresh_session.revoked_at is not None
    ):
        raise credentials_exception
    expires_at = refresh_session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= datetime.now(timezone.utc):
        raise credentials_exception

    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
