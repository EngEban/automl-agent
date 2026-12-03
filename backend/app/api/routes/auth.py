from __future__ import annotations
import logging
import secrets
import uuid
import hashlib
import base64
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy import select

from app.api.deps import DB, CurrentUser
from app.db.crud import get_user_by_email, create_user
from app.db.models import RefreshSession, User
from app.schemas.user import UserCreate, UserLogin, UserRead, Token
from app.services import auth_service, notification_service
from app.config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

ACCESS_COOKIE = "automl_access"
REFRESH_COOKIE = "automl_refresh"
CSRF_COOKIE = "automl_csrf"
GOOGLE_STATE_COOKIE = "automl_google_oauth"
GOOGLE_CALLBACK_PATH = "/api/auth/google/callback"
GOOGLE_ERROR_CODES = {
    "cancelled", "not_configured", "invalid_state", "invalid_response",
    "account_conflict", "account_inactive", "provider_unavailable",
}


def _cookie_options() -> dict:
    production = settings.ENVIRONMENT.strip().lower() == "production"
    secure = (
        settings.AUTH_COOKIE_SECURE
        if settings.AUTH_COOKIE_SECURE is not None
        else production
    )
    same_site = (
        settings.AUTH_COOKIE_SAMESITE.strip().lower()
        if settings.AUTH_COOKIE_SAMESITE
        else ("none" if production else "lax")
    )
    if same_site not in {"lax", "strict", "none"}:
        same_site = "none" if production else "lax"
    options = {
        "httponly": True,
        "secure": secure,
        "samesite": same_site,
        "path": "/",
    }
    if settings.AUTH_COOKIE_DOMAIN:
        options["domain"] = settings.AUTH_COOKIE_DOMAIN.strip().lower()
    return options


def _set_auth_cookies(response: Response, access_token: str, refresh_token: str) -> str:
    csrf_token = secrets.token_urlsafe(32)
    response.set_cookie(
        ACCESS_COOKIE,
        access_token,
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        **_cookie_options(),
    )
    refresh_options = _cookie_options()
    response.set_cookie(
        REFRESH_COOKIE,
        refresh_token,
        max_age=settings.REFRESH_TOKEN_EXPIRE_MINUTES * 60,
        **refresh_options,
    )
    csrf_options = _cookie_options()
    csrf_options["httponly"] = False
    response.set_cookie(CSRF_COOKIE, csrf_token, max_age=settings.REFRESH_TOKEN_EXPIRE_MINUTES * 60, **csrf_options)
    return csrf_token


def _clear_auth_cookies(response: Response) -> None:
    cookie_domain = (
        settings.AUTH_COOKIE_DOMAIN.strip().lower()
        if settings.AUTH_COOKIE_DOMAIN
        else None
    )
    for name in (ACCESS_COOKIE, REFRESH_COOKIE, CSRF_COOKIE):
        deletion = Response()
        deletion.delete_cookie(
            name,
            path="/",
            domain=cookie_domain,
            secure=_cookie_options()["secure"],
            samesite=_cookie_options()["samesite"],
        )
        response.headers.append("set-cookie", deletion.headers["set-cookie"])


def _normalized_origin(value: str) -> tuple[str, str, int] | None:
    if not isinstance(value, str) or not value or value.strip().lower() == "null":
        return None
    try:
        parsed = urlsplit(value.strip())
    except (TypeError, ValueError):
        return None
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query or parsed.fragment:
        return None
    if parsed.path not in {"", "/"}:
        return None
    hostname = parsed.hostname
    if not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if parsed.scheme.lower() == "https" else 80
    return parsed.scheme.lower(), hostname.rstrip(".").lower(), port


def _normalized_referer_origin(value: str) -> tuple[str, str, int] | None:
    if not isinstance(value, str) or not value or value.strip().lower() == "null":
        return None
    try:
        parsed = urlsplit(value.strip())
    except (TypeError, ValueError):
        return None
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    hostname = parsed.hostname
    if not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if parsed.scheme.lower() == "https" else 80
    return parsed.scheme.lower(), hostname.rstrip(".").lower(), port


def _trusted_origins() -> set[tuple[str, str, int]]:
    origins = set()
    for value in [settings.FRONTEND_URL, *settings.CORS_ORIGINS]:
        normalized = _normalized_origin(value)
        if normalized:
            origins.add(normalized)
    return origins


def _validate_csrf(request: Request) -> None:
    cookie = request.cookies.get(CSRF_COOKIE)
    header = request.headers.get("x-csrf-token")
    if not cookie or not header or not secrets.compare_digest(cookie, header):
        raise HTTPException(status_code=403, detail="Invalid CSRF token")

    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    if origin:
        candidate = _normalized_origin(origin)
        if candidate is not None and candidate in _trusted_origins():
            return
        raise HTTPException(status_code=403, detail="Invalid request origin")
    if referer:
        candidate = _normalized_referer_origin(referer)
        if candidate is not None and candidate in _trusted_origins():
            return
        raise HTTPException(status_code=403, detail="Invalid request origin")
    if settings.ENVIRONMENT.strip().lower() == "production":
        raise HTTPException(status_code=403, detail="Request origin is required")


def _clearing_error(status_code: int, detail: str) -> JSONResponse:
    response = JSONResponse(status_code=status_code, content={"detail": detail})
    _clear_auth_cookies(response)
    return response


def _set_access_cookie(response: Response, access_token: str) -> None:
    response.set_cookie(
        ACCESS_COOKIE,
        access_token,
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        **_cookie_options(),
    )


def _issue_login_tokens(db, response: Response, user: User) -> tuple[str, str]:
    session_id = str(uuid.uuid4())
    jti = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=settings.REFRESH_TOKEN_EXPIRE_MINUTES
    )
    db.add(RefreshSession(
        id=session_id,
        user_id=str(user.id),
        current_jti_hash=auth_service.refresh_jti_hash(jti),
        expires_at=expires_at,
    ))
    db.commit()

    access_token = auth_service.create_access_token({
        "sub": str(user.id),
        "type": "access",
        "sid": session_id,
    })
    refresh_token = auth_service.create_refresh_token({
        "sub": str(user.id),
        "type": "refresh",
        "sid": session_id,
        "jti": jti,
    })
    _set_auth_cookies(response, access_token, refresh_token)
    return access_token, refresh_token


def _active_refresh_session(db, session_id: str, user_id: str) -> RefreshSession | None:
    row = db.execute(
        select(RefreshSession).where(
            RefreshSession.id == session_id,
            RefreshSession.user_id == user_id,
        ).with_for_update()
    ).scalar_one_or_none()
    if row is None or row.revoked_at is not None:
        return None
    expires_at = row.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= datetime.now(timezone.utc):
        row.revoked_at = datetime.now(timezone.utc)
        db.commit()
        return None
    return row

@router.post("/register", response_model=dict)
def register(payload: UserCreate, db: DB):
    if get_user_by_email(db, payload.email):
        raise HTTPException(400, "Email already registered")
    
    hashed_pw = auth_service.get_password_hash(payload.password)
    user = create_user(
        db, 
        email=payload.email, 
        hashed_password=hashed_pw,
        is_active=False
    )
    
    token = auth_service.create_access_token({"sub": user.id, "type": "verify"})
    notification_service.send_verification_email(user.email, token)
    
    return {"message": "Registration successful. Please check your email to verify."}

@router.get("/verify-email")
def verify_email(token: str, db: DB):
    payload = auth_service.decode_token(token)
    if not payload or payload.get("type") != "verify":
        raise HTTPException(400, "Invalid or expired verification token")
        
    user_id = payload.get("sub")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")

    if user.deactivated_at is not None:
        raise HTTPException(403, "This account has been deactivated")
    if not user.is_active:
        user.is_active = True
        db.commit()
        
    return RedirectResponse(url=f"{settings.FRONTEND_URL}/login?verified=true")

@router.post("/login", response_model=Token)
def login(payload: UserLogin, response: Response, db: DB):
    user = get_user_by_email(db, payload.email)
    if not user or not user.hashed_password:
        raise HTTPException(401, "Invalid credentials")
    if not auth_service.verify_password(payload.password, user.hashed_password):
        raise HTTPException(401, "Invalid credentials")
    if user.deactivated_at is not None:
        raise HTTPException(403, "This account has been deactivated")
    if not user.is_active:
        raise HTTPException(403, "Please verify your email first")
        
    access_token, _refresh_token = _issue_login_tokens(db, response, user)
    return {"access_token": access_token, "token_type": "bearer", "user": user}

def _google_state_cookie_options() -> tuple[bool, str]:
    production = settings.ENVIRONMENT.strip().lower() == "production"
    try:
        redirect = urlsplit(settings.GOOGLE_REDIRECT_URI.strip())
        secure = production or redirect.scheme.lower() == "https" or redirect.hostname == "localhost"
    except (AttributeError, TypeError, ValueError):
        secure = production
    return secure, "none" if secure else "lax"


def _clear_google_state_cookie(response: Response) -> None:
    secure, same_site = _google_state_cookie_options()
    response.delete_cookie(
        GOOGLE_STATE_COOKIE,
        path=GOOGLE_CALLBACK_PATH,
        secure=secure,
        httponly=True,
        samesite=same_site,
    )


def _google_result_redirect(
    *, error: str, destination: str = "/workspace", clear_cookie: bool = True
) -> RedirectResponse:
    safe_code = error if error in GOOGLE_ERROR_CODES else "provider_unavailable"
    try:
        url = auth_service.google_frontend_redirect(
            destination=destination, result="error", error=safe_code
        )
    except auth_service.GoogleAuthServiceError:
        raise HTTPException(status_code=503, detail="Google sign-in is temporarily unavailable.") from None
    response = RedirectResponse(url=url, status_code=302)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    if clear_cookie:
        _clear_google_state_cookie(response)
    return response


@router.get("/google/start")
def google_login_start(db: DB, next: str | None = None):
    try:
        client_id, _secret, redirect_uri = auth_service.google_oauth_configuration()
        del client_id, redirect_uri
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(48)
        nonce = secrets.token_urlsafe(32)
        challenge = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode("ascii")).digest()
        ).rstrip(b"=").decode("ascii")
        authorization_url = auth_service.build_google_authorization_url(
            state=state,
            nonce=nonce,
            code_challenge=challenge,
        )
        signed_state = auth_service.create_google_oauth_state(
            state=state,
            verifier=verifier,
            nonce=nonce,
            destination=next or "/workspace",
        )
        auth_service.register_google_oauth_state(db, state)
    except auth_service.GoogleAuthServiceError as exc:
        return _google_result_redirect(
            error=exc.code,
            destination=next or "/workspace",
            clear_cookie=False,
        )
    except Exception as exc:
        db.rollback()
        logger.warning("Google OAuth initiation failed (error_type=%s)", type(exc).__name__)
        return _google_result_redirect(
            error="provider_unavailable",
            destination=next or "/workspace",
            clear_cookie=False,
        )

    response = RedirectResponse(url=authorization_url, status_code=302)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    secure, same_site = _google_state_cookie_options()
    response.set_cookie(
        GOOGLE_STATE_COOKIE,
        signed_state,
        max_age=auth_service.GOOGLE_OAUTH_STATE_TTL_SECONDS,
        httponly=True,
        secure=secure,
        samesite=same_site,
        path=GOOGLE_CALLBACK_PATH,
    )
    return response


@router.api_route("/google/callback", methods=["GET", "POST"])
async def google_callback(request: Request, db: DB):
    if request.method == "POST":
        params = await request.form()
    else:
        params = request.query_params
    code = params.get("code")
    state = params.get("state")
    provider_error = params.get("error")
    oauth_state = auth_service.read_google_oauth_state(
        request.cookies.get(GOOGLE_STATE_COOKIE),
        state if isinstance(state, str) else None,
    )
    if oauth_state is None:
        return _google_result_redirect(error="invalid_state")
    try:
        state_consumed = auth_service.consume_google_oauth_state(db, state)
    except Exception as exc:
        db.rollback()
        logger.warning("Google OAuth state verification failed (error_type=%s)", type(exc).__name__)
        return _google_result_redirect(error="provider_unavailable")
    if not state_consumed:
        return _google_result_redirect(error="invalid_state")
    destination = oauth_state["destination"]
    if provider_error:
        return _google_result_redirect(
            error="cancelled" if provider_error == "access_denied" else "invalid_response",
            destination=destination,
        )
    if not isinstance(code, str) or not code or len(code) > 4096:
        return _google_result_redirect(error="invalid_response", destination=destination)

    try:
        google_data = await auth_service.exchange_google_code(
            code=code,
            code_verifier=oauth_state["verifier"],
            nonce=oauth_state["nonce"],
        )
        user = auth_service.get_or_create_google_user(db, google_data)
    except auth_service.GoogleAuthServiceError as exc:
        return _google_result_redirect(error=exc.code, destination=destination)
    except auth_service.GoogleAccountConflict:
        return _google_result_redirect(error="account_conflict", destination=destination)
    except auth_service.GoogleAccountInactive:
        return _google_result_redirect(error="account_inactive", destination=destination)
    except ValueError:
        return _google_result_redirect(error="invalid_response", destination=destination)
    except Exception as exc:
        db.rollback()
        logger.warning("Google OAuth callback failed (error_type=%s)", type(exc).__name__)
        return _google_result_redirect(error="provider_unavailable", destination=destination)

    response = RedirectResponse(
        url=auth_service.google_frontend_redirect(
            destination=destination,
            result="success",
        ),
        status_code=302,
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    _issue_login_tokens(db, response, user)
    _clear_google_state_cookie(response)
    return response


@router.post("/google")
def reject_legacy_google_code_exchange():
    raise HTTPException(
        status_code=410,
        detail="Use the secure Google sign-in redirect flow.",
    )

@router.get("/me", response_model=UserRead)
def get_me(current_user: CurrentUser):
    return current_user


@router.get("/session", response_model=Token)
def restore_session(request: Request, response: Response, db: DB):
    access_token = request.cookies.get(ACCESS_COOKIE)
    if access_token:
        payload = auth_service.decode_token(access_token)
        if payload and payload.get("type") == "access":
            user_id = payload.get("sub")
            user = db.get(User, str(user_id)) if user_id else None
            if user is not None and user.is_active:
                sid = payload.get("sid")
                if isinstance(sid, str) and sid:
                    refresh_row = db.execute(
                        select(RefreshSession).where(
                            RefreshSession.id == str(sid),
                            RefreshSession.user_id == str(user.id),
                        )
                    ).scalar_one_or_none()
                    if refresh_row is None or refresh_row.revoked_at is not None:
                        return _clearing_error(401, "Session has been revoked")
                    expires_at = refresh_row.expires_at
                    if expires_at.tzinfo is None:
                        expires_at = expires_at.replace(tzinfo=timezone.utc)
                    if expires_at <= datetime.now(timezone.utc):
                        return _clearing_error(401, "Session has expired")
                    return {"access_token": access_token, "token_type": "bearer", "user": user}
                return _clearing_error(401, "Legacy untracked access session")
    raise HTTPException(status_code=401, detail="No valid access session")


@router.post("/refresh", response_model=Token)
def refresh_session(request: Request, response: Response, db: DB):
    refresh_token = request.cookies.get(REFRESH_COOKIE)
    if not refresh_token:
        return _clearing_error(401, "No valid refresh session")

    _validate_csrf(request)
    idempotency_key = request.headers.get("X-Refresh-Idempotency-Key")
    if not idempotency_key:
        return _clearing_error(400, "Refresh idempotency key is required")
    try:
        normalized_key = str(uuid.UUID(idempotency_key))
    except (ValueError, AttributeError, TypeError):
        return _clearing_error(400, "Refresh idempotency key is invalid")

    payload = auth_service.decode_token(refresh_token)
    if not payload or payload.get("type") != "refresh":
        return _clearing_error(401, "Invalid or expired refresh token")

    user_id = payload.get("sub")
    user = db.get(User, str(user_id)) if user_id else None
    if user is None or not user.is_active:
        return _clearing_error(401, "Session has been revoked")
    sid = payload.get("sid")
    jti = payload.get("jti")
    if not sid or not jti:
        return _clearing_error(401, "Refresh session is not tracked")

    row = _active_refresh_session(db, str(sid), str(user.id))
    if row is None:
        return _clearing_error(401, "Session has been revoked or expired")

    presented_hash = auth_service.refresh_jti_hash(str(jti))
    csrf_cookie = request.cookies.get(CSRF_COOKIE) or ""
    request_hash = auth_service.refresh_request_hash(
        normalized_key,
        presented_hash,
        csrf_cookie,
    )
    now = datetime.now(timezone.utc)

    if presented_hash == row.current_jti_hash:
        if (
            row.refresh_request_hash == request_hash
            and row.refresh_response_ciphertext
        ):
            stored = auth_service.decrypt_refresh_response(
                row.refresh_response_ciphertext
            )
            if stored:
                access_token = stored.get("access_token")
                refresh_token = stored.get("refresh_token")
                if isinstance(access_token, str) and isinstance(refresh_token, str):
                    _set_auth_cookies(response, access_token, refresh_token)
                    return {
                        "access_token": access_token,
                        "token_type": "bearer",
                        "user": user,
                    }

        new_jti = secrets.token_urlsafe(32)
        access_token = auth_service.create_access_token({
            "sub": str(user.id),
            "type": "access",
            "sid": str(sid),
        })
        rotated_refresh_token = auth_service.create_refresh_token({
            "sub": str(user.id),
            "type": "refresh",
            "sid": str(sid),
            "jti": new_jti,
        })
        row.current_jti_hash = auth_service.refresh_jti_hash(new_jti)
        row.refresh_request_hash = request_hash
        row.refresh_response_ciphertext = auth_service.encrypt_refresh_response({
            "access_token": access_token,
            "refresh_token": rotated_refresh_token,
        })
        row.updated_at = now
        db.commit()
        _set_auth_cookies(response, access_token, rotated_refresh_token)
        return {"access_token": access_token, "token_type": "bearer", "user": user}

    if (
        row.refresh_request_hash == request_hash
        and row.refresh_response_ciphertext
    ):
        stored = auth_service.decrypt_refresh_response(
            row.refresh_response_ciphertext
        )
        if stored:
            access_token = stored.get("access_token")
            refresh_token = stored.get("refresh_token")
            if isinstance(access_token, str) and isinstance(refresh_token, str):
                _set_auth_cookies(response, access_token, refresh_token)
                return {
                    "access_token": access_token,
                    "token_type": "bearer",
                    "user": user,
                }

    row.revoked_at = now
    row.reused_at = now
    db.commit()
    return _clearing_error(401, "Refresh-token reuse detected")


@router.post("/logout")
def logout(request: Request, response: Response, db: DB):
    _validate_csrf(request)
    sid = None
    sid_owner = None
    for cookie_name in (REFRESH_COOKIE, ACCESS_COOKIE):
        cookie = request.cookies.get(cookie_name)
        if cookie:
            payload = auth_service.decode_token(cookie)
            if payload and payload.get("sid"):
                sid = payload["sid"]
                sid_owner = payload.get("sub")
                break
    if not isinstance(sid, str) or not sid:
        return _clearing_error(401, "No server-tracked session to revoke")

    row = db.get(RefreshSession, sid)
    if row is None:
        return _clearing_error(401, "Refresh session is no longer available")
    if sid_owner is not None and str(row.user_id) != str(sid_owner):
        return _clearing_error(401, "Refresh session could not be verified")
    if row.revoked_at is None:
        row.revoked_at = datetime.now(timezone.utc)
        db.commit()
    _clear_auth_cookies(response)
    return {"message": "Logged out", "revoked": True}

@router.post("/push-subscription")
def save_push_subscription(subscription: dict, db: DB, current_user: CurrentUser):
    """Save the browser push notification subscription."""
    current_user.push_subscription = subscription
    db.commit()
    return {"message": "Push subscription saved successfully"}
