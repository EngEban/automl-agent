from __future__ import annotations
import asyncio
import logging
import secrets
import threading
import uuid
import hashlib
import base64
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.exc import IntegrityError

from app.api.deps import DB, CurrentUser
from app.api.csrf import ACCESS_COOKIE, CSRF_COOKIE, validate_csrf as _validate_csrf
from app.db.crud import get_user_by_email
from app.db.models import AuditLog, RefreshSession, User
from app.schemas.user import EmailRequest, PasswordResetRequest, PushSubscription, DisplayNameUpdate, UserCreate, UserLogin, UserRead, Token
from app.services import account_service, auth_service, email_outbox
from app.services.audit import record_audit
from app.config.settings import is_desktop_local, is_remote_deployment, settings
from app.services.desktop_launch import LAUNCH_SECRET_HEADER, launch_secret_matches

logger = logging.getLogger(__name__)
router = APIRouter()

REFRESH_COOKIE = "automl_refresh"
# The refresh token is read only by /auth/refresh and /auth/logout,
# mounted at both /api/auth and the /api/v1/auth alias. One cookie
# per prefix (same name/value) keeps it off every other /api/*
# request; the old single Path=/api cookie rode on all of them
# (audit Low, supersedes the BE-33 tradeoff). Browsers send only the
# cookie whose Path matches, so rotation state is not doubled.
REFRESH_COOKIE_PATHS = ("/api/auth", "/api/v1/auth")
DESKTOP_LOCAL_EMAIL = "local@melyron.desktop"
DESKTOP_SESSION_HEADER = "x-melyron-desktop-session"
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
# Serializes get-or-create of the single desktop user (the sidecar
# is one uvicorn process; SQLite has no advisory lock to lean on).
_DESKTOP_SESSION_LOCK = threading.Lock()
GOOGLE_STATE_COOKIE = "automl_google_oauth"
GOOGLE_CALLBACK_PATH = "/api/auth/google/callback"
GOOGLE_ERROR_CODES = {
    "cancelled", "not_configured", "invalid_state", "invalid_response",
    "account_conflict", "account_inactive", "provider_unavailable",
    "registration_closed",
}


def _is_desktop_local() -> bool:
    """Desktop sidecar profile that is not exposed as a remote deploy.

    Every desktop-only auth behaviour keys off this, never off the
    ENVIRONMENT string alone: a desktop profile accidentally exposed
    with public URLs is remote again and keeps full web auth.
    """
    return is_desktop_local(settings)


def _require_web_auth() -> None:
    """Credential auth does not exist on desktop (auto local session).

    404 rather than 403: the endpoints are simply not part of the
    desktop product surface.
    """
    if _is_desktop_local():
        raise HTTPException(status_code=404, detail="Not found")


def _cookie_options() -> dict:
    production = is_remote_deployment(settings)
    secure = (
        settings.AUTH_COOKIE_SECURE
        if settings.AUTH_COOKIE_SECURE is not None
        else production
    )
    # Default Lax everywhere (M-02); SameSite=None only when the
    # operator explicitly configures a genuine cross-site deployment.
    same_site = (
        settings.AUTH_COOKIE_SAMESITE.strip().lower()
        if settings.AUTH_COOKIE_SAMESITE
        else "lax"
    )
    if same_site not in {"lax", "strict", "none"}:
        same_site = "lax"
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
    for refresh_path in REFRESH_COOKIE_PATHS:
        refresh_options = _cookie_options()
        refresh_options["path"] = refresh_path
        response.set_cookie(
            REFRESH_COOKIE,
            refresh_token,
            max_age=settings.REFRESH_TOKEN_EXPIRE_MINUTES * 60,
            **refresh_options,
        )
    # Expire the legacy broad Path=/api cookie so existing clients
    # stop sending the refresh token to non-auth endpoints at their
    # next login/rotation instead of at its natural expiry.
    legacy = Response()
    legacy.delete_cookie(
        REFRESH_COOKIE,
        path="/api",
        domain=_cookie_options().get("domain"),
        secure=_cookie_options()["secure"],
        samesite=_cookie_options()["samesite"],
    )
    response.headers.append("set-cookie", legacy.headers["set-cookie"])
    csrf_options = _cookie_options()
    csrf_options["httponly"] = False
    response.set_cookie(CSRF_COOKIE, csrf_token, max_age=settings.REFRESH_TOKEN_EXPIRE_MINUTES * 60, **csrf_options)
    # Desktop/cross-origin frontends (Tauri webview origin != API
    # origin) cannot read the CSRF cookie via document.cookie, so the
    # same token is also delivered as a header for in-memory storage.
    # The double-submit check itself is unchanged.
    response.headers["X-CSRF-Token"] = csrf_token
    return csrf_token


def _clear_auth_cookies(response: Response) -> None:
    cookie_domain = (
        settings.AUTH_COOKIE_DOMAIN.strip().lower()
        if settings.AUTH_COOKIE_DOMAIN
        else None
    )
    for name, cookie_path in (
        (ACCESS_COOKIE, "/"),
        *((REFRESH_COOKIE, path) for path in REFRESH_COOKIE_PATHS),
        (REFRESH_COOKIE, "/api"),  # legacy broad-path cookie
        (REFRESH_COOKIE, "/"),  # legacy pre-M-02 cookie
        (CSRF_COOKIE, "/"),
    ):
        deletion = Response()
        deletion.delete_cookie(
            name,
            path=cookie_path,
            domain=cookie_domain,
            secure=_cookie_options()["secure"],
            samesite=_cookie_options()["samesite"],
        )
        response.headers.append("set-cookie", deletion.headers["set-cookie"])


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
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(
        minutes=settings.REFRESH_TOKEN_EXPIRE_MINUTES
    )
    # BE-37: prune this user's expired sessions and cap active ones,
    # revoking the oldest first, in the same transaction as issuance
    # so the ceiling holds even under concurrent logins that
    # serialize on the user row lock below.
    db.execute(
        select(User.id).where(User.id == str(user.id)).with_for_update()
    )
    db.execute(
        delete(RefreshSession).where(
            RefreshSession.user_id == str(user.id),
            RefreshSession.expires_at <= now,
        ),
        execution_options={"synchronize_session": False},
    )
    active_ids = db.scalars(
        select(RefreshSession.id)
        .where(
            RefreshSession.user_id == str(user.id),
            RefreshSession.revoked_at.is_(None),
            RefreshSession.expires_at > now,
        )
        .order_by(RefreshSession.created_at.asc(), RefreshSession.id.asc())
        .with_for_update()
    ).all()
    excess = len(active_ids) + 1 - settings.MAX_ACTIVE_REFRESH_SESSIONS_PER_USER
    if excess > 0:
        db.execute(
            update(RefreshSession)
            .where(RefreshSession.id.in_(active_ids[:excess]))
            .execution_options(synchronize_session=False)
            .values(
                revoked_at=now,
                refresh_request_hash=None,
                refresh_response_ciphertext=None,
                refresh_response_expires_at=None,
            )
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


def _stored_refresh_response(row, now: datetime) -> dict | None:
    """Replayable refresh response, only inside its idempotency window.

    BE-19: the ciphertext contains a live refresh token, so it expires
    after REFRESH_IDEMPOTENCY_WINDOW_SECONDS and is cleared on first
    sight past expiry (maintenance clears it even without a replay).
    Legacy rows with ciphertext but no expiry are treated as expired.
    Clearing is staged on the row; the caller's commit persists it.
    """
    if not row.refresh_response_ciphertext:
        return None
    expires_at = getattr(row, "refresh_response_expires_at", None)
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at is None or expires_at <= now:
        row.refresh_response_ciphertext = None
        row.refresh_request_hash = None
        row.refresh_response_expires_at = None
        return None
    return auth_service.decrypt_refresh_response(
        row.refresh_response_ciphertext
    )


def _queue_email(db, kind: str, recipient: str, token: str) -> None:
    """Enqueue via the outbox (M-01) and nudge the delivery task."""
    email_outbox.enqueue_email(db, kind, recipient, {"token": token})
    db.commit()
    try:
        from app.tasks.maintenance_tasks import dispatch_email_outbox_task

        dispatch_email_outbox_task.apply_async()
    except Exception:
        # Broker down: the maintenance/beat pass delivers later.
        logger.warning("Email outbox dispatch deferred (kind=%s)", kind)


def _queue_dummy_email(db, kind: str) -> None:
    """Equalize neutral-response work without sending (BE-32).

    Same token minting and outbox-shaped insert (rolled back) as the
    real path; nothing persists and no mail is sent. Deliberately no
    broker dispatch (audit Low): nudging the outbox task was a real
    side effect of a dummy path — it woke the worker and delivered
    other accounts' pending mail early, and made neutral responses
    observable through broker/worker activity. The dispatch is a
    fire-and-forget enqueue whose cost is negligible next to the
    token mint + insert kept here.
    """
    auth_service.create_access_token(
        {"sub": str(uuid.uuid4()), "type": "verify"},
        expires_minutes=settings.EMAIL_VERIFICATION_TOKEN_EXPIRE_MINUTES,
    )
    email_outbox.dummy_enqueue(db, kind)


def _email_send_allowed(kind: str, recipient: str) -> bool:
    """Per-recipient send cap (L3); suppression stays neutral."""
    from app.services.rate_limit import reserve_email_send

    return reserve_email_send(kind, recipient)


# BE-36: invite-use audit identity. Only a hash of the code is stored.
def _invite_code_id(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()[:32]


def _invite_uses(db, code: str) -> int:
    return int(db.scalar(
        select(func.count()).select_from(AuditLog).where(
            AuditLog.event == "auth.invite_used",
            AuditLog.target == _invite_code_id(code),
        )
    ) or 0)

@router.get("/registration", response_model=dict)
def registration_status():
    """Public Beta gate state for the register page (no secrets)."""
    if _is_desktop_local():
        return {"mode": "closed", "terms_required": False}
    mode = settings.REGISTRATION_MODE.strip().lower()
    if mode not in {"open", "invite", "closed"}:
        mode = "closed"
    return {"mode": mode, "terms_required": True}


# BE-M10: invite quota check-and-consume must serialize. PostgreSQL
# uses an advisory transaction lock (below); SQLite has no such lock,
# so invite registrations serialize on this process lock for the whole
# check -> insert -> commit sequence. Registration is low-volume, and
# SQLite deployments are single-process by construction here.
_INVITE_REGISTRATION_LOCK = threading.Lock()


@router.post("/register", response_model=dict)
def register(payload: UserCreate, db: DB):
    _require_web_auth()
    if settings.REGISTRATION_MODE.strip().lower() == "invite":
        with _INVITE_REGISTRATION_LOCK:
            return _register(payload, db)
    return _register(payload, db)


def _register(payload: UserCreate, db: DB):
    mode = settings.REGISTRATION_MODE.strip().lower()
    if mode == "closed" or mode not in {"open", "invite", "closed"}:
        raise HTTPException(403, "Registration is currently closed. Melyron is in private Beta.")
    invite_code = None
    if mode == "invite":
        provided = (payload.invite_code or "").strip()
        valid = any(
            secrets.compare_digest(provided, code.strip())
            for code in settings.REGISTRATION_INVITE_CODES
            if code.strip()
        )
        if not provided or not valid:
            raise HTTPException(403, "A valid Beta invite code is required to register.")
        invite_code = provided
        # BE-36: per-code quota, counted from the invite-use audit
        # log. On PostgreSQL an advisory transaction lock serializes
        # concurrent uses of the same code so the quota cannot be
        # raced; the audit row commits with the user + outbox below.
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            db.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
                {"key": f"invite:{_invite_code_id(invite_code)}"},
            )
        if _invite_uses(db, invite_code) >= settings.REGISTRATION_INVITE_MAX_USES:
            db.rollback()
            raise HTTPException(403, "A valid Beta invite code is required to register.")
    if not payload.terms_accepted:
        raise HTTPException(400, "Please accept the Beta terms and privacy notice to register.")
    # BE-31: one identical response shape for new, duplicate and
    # raced registrations; nothing in it reveals which case occurred.
    neutral = {
        "message": "Registration successful. Please check your email to verify.",
        "email_sent": True,
        "email_queued": True,
    }
    if get_user_by_email(db, payload.email):
        # Neutral response (M-01): never reveal that the email is
        # registered. Spend comparable hashing + enqueue-shaped time
        # (BE-32), send nothing, and do not burn an invite use; the
        # owner can use resend-verification / password reset.
        auth_service.get_password_hash(payload.password)
        _queue_dummy_email(db, "verification")
        db.rollback()
        return neutral
    hashed_pw = auth_service.get_password_hash(payload.password)
    # Desktop-local profile: loopback-only, single user, no mail
    # server, so email verification can never complete. The local
    # account is created active; the remote check ensures a desktop
    # env accidentally exposed with public URLs keeps verification.
    desktop_local = _is_desktop_local()
    user = User(
        email=payload.email,
        hashed_password=hashed_pw,
        is_active=desktop_local,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError:
        # Concurrent registration with the same email won the race;
        # answer neutrally like the duplicate case above (M-01).
        db.rollback()
        _queue_dummy_email(db, "verification")
        db.rollback()
        return neutral
    token = auth_service.create_access_token(
        {"sub": user.id, "type": "verify"},
        expires_minutes=settings.EMAIL_VERIFICATION_TOKEN_EXPIRE_MINUTES,
    )
    if invite_code is not None:
        # Direct insert (not best-effort record_audit): the quota
        # count depends on this row existing iff the user commits.
        db.add(AuditLog(
            actor_user_id=str(user.id),
            event="auth.invite_used",
            target=_invite_code_id(invite_code),
        ))
        db.flush()
    record_audit(db, "auth.register", actor_user_id=str(user.id))
    if desktop_local:
        db.commit()
        return neutral
    if not _email_send_allowed("verification", user.email):
        # Recipient cap exhausted (L3): the account is still created
        # and the response stays neutral, but no mail is queued --
        # the owner can resend once the window slides.
        db.commit()
        _queue_dummy_email(db, "verification")
        db.rollback()
        return neutral
    # Commits user + audit rows + outbox row in one transaction.
    _queue_email(db, "verification", user.email, token)
    return neutral

@router.get("/verify-email")
def verify_email(token: str, db: DB):
    _require_web_auth()
    payload = auth_service.decode_token(token)
    if not payload or payload.get("type") != "verify":
        raise HTTPException(400, "Invalid or expired verification token")
        
    user_id = payload.get("sub")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found")

    # BE-35: consume the one-time token in the same transaction as
    # activation, and consume it even when the account is already
    # active — a verification link must never stay replayable.
    if not auth_service.consume_one_time_token(db, payload, "verify"):
        db.rollback()
        raise HTTPException(400, "Invalid or expired verification token")
    if user.deactivated_at is not None:
        db.commit()  # persist consumption; link is dead either way
        raise HTTPException(403, "This account has been deactivated")
    was_active = user.is_active
    user.is_active = True
    if not was_active:
        record_audit(db, "auth.email_verified", actor_user_id=str(user.id))
    db.commit()
        
    return RedirectResponse(url=f"{settings.FRONTEND_URL}/login?verified=true")


@router.get("/verify-email-change")
def verify_email_change(token: str, db: DB):
    _require_web_auth()
    payload = auth_service.decode_token(token)
    if (
        not payload
        or payload.get("type") != "email_change"
        or not isinstance(payload.get("email"), str)
    ):
        raise HTTPException(400, "Invalid or expired email change confirmation.")
    try:
        account_service.confirm_email_change(
            db, str(payload.get("sub")), payload["email"],
            one_time_payload=payload,
        )
    except account_service.AccountServiceError as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    record_audit(db, "auth.email_changed", actor_user_id=str(payload.get("sub")), commit=True)
    return RedirectResponse(url=f"{settings.FRONTEND_URL}/login?email_changed=true")

def _password_fingerprint(user: User) -> str:
    return hashlib.sha256((user.hashed_password or "").encode("utf-8")).hexdigest()[:32]


@router.post("/resend-verification", response_model=dict)
def resend_verification(payload: EmailRequest, db: DB):
    _require_web_auth()
    user = get_user_by_email(db, payload.email)
    if (
        user is not None
        and not user.is_active
        and user.deactivated_at is None
        and _email_send_allowed("verification", user.email)
    ):
        token = auth_service.create_access_token(
            {"sub": str(user.id), "type": "verify"},
            expires_minutes=settings.EMAIL_VERIFICATION_TOKEN_EXPIRE_MINUTES,
        )
        # The generic response must not reveal whether the account
        # exists; delivery failure is logged/counted by the service.
        _queue_email(db, "verification", user.email, token)
    else:
        _queue_dummy_email(db, "verification")
        db.rollback()
    return {"message": "If an unverified account exists, a verification email has been sent."}


@router.post("/password-reset/request", response_model=dict)
def request_password_reset(payload: EmailRequest, db: DB):
    _require_web_auth()
    user = get_user_by_email(db, payload.email)
    if (
        user is not None
        and user.is_active
        and user.deactivated_at is None
        and user.hashed_password
        and _email_send_allowed("password_reset", user.email)
    ):
        token = auth_service.create_access_token(
            {
                "sub": str(user.id),
                "type": "password_reset",
                "pwf": _password_fingerprint(user),
            },
            expires_minutes=settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES,
        )
        _queue_email(db, "password_reset", user.email, token)
    else:
        _queue_dummy_email(db, "password_reset")
        db.rollback()
    return {"message": "If an account exists, a password reset email has been sent."}


@router.post("/password-reset/complete", response_model=dict)
def complete_password_reset(payload: PasswordResetRequest, db: DB):
    _require_web_auth()
    claims = auth_service.decode_token(payload.token)
    if not claims or claims.get("type") != "password_reset":
        raise HTTPException(400, "Invalid or expired password reset token")
    # Lock the user row so two completions of the same token (or a
    # concurrent login creating a refresh session) serialize: the
    # loser re-reads the changed fingerprint / its session is revoked
    # by the winner's sweep instead of surviving the reset (CR2-21).
    user = db.scalars(
        select(User).where(User.id == str(claims.get("sub"))).with_for_update()
    ).first()
    if (
        user is None
        or not user.is_active
        or user.deactivated_at is not None
        or claims.get("pwf") != _password_fingerprint(user)
    ):
        db.rollback()
        raise HTTPException(400, "Invalid or expired password reset token")
    if len(payload.password.encode("utf-8")) > 72:
        db.rollback()
        raise HTTPException(422, "Password must be at most 72 bytes.")
    if not auth_service.consume_one_time_token(db, claims, "password_reset"):
        db.rollback()
        raise HTTPException(400, "Invalid or expired password reset token")
    user.hashed_password = auth_service.get_password_hash(payload.password)
    for session in db.execute(
        select(RefreshSession).where(RefreshSession.user_id == str(user.id))
    ).scalars():
        if session.revoked_at is None:
            session.revoked_at = datetime.now(timezone.utc)
    db.commit()
    return {"message": "Password updated. Sign in with your new password."}


@router.post("/login", response_model=Token)
def login(payload: UserLogin, response: Response, db: DB):
    _require_web_auth()
    # Per-account failure bucket (BE-7): IP rotation cannot reset it.
    # BE-M1: reserve the attempt atomically *before* bcrypt instead of
    # peek -> verify -> record, which a parallel batch could exceed.
    # A failed login keeps its reservation (it is the failure record);
    # correct-password non-failures release theirs below.
    from app.services.rate_limit import (
        clear_login_failures,
        release_login_attempt,
        reserve_login_attempt,
    )

    allowed, retry_after, reservation = reserve_login_attempt(payload.email)
    if not allowed:
        raise HTTPException(
            429,
            "Too many failed login attempts. Please wait and try again.",
            headers={"Retry-After": str(max(1, retry_after))},
        )
    user = get_user_by_email(db, payload.email)
    if not user or not user.hashed_password:
        # Spend the same bcrypt time as a real verification so response
        # timing does not reveal whether the email is registered.
        auth_service.verify_password(
            payload.password, auth_service.DUMMY_PASSWORD_HASH
        )
        raise HTTPException(401, "Invalid credentials")
    if not auth_service.verify_password(payload.password, user.hashed_password):
        raise HTTPException(401, "Invalid credentials")
    if user.deactivated_at is not None:
        release_login_attempt(payload.email, reservation)
        raise HTTPException(403, "This account has been deactivated")
    if not user.is_active:
        release_login_attempt(payload.email, reservation)
        raise HTTPException(403, "Please verify your email first")
    clear_login_failures(payload.email)
        
    access_token, _refresh_token = _issue_login_tokens(db, response, user)
    return {"access_token": access_token, "token_type": "bearer", "user": user}

def _google_state_cookie_options() -> tuple[bool, str]:
    production = is_remote_deployment(settings)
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
    _require_web_auth()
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


@router.get("/google/callback", operation_id="google_callback_get")
async def google_callback_get(request: Request, db: DB):
    return await google_callback(request, db)


@router.post("/google/callback", operation_id="google_callback_post")
async def google_callback_post(request: Request, db: DB):
    return await google_callback(request, db)


async def google_callback(request: Request, db: DB):
    _require_web_auth()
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
        # Sync DB work runs off the event loop (CR2-19).
        state_consumed = await asyncio.to_thread(
            auth_service.consume_google_oauth_state, db, state
        )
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
        user = await asyncio.to_thread(
            auth_service.get_or_create_google_user, db, google_data
        )
    except auth_service.GoogleAuthServiceError as exc:
        return _google_result_redirect(error=exc.code, destination=destination)
    except auth_service.GoogleAccountConflict:
        return _google_result_redirect(error="account_conflict", destination=destination)
    except auth_service.GoogleAccountInactive:
        return _google_result_redirect(error="account_inactive", destination=destination)
    except auth_service.RegistrationClosed:
        return _google_result_redirect(error="registration_closed", destination=destination)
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
    await asyncio.to_thread(_issue_login_tokens, db, response, user)
    _clear_google_state_cookie(response)
    return response


@router.post("/google")
def reject_legacy_google_code_exchange():
    _require_web_auth()
    raise HTTPException(
        status_code=410,
        detail="Use the secure Google sign-in redirect flow.",
    )

def _desktop_origin_trusted(origin: str | None) -> bool:
    """Origin must be a configured desktop webview origin, exactly.

    A random website in the user's browser must not be able to mint
    a desktop session: its Origin is never in the desktop profile's
    CORS list, and the custom header below forces a CORS preflight
    that only those origins pass.
    """
    if not origin:
        return False
    trusted = {
        value.strip().rstrip("/").lower()
        for value in [settings.FRONTEND_URL, *settings.CORS_ORIGINS]
        if value and value.strip()
    }
    return origin.strip().rstrip("/").lower() in trusted


def _provision_desktop_user(db) -> User:
    """The single local user: adopt the earliest active account.

    Installs that registered under the old desktop login flow keep
    their account (and therefore their datasets/runs). A fresh
    install gets a system user whose password is a random secret
    nobody knows, so credential login stays impossible even if the
    login endpoint were reachable.
    """
    with _DESKTOP_SESSION_LOCK:
        user = db.scalars(
            select(User)
            .where(User.is_active.is_(True), User.deactivated_at.is_(None))
            .order_by(User.created_at.asc(), User.id.asc())
        ).first()
        if user is None:
            # No active account: adopt the system user, else the
            # earliest account of any state. An old install whose only
            # user deactivated or scheduled deletion through the web
            # account API must not be bricked — or worse, have its data
            # hard-deleted by maintenance while a fresh empty local
            # user is provisioned beside it.
            user = get_user_by_email(db, DESKTOP_LOCAL_EMAIL) or db.scalars(
                select(User).order_by(User.created_at.asc(), User.id.asc())
            ).first()
        if user is not None:
            # Opening the desktop app is the owner returning: clear
            # any deactivation / scheduled deletion. Account deletion
            # is not a desktop feature (the endpoints 404), and a
            # stale deletion schedule must never erase local data.
            if (
                not user.is_active
                or user.deactivated_at is not None
                or user.deletion_scheduled_at is not None
            ):
                user.is_active = True
                user.deactivated_at = None
                user.deletion_scheduled_at = None
                record_audit(
                    db, "auth.desktop_user_restored", actor_user_id=str(user.id)
                )
                db.commit()
            return user
        user = User(
            email=DESKTOP_LOCAL_EMAIL,
            hashed_password=auth_service.get_password_hash(
                secrets.token_urlsafe(48)
            ),
            is_active=True,
        )
        db.add(user)
        try:
            db.flush()
        except IntegrityError:
            db.rollback()
            existing = get_user_by_email(db, DESKTOP_LOCAL_EMAIL)
            if existing is None:
                raise
            return existing
        record_audit(db, "auth.desktop_user_provisioned", actor_user_id=str(user.id))
        db.commit()
        return user


@router.post("/desktop-session", response_model=Token)
def desktop_session(request: Request, response: Response, db: DB):
    """Auto local session for the desktop app: no login, no register.

    Guards, all required: desktop-local profile (never remote),
    loopback TCP peer, loopback Host (DNS-rebinding), a configured
    Tauri webview Origin, a custom header (forces CORS preflight,
    so cross-site browser calls fail before reaching here), and
    the per-launch secret the shell generated for this launch and
    injected into the webview in memory only. Origin/header values
    are forgeable by any local process; the launch secret is not,
    so another local user who can reach the loopback port still
    cannot mint a session as the desktop owner. Fails closed when
    no secret is configured for this launch.
    """
    if not _is_desktop_local():
        raise HTTPException(status_code=404, detail="Not found")
    client_host = request.client.host if request.client else None
    if client_host not in _LOOPBACK_HOSTS:
        raise HTTPException(status_code=403, detail="Desktop session is loopback-only")
    host_header = request.headers.get("host", "")
    try:
        host_name = urlsplit(f"//{host_header}").hostname
    except ValueError:
        host_name = None
    if (host_name or "").lower() not in _LOOPBACK_HOSTS:
        raise HTTPException(status_code=403, detail="Desktop session is loopback-only")
    if request.headers.get(DESKTOP_SESSION_HEADER) != "1":
        raise HTTPException(status_code=403, detail="Desktop session header required")
    if not _desktop_origin_trusted(request.headers.get("origin")):
        raise HTTPException(status_code=403, detail="Untrusted desktop origin")
    if not launch_secret_matches(
        settings, request.headers.get(LAUNCH_SECRET_HEADER)
    ):
        raise HTTPException(
            status_code=403, detail="Desktop launch secret required"
        )
    user = _provision_desktop_user(db)
    access_token, _refresh_token = _issue_login_tokens(db, response, user)
    return {"access_token": access_token, "token_type": "bearer", "user": user}


@router.get("/me", response_model=UserRead)
def get_me(current_user: CurrentUser):
    return current_user


@router.patch("/me/display-name", response_model=UserRead)
def update_display_name(payload: DisplayNameUpdate, db: DB, current_user: CurrentUser):
    """Name-only local profile: desktop asks for a name, never email."""
    if not _is_desktop_local():
        raise HTTPException(status_code=404, detail="Not found")
    current_user.display_name = payload.display_name
    db.commit()
    db.refresh(current_user)
    return current_user


@router.get("/session", response_model=Token)
def restore_session(request: Request, response: Response, db: DB):
    access_token = request.cookies.get(ACCESS_COOKIE)
    if access_token:
        payload = auth_service.decode_token(access_token)
        if payload and payload.get("type") == "access":
            user_id = payload.get("sub")
            user = db.get(User, str(user_id)) if user_id else None
            if user is not None and user.is_active and user.deactivated_at is None:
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
    if user is not None and user.deactivated_at is not None:
        # BE-34: deactivation revokes every session and clears the
        # cookies; a still-unexpired refresh token must not rotate.
        db.execute(
            update(RefreshSession)
            .where(
                RefreshSession.user_id == str(user.id),
                RefreshSession.revoked_at.is_(None),
            )
            .execution_options(synchronize_session=False)
            .values(
                revoked_at=datetime.now(timezone.utc),
                refresh_request_hash=None,
                refresh_response_ciphertext=None,
                refresh_response_expires_at=None,
            )
        )
        db.commit()
        return _clearing_error(401, "Session has been revoked")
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
        if row.refresh_request_hash == request_hash:
            stored = _stored_refresh_response(row, now)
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
        row.refresh_response_expires_at = now + timedelta(
            seconds=settings.REFRESH_IDEMPOTENCY_WINDOW_SECONDS
        )
        row.updated_at = now
        db.commit()
        _set_auth_cookies(response, access_token, rotated_refresh_token)
        return {"access_token": access_token, "token_type": "bearer", "user": user}

    if row.refresh_request_hash == request_hash:
        stored = _stored_refresh_response(row, now)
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


@router.post("/logout", response_model=dict)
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

@router.post("/push-subscription", response_model=dict)
def save_push_subscription(subscription: PushSubscription, db: DB, current_user: CurrentUser):
    """Save the browser push notification subscription."""
    current_user.push_subscription = subscription.model_dump()
    db.commit()
    return {"message": "Push subscription saved successfully"}
