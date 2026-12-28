from __future__ import annotations
import base64
import hashlib
import hmac
import json
import secrets
import time
from urllib.parse import urlencode, urlsplit
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import httpx

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
import jwt
from jwt.algorithms import RSAAlgorithm
from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import GoogleOAuthState, User
from app.utils.emails import normalize_email

# Verified against when an account does not exist (or has no password) so
# login timing does not reveal whether an email is registered.
DUMMY_PASSWORD_HASH = "$2b$12$exj3uqkQqgcw7/nH9v8eROceH7vJLL2VhhzNprAoXypH6Nm5eS7GS"

def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8"),
        )
    except (ValueError, TypeError):
        return False

def get_password_hash(password: str) -> str:
    return bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt(rounds=12),
    ).decode("utf-8")

_EMAIL_TOKEN_TYPES = {"verify", "password_reset", "email_change"}


def _key_for_type(token_type: str) -> str:
    """Per-purpose signing key (L-03), SECRET_KEY fallback locally."""
    if token_type == "refresh":
        return (settings.JWT_REFRESH_KEY or "").strip() or settings.SECRET_KEY
    if token_type in _EMAIL_TOKEN_TYPES:
        return (settings.JWT_EMAIL_KEY or "").strip() or settings.SECRET_KEY
    return (settings.JWT_ACCESS_KEY or "").strip() or settings.SECRET_KEY


def _stamp_claims(to_encode: dict, lifetime_minutes: int) -> dict:
    now = datetime.now(timezone.utc)
    to_encode.setdefault("jti", secrets.token_urlsafe(32))
    to_encode.update(
        {
            "iss": settings.JWT_ISSUER,
            "aud": settings.JWT_AUDIENCE,
            "iat": now,
            "exp": now + timedelta(minutes=lifetime_minutes),
        }
    )
    return to_encode


def create_access_token(data: dict, *, expires_minutes: int | None = None) -> str:
    to_encode = data.copy()
    if "sub" in to_encode:
        to_encode["sub"] = str(to_encode["sub"])
    to_encode.setdefault("type", "access")
    lifetime = (
        settings.ACCESS_TOKEN_EXPIRE_MINUTES
        if expires_minutes is None
        else expires_minutes
    )
    _stamp_claims(to_encode, lifetime)
    return jwt.encode(
        to_encode, _key_for_type(str(to_encode["type"])),
        algorithm=settings.ALGORITHM,
    )


def create_refresh_token(data: dict) -> str:
    to_encode = data.copy()
    if "sub" in to_encode:
        to_encode["sub"] = str(to_encode["sub"])
    to_encode.update({"type": "refresh"})
    _stamp_claims(to_encode, settings.REFRESH_TOKEN_EXPIRE_MINUTES)
    return jwt.encode(
        to_encode, _key_for_type("refresh"), algorithm=settings.ALGORITHM
    )


def refresh_jti_hash(jti: str) -> str:
    return hashlib.sha256(jti.encode("utf-8")).hexdigest()

def refresh_request_hash(
    idempotency_key: str,
    presented_jti_hash: str,
    csrf_token: str,
) -> str:
    value = "\n".join((idempotency_key, presented_jti_hash, csrf_token))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def _refresh_response_cipher() -> Fernet:
    source_key = (
        settings.REFRESH_RESPONSE_ENCRYPTION_KEY
        or settings.SECRET_KEY
    ).encode("utf-8")
    derived_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"automl-agent-refresh-response-v1",
        info=b"refresh-response-encryption",
    ).derive(source_key)
    return Fernet(base64.urlsafe_b64encode(derived_key))

def encrypt_refresh_response(payload: dict) -> str:
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return _refresh_response_cipher().encrypt(encoded).decode("ascii")

def decrypt_refresh_response(ciphertext: str) -> dict | None:
    try:
        decoded = _refresh_response_cipher().decrypt(ciphertext.encode("ascii"))
        value = json.loads(decoded.decode("utf-8"))
        return value if isinstance(value, dict) else None
    except (InvalidToken, ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
        return None

def decode_token(token: str) -> Optional[dict]:
    """Verify signature, iss/aud and expiry with the per-purpose keys.

    Tokens minted before L-03 (no iss/aud, SECRET_KEY-signed) are
    rejected: users simply sign in again; email links are re-sent.
    """
    keys = []
    for candidate in (
        _key_for_type("access"),
        _key_for_type("refresh"),
        _key_for_type("verify"),
    ):
        if candidate not in keys:
            keys.append(candidate)
    for key in keys:
        try:
            return jwt.decode(
                token,
                key,
                algorithms=[settings.ALGORITHM],
                issuer=settings.JWT_ISSUER,
                audience=settings.JWT_AUDIENCE,
                options={"require": ["exp", "iat", "iss", "aud", "jti"]},
            )
        except jwt.PyJWTError:
            continue
    return None


def consume_one_time_token(db, payload: dict | None, purpose: str) -> bool:
    """Record an email-token jti as used; False if already consumed (M-01)."""
    if not payload or payload.get("type") != purpose:
        return False
    jti = payload.get("jti")
    if not isinstance(jti, str) or not jti:
        return False
    from app.db.models import OneTimeToken

    jti_hash = hashlib.sha256(jti.encode("utf-8")).hexdigest()
    exp = payload.get("exp")
    expires_at = (
        datetime.fromtimestamp(exp, tz=timezone.utc)
        if isinstance(exp, (int, float))
        else datetime.now(timezone.utc) + timedelta(days=1)
    )
    db.add(
        OneTimeToken(
            jti_hash=jti_hash,
            purpose=purpose,
            expires_at=expires_at,
            consumed_at=datetime.now(timezone.utc),
        )
    )
    try:
        # Flush only: the caller commits with its own transaction so
        # row locks (e.g. password reset) are not released early.
        db.flush()
    except IntegrityError:
        db.rollback()
        return False
    return True

class GoogleAuthServiceError(Exception):
    """Safe classification for Google OAuth network and upstream failures."""

    def __init__(self, status_code: int, message: str, code: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code or (
            "not_configured" if status_code == 503 else
            "invalid_response" if status_code == 401 else
            "provider_unavailable"
        )


class GoogleAccountConflict(ValueError):
    """A Google identity cannot safely be linked to the requested account."""


class RegistrationClosed(ValueError):
    """New-account creation is gated (PUX-08); existing users unaffected."""


class GoogleAccountInactive(ValueError):
    """An inactive or deactivated account cannot authenticate with Google."""


GOOGLE_OAUTH_STATE_TTL_SECONDS = 600


def _google_frontend_login_url() -> str:
    try:
        parsed = urlsplit(settings.FRONTEND_URL.strip())
        host = parsed.hostname
        _ = parsed.port  # raises ValueError on an invalid port
    except (AttributeError, TypeError, ValueError):
        raise GoogleAuthServiceError(
            503, "Google sign-in configuration is invalid.", code="not_configured"
        ) from None
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(ord(char) < 32 for char in settings.FRONTEND_URL)
    ):
        raise GoogleAuthServiceError(
            503, "Google sign-in configuration is invalid.", code="not_configured"
        )
    if settings.ENVIRONMENT.strip().lower() == "production" and parsed.scheme != "https":
        raise GoogleAuthServiceError(
            503, "Google sign-in requires HTTPS in production.", code="not_configured"
        )
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}/login"


def google_oauth_configuration() -> tuple[str, str, str]:
    client_id = settings.GOOGLE_CLIENT_ID.strip()
    client_secret = settings.GOOGLE_CLIENT_SECRET.strip()
    redirect_uri = settings.GOOGLE_REDIRECT_URI.strip()
    if not client_id or not client_secret:
        raise GoogleAuthServiceError(
            503, "Google sign-in is not configured.", code="not_configured"
        )
    try:
        parsed = urlsplit(redirect_uri)
        host = parsed.hostname
        _ = parsed.port  # raises ValueError on an invalid port
    except (TypeError, ValueError):
        raise GoogleAuthServiceError(
            503, "Google sign-in configuration is invalid.", code="not_configured"
        ) from None
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path != "/api/auth/google/callback"
        or any(ord(char) < 32 for char in redirect_uri)
    ):
        raise GoogleAuthServiceError(
            503, "Google sign-in configuration is invalid.", code="not_configured"
        )
    production = settings.ENVIRONMENT.strip().lower() == "production"
    if production and parsed.scheme != "https":
        raise GoogleAuthServiceError(
            503, "Google sign-in requires HTTPS in production.", code="not_configured"
        )
    if not production and parsed.scheme != "https" and host != "localhost":
        raise GoogleAuthServiceError(
            503, "Google sign-in requires HTTPS outside localhost.", code="not_configured"
        )
    _google_frontend_login_url()
    return client_id, client_secret, redirect_uri


def safe_google_destination(candidate: str | None) -> str:
    if (
        not isinstance(candidate, str)
        or not candidate.startswith("/")
        or candidate.startswith("//")
        or "\\" in candidate
        or any(ord(char) < 32 for char in candidate)
    ):
        return "/workspace"
    parsed = urlsplit(candidate)
    if parsed.scheme or parsed.netloc or parsed.path in {"/login", "/register"}:
        return "/workspace"
    return candidate


def google_frontend_redirect(*, destination: str, result: str, error: str | None = None) -> str:
    query = {"next": safe_google_destination(destination), "google": result}
    if error:
        query["google_error"] = error
    return f"{_google_frontend_login_url()}?{urlencode(query)}"


def _urlsafe(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _google_oauth_state_hash(state: str) -> str:
    return hashlib.sha256(state.encode("utf-8")).hexdigest()


def register_google_oauth_state(db: DBSession, state: str) -> None:
    """Persist a short-lived state digest so each callback can be used once."""
    now = datetime.now(timezone.utc)
    db.execute(delete(GoogleOAuthState).where(GoogleOAuthState.expires_at <= now))
    db.add(GoogleOAuthState(
        state_hash=_google_oauth_state_hash(state),
        expires_at=now + timedelta(seconds=GOOGLE_OAUTH_STATE_TTL_SECONDS),
    ))
    db.commit()


def consume_google_oauth_state(db: DBSession, state: str) -> bool:
    """Atomically consume an unexpired OAuth state, rejecting callback replays."""
    now = datetime.now(timezone.utc)
    result = db.execute(
        update(GoogleOAuthState)
        .where(
            GoogleOAuthState.state_hash == _google_oauth_state_hash(state),
            GoogleOAuthState.expires_at > now,
            GoogleOAuthState.consumed_at.is_(None),
        )
        .values(consumed_at=now)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return result.rowcount == 1


def create_google_oauth_state(*, state: str, verifier: str, nonce: str, destination: str) -> str:
    payload = json.dumps({
        "state": state,
        "verifier": verifier,
        "nonce": nonce,
        "destination": safe_google_destination(destination),
        "issued_at": int(time.time()),
    }, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body = _urlsafe(payload)
    signature = hmac.new(
        settings.SECRET_KEY.encode("utf-8"), body.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{body}.{_urlsafe(signature)}"


def read_google_oauth_state(cookie: str | None, returned_state: str | None) -> dict | None:
    if not isinstance(cookie, str) or not isinstance(returned_state, str):
        return None
    try:
        body, signature = cookie.split(".", 1)
        expected = hmac.new(
            settings.SECRET_KEY.encode("utf-8"), body.encode("ascii"), hashlib.sha256
        ).digest()
        # Compare the canonical encoding, not just decoded bytes: the final
        # base64url character carries unused bits, so byte comparison would
        # accept tampered encodings that decode to the same signature.
        if not hmac.compare_digest(signature, _urlsafe(expected)):
            return None
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except (ValueError, TypeError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    state = payload.get("state")
    verifier = payload.get("verifier")
    nonce = payload.get("nonce")
    issued_at = payload.get("issued_at")
    now = int(time.time())
    if (
        not isinstance(state, str)
        or not isinstance(verifier, str)
        or not 43 <= len(verifier) <= 128
        or not isinstance(nonce, str)
        or not isinstance(issued_at, int)
        or issued_at > now + 30
        or now - issued_at > 600
        or not hmac.compare_digest(state, returned_state)
    ):
        return None
    payload["destination"] = safe_google_destination(payload.get("destination"))
    return payload


def build_google_authorization_url(*, state: str, nonce: str, code_challenge: str) -> str:
    client_id, _secret, redirect_uri = google_oauth_configuration()
    response_mode = "form_post"
    query = urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "response_mode": response_mode,
    })
    return f"https://accounts.google.com/o/oauth2/v2/auth?{query}"


def verify_google_id_token(id_token: str, jwks: dict, expected_nonce: str) -> dict:
    """Verify Google signature and required OpenID Connect identity claims."""
    try:
        header = jwt.get_unverified_header(id_token)
        if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
            raise ValueError
        keys = jwks.get("keys") if isinstance(jwks, dict) else None
        key = next((entry for entry in keys if (
            isinstance(entry, dict)
            and entry.get("kid") == header["kid"]
            and entry.get("kty") == "RSA"
            and entry.get("use", "sig") == "sig"
            and entry.get("alg", "RS256") == "RS256"
        )), None)
        if key is None:
            raise ValueError
        claims = jwt.decode(
            id_token,
            RSAAlgorithm.from_jwk(json.dumps(key)),
            algorithms=["RS256"],
            audience=settings.GOOGLE_CLIENT_ID.strip(),
            options={"verify_iss": False},
        )
        now = int(time.time())
        issued_at = claims.get("iat")
        expiration = claims.get("exp")
        subject = claims.get("sub")
        nonce = claims.get("nonce")
        if (
            claims.get("iss") not in {"https://accounts.google.com", "accounts.google.com"}
            or not isinstance(issued_at, int)
            or issued_at > now + 60
            or not isinstance(expiration, int)
            or expiration <= now
            or expiration <= issued_at
            or expiration - issued_at > 7200
            or not isinstance(subject, str)
            or not subject.strip()
            or len(subject) > 255
            or not isinstance(nonce, str)
            or not hmac.compare_digest(nonce, expected_nonce)
            or claims.get("email_verified") is not True
            or not isinstance(claims.get("email"), str)
            or not claims["email"].strip()
        ):
            raise ValueError
        audience = claims.get("aud")
        client_id = settings.GOOGLE_CLIENT_ID.strip()
        if isinstance(audience, list) and len(audience) > 1 and claims.get("azp") != client_id:
            raise ValueError
        if "azp" in claims and claims["azp"] != client_id:
            raise ValueError
        return {
            "id": subject,
            "email": normalize_email(claims["email"]),
            "email_verified": True,
        }
    except Exception:
        raise GoogleAuthServiceError(
            401, "Google returned an invalid authentication response.", code="invalid_response"
        ) from None


async def exchange_google_code(*, code: str, code_verifier: str, nonce: str) -> dict:
    """Exchange an authorization code and verify the resulting signed ID token."""
    client_id, client_secret, redirect_uri = google_oauth_configuration()
    timeout = httpx.Timeout(
        10.0, connect=3.0, read=10.0, write=10.0, pool=3.0,
    )
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            token_res = await client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                    "code_verifier": code_verifier,
                },
            )
            if token_res.status_code in {400, 401, 403}:
                raise GoogleAuthServiceError(
                    401, "Google authentication was rejected.", code="invalid_response"
                )
            token_res.raise_for_status()
            token_data = token_res.json()
            id_token = (
                token_data.get("id_token")
                if isinstance(token_data, dict)
                else None
            )
            if not isinstance(id_token, str) or not id_token or len(id_token) > 16384:
                raise GoogleAuthServiceError(
                    401, "Google returned an invalid authentication response.", code="invalid_response"
                )
            jwks_res = await client.get("https://www.googleapis.com/oauth2/v3/certs")
            jwks_res.raise_for_status()
            return verify_google_id_token(id_token, jwks_res.json(), nonce)
    except GoogleAuthServiceError:
        raise
    except httpx.TimeoutException:
        raise GoogleAuthServiceError(
            504, "Google authentication timed out. Please try again.", code="provider_unavailable"
        ) from None
    except (httpx.HTTPStatusError, httpx.RequestError):
        raise GoogleAuthServiceError(
            502, "Google authentication is temporarily unavailable.", code="provider_unavailable"
        ) from None
    except (ValueError, TypeError):
        raise GoogleAuthServiceError(
            401, "Google returned an invalid authentication response.", code="invalid_response"
        ) from None

def get_or_create_google_user(db: DBSession, google_data: dict) -> User:
    """Resolve by Google's stable subject and never link by email implicitly."""
    email = google_data.get("email")
    google_id = google_data.get("id") or google_data.get("sub")
    verified = google_data.get("email_verified", google_data.get("verified_email"))
    if verified is not True:
        raise ValueError("Google account email is not verified.")
    if not isinstance(email, str) or not email.strip() or len(email) > 255:
        raise ValueError("Google account did not provide a valid email.")
    if not isinstance(google_id, str) or not google_id.strip() or len(google_id) > 255:
        raise ValueError("Google account did not provide a valid subject identifier.")

    try:
        normalized_email = normalize_email(str(TypeAdapter(EmailStr).validate_python(email)))
    except ValidationError:
        raise ValueError("Google account did not provide a valid email.") from None
    normalized_subject = google_id.strip()
    linked = db.scalars(
        select(User).where(User.google_id == normalized_subject).with_for_update()
    ).first()
    if linked is not None:
        if linked.deactivated_at is not None or not linked.is_active:
            raise GoogleAccountInactive("This account is inactive or deactivated.")
        return linked

    email_owner = db.scalars(
        select(User).where(func.lower(User.email) == normalized_email).limit(1)
    ).first()
    if email_owner is not None:
        if email_owner.deactivated_at is not None:
            raise GoogleAccountInactive("This account is inactive or deactivated.")
        if email_owner.google_id and email_owner.google_id != normalized_subject:
            raise GoogleAccountConflict("This email is linked to a different Google account.")
        raise GoogleAccountConflict(
            "An account already uses this email. Sign in with that account; automatic linking is disabled."
        )

    if settings.REGISTRATION_MODE.strip().lower() != "open":
        raise RegistrationClosed(
            "Registration is invite-only or closed during the private Beta."
        )
    user = User(
        email=normalized_email,
        google_id=normalized_subject,
        hashed_password=None,
        is_active=True,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        # Concurrent callbacks for the same subject converge on the one row
        # created by the winner. Email conflicts never attach another identity.
        linked = db.scalars(select(User).where(User.google_id == normalized_subject)).first()
        if linked is not None:
            if linked.deactivated_at is not None or not linked.is_active:
                raise GoogleAccountInactive("This account is inactive or deactivated.") from None
            return linked
        raise GoogleAccountConflict(
            "An account already uses this email. Sign in with that account; automatic linking is disabled."
        ) from None
    db.refresh(user)
    return user
