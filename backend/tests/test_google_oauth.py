from __future__ import annotations

import base64
import hashlib
import time
from datetime import datetime, timedelta, timezone
from http.cookies import SimpleCookie
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from fastapi import HTTPException, Response
import jwt
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.requests import Request

from app.api.routes import auth as auth_routes
from app.config.settings import settings
from app.db.base import Base
from app.db.models import GoogleOAuthState, RefreshSession, User
from app.schemas.user import UserLogin
from app.services import auth_service


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    db = factory()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def configure_google(monkeypatch, *, redirect_uri=None, environment="development"):
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "client-id.apps.googleusercontent.com")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "server-only-client-secret")
    monkeypatch.setattr(
        settings,
        "GOOGLE_REDIRECT_URI",
        redirect_uri or "http://localhost:8100/api/auth/google/callback",
    )
    frontend_url = "https://app.example.com" if environment == "production" else "http://localhost:3000"
    monkeypatch.setattr(settings, "FRONTEND_URL", frontend_url)
    monkeypatch.setattr(settings, "CORS_ORIGINS", [frontend_url])
    monkeypatch.setattr(settings, "ENVIRONMENT", environment)
    monkeypatch.setattr(settings, "SECRET_KEY", "test-secret-key-for-google-oauth-state")


def callback_request(
    state_cookie: str, params: dict[str, str], *, method="GET"
) -> Request:
    path = "/api/auth/google/callback"
    cookie = f"{auth_routes.GOOGLE_STATE_COOKIE}={state_cookie}".encode("ascii")
    form_body = urlencode(params).encode("ascii") if method == "POST" else b""
    headers = [(b"cookie", cookie)]
    if method == "POST":
        headers.append((b"content-type", b"application/x-www-form-urlencoded"))

    async def receive():
        return {"type": "http.request", "body": form_body, "more_body": False}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": urlencode(params).encode("ascii") if method == "GET" else b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("localhost", 8100),
        "root_path": "",
    }
    return Request(scope, receive)


def run_immediate(coroutine):
    # The callback offloads sync DB work with asyncio.to_thread
    # (CR2-19), so it needs a real event loop.
    import asyncio

    return asyncio.run(coroutine)


def jwt_base64_uint(value: int) -> str:
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def test_google_start_sets_signed_state_pkce_and_safe_destination(db_session, monkeypatch):
    configure_google(monkeypatch)
    response = auth_routes.google_login_start(db_session, next="https://attacker.example/path")

    assert response.status_code == 302
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    location = response.headers["location"]
    assert location.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    query = parse_qs(urlsplit(location).query)
    assert query["response_type"] == ["code"]
    assert query["response_mode"] == ["form_post"]
    assert query["scope"] == ["openid email profile"]
    assert query["code_challenge_method"] == ["S256"]
    assert "server-only-client-secret" not in location

    state_cookie = SimpleCookie()
    state_cookie.load(response.headers.getlist("set-cookie")[0])
    morsel = state_cookie[auth_routes.GOOGLE_STATE_COOKIE]
    assert morsel["httponly"]
    assert morsel["secure"]
    assert morsel["samesite"].lower() == "none"
    assert morsel["max-age"] == str(auth_service.GOOGLE_OAUTH_STATE_TTL_SECONDS)
    assert morsel["path"] == auth_routes.GOOGLE_CALLBACK_PATH
    oauth_state = auth_service.read_google_oauth_state(morsel.value, query["state"][0])
    assert oauth_state is not None
    assert oauth_state["destination"] == "/workspace"
    expected_challenge = base64.urlsafe_b64encode(
        hashlib.sha256(oauth_state["verifier"].encode("ascii")).digest()
    ).rstrip(b"=").decode("ascii")
    assert query["code_challenge"] == [expected_challenge]
    assert query["nonce"] == [oauth_state["nonce"]]

    state_hash = hashlib.sha256(query["state"][0].encode("utf-8")).hexdigest()
    state_record = db_session.get(GoogleOAuthState, state_hash)
    assert state_record is not None
    assert state_record.state_hash != query["state"][0]


def test_production_google_start_uses_secure_form_post_cookie(db_session, monkeypatch):
    configure_google(
        monkeypatch,
        redirect_uri="https://api.example.com/api/auth/google/callback",
        environment="production",
    )
    response = auth_routes.google_login_start(db_session)

    assert parse_qs(urlsplit(response.headers["location"]).query)["response_mode"] == ["form_post"]
    state_cookie = SimpleCookie()
    state_cookie.load(response.headers.getlist("set-cookie")[0])
    morsel = state_cookie[auth_routes.GOOGLE_STATE_COOKIE]
    assert morsel["secure"]
    assert morsel["httponly"]
    assert morsel["samesite"].lower() == "none"


def test_plain_http_google_callback_requires_localhost(monkeypatch):
    configure_google(
        monkeypatch,
        redirect_uri="http://127.0.0.1:8100/api/auth/google/callback",
    )
    with pytest.raises(auth_service.GoogleAuthServiceError) as captured:
        auth_service.google_oauth_configuration()
    assert captured.value.code == "not_configured"


def test_google_state_expiry_and_single_use(db_session):
    state = "random-oauth-state-value"
    auth_service.register_google_oauth_state(db_session, state)
    assert auth_service.consume_google_oauth_state(db_session, state) is True
    assert auth_service.consume_google_oauth_state(db_session, state) is False

    expired_state = "expired-oauth-state-value"
    db_session.add(GoogleOAuthState(
        state_hash=hashlib.sha256(expired_state.encode()).hexdigest(),
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    ))
    db_session.commit()
    assert auth_service.consume_google_oauth_state(db_session, expired_state) is False


def test_signed_state_rejects_tampering_mismatch_and_expiry(monkeypatch):
    monkeypatch.setattr(settings, "SECRET_KEY", "state-signing-secret")
    cookie = auth_service.create_google_oauth_state(
        state="expected-state-value",
        verifier="v" * 64,
        nonce="nonce-value",
        destination="/workspace/runs",
    )
    assert auth_service.read_google_oauth_state(cookie, "wrong-state") is None
    assert auth_service.read_google_oauth_state(cookie[:-1] + "x", "expected-state-value") is None
    real_now = time.time()
    monkeypatch.setattr(auth_service.time, "time", lambda: real_now + 601)
    assert auth_service.read_google_oauth_state(cookie, "expected-state-value") is None


def test_callback_creates_regular_session_and_rejects_replay(db_session, monkeypatch):
    configure_google(
        monkeypatch,
        redirect_uri="https://api.example.com/api/auth/google/callback",
        environment="production",
    )
    state = "callback-state-for-success"
    verifier = "v" * 64
    nonce = "callback-nonce"
    cookie = auth_service.create_google_oauth_state(
        state=state, verifier=verifier, nonce=nonce, destination="/workspace/runs"
    )
    auth_service.register_google_oauth_state(db_session, state)
    exchanges = []

    async def exchange(*, code, code_verifier, nonce):
        exchanges.append((code, code_verifier, nonce))
        return {
            "id": "stable-google-subject",
            "email": "new-google-user@example.com",
            "email_verified": True,
        }

    monkeypatch.setattr(auth_service, "exchange_google_code", exchange)
    request = callback_request(
        cookie, {"state": state, "code": "one-time-code"}, method="POST"
    )
    response = run_immediate(auth_routes.google_callback(request, db_session))

    assert response.status_code == 302
    location = urlsplit(response.headers["location"])
    assert location.netloc == "app.example.com"
    assert parse_qs(location.query) == {
        "next": ["/workspace/runs"],
        "google": ["success"],
    }
    cookie_headers = response.headers.getlist("set-cookie")
    names = {header.split("=", 1)[0] for header in cookie_headers}
    assert {
        auth_routes.ACCESS_COOKIE,
        auth_routes.REFRESH_COOKIE,
        auth_routes.CSRF_COOKIE,
        auth_routes.GOOGLE_STATE_COOKIE,
    } <= names
    assert "server-only-client-secret" not in "\n".join(cookie_headers)
    assert exchanges == [("one-time-code", verifier, nonce)]
    user = db_session.scalars(
        select(User).where(User.google_id == "stable-google-subject")
    ).one()
    assert user.is_active is True
    assert db_session.scalar(select(func.count()).select_from(RefreshSession)) == 1

    auth_cookies = {}
    for header in cookie_headers:
        morsel_set = SimpleCookie()
        morsel_set.load(header)
        for name, morsel in morsel_set.items():
            if name in {auth_routes.REFRESH_COOKIE, auth_routes.CSRF_COOKIE} and morsel.value:
                auth_cookies[name] = morsel.value
    for header in response.headers.getlist("set-cookie"):
        morsel_set = SimpleCookie()
        morsel_set.load(header)
        for name, morsel in morsel_set.items():
            if name in {auth_routes.REFRESH_COOKIE, auth_routes.CSRF_COOKIE} and morsel.value:
                auth_cookies[name] = morsel.value

    old_jti_hash = db_session.scalars(select(RefreshSession)).one().current_jti_hash
    refresh_path = "/api/auth/refresh"
    refresh_request = Request({
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": refresh_path,
        "raw_path": refresh_path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (
                b"cookie",
                "; ".join(f"{name}={value}" for name, value in auth_cookies.items()).encode("ascii"),
            ),
            (b"x-csrf-token", auth_cookies[auth_routes.CSRF_COOKIE].encode("ascii")),
            (b"x-refresh-idempotency-key", b"11111111-1111-4111-8111-111111111111"),
            (b"origin", b"https://app.example.com"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("api.example.com", 443),
        "root_path": "",
    })
    refresh_response = Response()
    refreshed = auth_routes.refresh_session(refresh_request, refresh_response, db_session)
    assert refreshed["token_type"] == "bearer"
    refresh_record = db_session.scalars(select(RefreshSession)).one()
    assert refresh_record.current_jti_hash != old_jti_hash
    for header in refresh_response.headers.getlist("set-cookie"):
        morsel_set = SimpleCookie()
        morsel_set.load(header)
        for name, morsel in morsel_set.items():
            # Skip the legacy Path=/api expiry (empty value); it must
            # not overwrite the rotated refresh cookie.
            if name in {auth_routes.REFRESH_COOKIE, auth_routes.CSRF_COOKIE} and morsel.value:
                auth_cookies[name] = morsel.value

    logout_path = "/api/auth/logout"
    logout_request = Request({
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": logout_path,
        "raw_path": logout_path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (
                b"cookie",
                "; ".join(f"{name}={value}" for name, value in auth_cookies.items()).encode("ascii"),
            ),
            (b"x-csrf-token", auth_cookies[auth_routes.CSRF_COOKIE].encode("ascii")),
            (b"origin", b"https://app.example.com"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("api.example.com", 443),
        "root_path": "",
    })
    logout_result = auth_routes.logout(logout_request, Response(), db_session)
    assert logout_result["revoked"] is True
    refresh_session = db_session.scalars(select(RefreshSession)).one()
    assert refresh_session.revoked_at is not None

    replay = run_immediate(auth_routes.google_callback(request, db_session))
    replay_query = parse_qs(urlsplit(replay.headers["location"]).query)
    assert replay_query["google_error"] == ["invalid_state"]
    assert exchanges == [("one-time-code", verifier, nonce)]
    assert db_session.scalar(select(func.count()).select_from(RefreshSession)) == 1


def test_invalid_callback_state_does_not_exchange_code(db_session, monkeypatch):
    configure_google(monkeypatch)

    async def unexpected_exchange(**_kwargs):
        raise AssertionError("invalid state must be rejected before token exchange")

    monkeypatch.setattr(auth_service, "exchange_google_code", unexpected_exchange)
    response = run_immediate(auth_routes.google_callback(
        callback_request("tampered-state-cookie", {"state": "attacker-state", "code": "secret-code"}),
        db_session,
    ))
    location = response.headers["location"]
    assert parse_qs(urlsplit(location).query)["google_error"] == ["invalid_state"]
    assert "secret-code" not in location
    assert db_session.scalar(select(func.count()).select_from(RefreshSession)) == 0


def test_callback_logs_only_error_type_and_returns_controlled_failure(
    db_session, monkeypatch, caplog
):
    configure_google(monkeypatch)
    state = "callback-state-for-provider-error"
    cookie = auth_service.create_google_oauth_state(
        state=state,
        verifier="v" * 64,
        nonce="nonce-value",
        destination="/workspace",
    )
    auth_service.register_google_oauth_state(db_session, state)

    async def fail_with_private_details(**_kwargs):
        raise RuntimeError("authorization_code=private-code client_secret=private-secret")

    monkeypatch.setattr(auth_service, "exchange_google_code", fail_with_private_details)
    response = run_immediate(auth_routes.google_callback(
        callback_request(cookie, {"state": state, "code": "private-code"}), db_session
    ))

    location = response.headers["location"]
    assert parse_qs(urlsplit(location).query)["google_error"] == ["provider_unavailable"]
    assert "private-code" not in location
    assert "private-secret" not in location
    assert "RuntimeError" in caplog.text
    assert "private-code" not in caplog.text
    assert "private-secret" not in caplog.text


def test_google_user_is_resolved_by_subject_and_email_is_not_implicitly_linked(db_session):
    data = {
        "id": "stable-subject",
        "email": "new.user@example.com",
        "email_verified": True,
    }
    created = auth_service.get_or_create_google_user(db_session, data)
    assert auth_service.get_or_create_google_user(db_session, data).id == created.id
    assert created.google_id == "stable-subject"
    assert created.is_active is True
    assert created.hashed_password is None
    assert db_session.scalar(select(func.count()).select_from(User)) == 1

    password_user = User(
        email="password.user@example.com",
        hashed_password=auth_service.get_password_hash("password-value"),
        is_active=True,
    )
    db_session.add(password_user)
    db_session.commit()
    with pytest.raises(auth_service.GoogleAccountConflict, match="automatic linking is disabled"):
        auth_service.get_or_create_google_user(db_session, {
            "id": "different-subject",
            "email": password_user.email,
            "email_verified": True,
        })
    db_session.refresh(password_user)
    assert password_user.google_id is None


def test_concurrent_google_callbacks_converge_on_the_unique_subject(db_session, monkeypatch):
    original_commit = db_session.commit
    winner = User(
        email="concurrent.google@example.com",
        google_id="concurrent-subject",
        hashed_password=None,
        is_active=True,
    )

    def concurrent_insert_wins():
        db_session.rollback()
        db_session.add(winner)
        original_commit()
        raise IntegrityError("insert user", {}, Exception("unique google_id"))

    monkeypatch.setattr(db_session, "commit", concurrent_insert_wins)
    result = auth_service.get_or_create_google_user(db_session, {
        "id": "concurrent-subject",
        "email": "concurrent.google@example.com",
        "email_verified": True,
    })

    assert result.id == winner.id
    assert db_session.scalar(select(func.count()).select_from(User)) == 1


def test_deactivated_google_user_is_rejected(db_session):
    user = User(
        email="deactivated@example.com",
        google_id="deactivated-subject",
        is_active=False,
        deactivated_at=datetime.now(timezone.utc),
    )
    db_session.add(user)
    db_session.commit()
    with pytest.raises(auth_service.GoogleAccountInactive):
        auth_service.get_or_create_google_user(db_session, {
            "id": "deactivated-subject",
            "email": user.email,
            "email_verified": True,
        })


def test_email_password_login_keeps_regular_cookie_session(db_session, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", False)
    user = User(
        email="password-login@example.com",
        hashed_password=auth_service.get_password_hash("password-value"),
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    response = Response()
    result = auth_routes.login(
        UserLogin(email=user.email, password="password-value"), response, db_session
    )
    cookie_names = {header.split("=", 1)[0] for header in response.headers.getlist("set-cookie")}
    assert result["token_type"] == "bearer"
    assert result["user"].id == user.id
    assert {
        auth_routes.ACCESS_COOKIE,
        auth_routes.REFRESH_COOKIE,
        auth_routes.CSRF_COOKIE,
    } <= cookie_names
    assert db_session.scalar(select(func.count()).select_from(RefreshSession)) == 1

    user.deactivated_at = datetime.now(timezone.utc)
    user.is_active = False
    db_session.commit()
    with pytest.raises(HTTPException) as captured:
        auth_routes.login(
            UserLogin(email=user.email, password="password-value"), Response(), db_session
        )
    assert captured.value.status_code == 403


def test_google_id_token_checks_signature_issuer_audience_expiry_nonce_and_email(monkeypatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    configure_google(monkeypatch)
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_numbers = private_key.public_key().public_numbers()
    jwk = {
        "kty": "RSA",
        "kid": "test-signing-key",
        "use": "sig",
        "alg": "RS256",
        "n": jwt_base64_uint(public_numbers.n),
        "e": jwt_base64_uint(public_numbers.e),
    }
    now = int(time.time())
    claims = {
        "iss": "https://accounts.google.com",
        "aud": settings.GOOGLE_CLIENT_ID,
        "sub": "stable-google-subject",
        "iat": now,
        "exp": now + 300,
        "nonce": "expected-nonce",
        "email": "Google.User@example.com",
        "email_verified": True,
    }
    pem_private_key = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    valid_token = jwt.encode(
        claims, pem_private_key, algorithm="RS256", headers={"kid": "test-signing-key"}
    )
    verified = auth_service.verify_google_id_token(valid_token, {"keys": [jwk]}, "expected-nonce")
    assert verified == {
        "id": "stable-google-subject",
        "email": "google.user@example.com",
        "email_verified": True,
    }

    wrong_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    wrong_pem_key = wrong_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    invalid_signature = jwt.encode(
        claims, wrong_pem_key, algorithm="RS256", headers={"kid": "test-signing-key"}
    )
    with pytest.raises(auth_service.GoogleAuthServiceError):
        auth_service.verify_google_id_token(invalid_signature, {"keys": [jwk]}, "expected-nonce")

    for name, value in (
        ("iss", "https://attacker.example"),
        ("aud", "different-client.apps.googleusercontent.com"),
        ("exp", now - 60),
        ("nonce", "different-nonce"),
        ("email_verified", False),
        ("sub", ""),
    ):
        invalid_claims = {**claims, name: value}
        invalid_token = jwt.encode(
            invalid_claims,
            pem_private_key,
            algorithm="RS256",
            headers={"kid": "test-signing-key"},
        )
        with pytest.raises(auth_service.GoogleAuthServiceError) as captured:
            auth_service.verify_google_id_token(invalid_token, {"keys": [jwk]}, "expected-nonce")
        assert captured.value.status_code == 401
        assert invalid_token not in captured.value.message


def test_production_google_callback_requires_https(monkeypatch):
    configure_google(
        monkeypatch,
        redirect_uri="http://api.example.com/api/auth/google/callback",
        environment="production",
    )
    with pytest.raises(auth_service.GoogleAuthServiceError) as captured:
        auth_service.google_oauth_configuration()
    assert captured.value.code == "not_configured"
    assert "api.example.com" not in captured.value.message
