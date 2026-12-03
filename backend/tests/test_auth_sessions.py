"""Focused tests for cookie-backed authentication session restoration."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from jose import jwt
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import User
from app.db.models import RefreshSession
from app.db.session import get_db
from app.main import app
from app.config.settings import settings
from app.services import auth_service

REFRESH_KEY = "11111111-1111-4111-8111-111111111111"


def refresh_headers(csrf: str, key: str = REFRESH_KEY) -> dict[str, str]:
    return {
        "X-CSRF-Token": csrf,
        "X-Refresh-Idempotency-Key": key,
    }


@pytest.fixture
def auth_client(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine, future=True)
    db = TestingSession()
    user = User(
        email="session@example.com",
        hashed_password=auth_service.get_password_hash("password-123"),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "FRONTEND_URL", "http://localhost:3000")

    with TestClient(app) as client:
        yield client, db, user

    app.dependency_overrides.pop(get_db, None)
    db.close()


def login(auth_client):
    client, _db, _user = auth_client
    return client.post("/api/auth/login", json={
        "email": "session@example.com",
        "password": "password-123",
    })


def test_login_sets_cookie_session(auth_client) -> None:
    response = login(auth_client)

    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert "automl_access" in response.cookies
    assert "automl_refresh" in response.cookies
    assert "automl_csrf" in response.cookies
    assert response.headers["set-cookie"]


def test_refresh_restores_page_session(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")

    client.cookies.set("automl_access", "expired-or-invalid")
    restored = client.get("/api/auth/session")
    assert restored.status_code == 401

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )

    assert response.status_code == 200
    assert response.json()["user"]["email"] == "session@example.com"
    assert response.json()["access_token"]
    assert "automl_access" in response.cookies


def test_valid_access_cookie_restores_session(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)

    response = client.get("/api/auth/session")

    assert response.status_code == 200
    assert response.json()["user"]["is_active"] is True


def test_expired_access_cookie_can_use_valid_refresh(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")
    expired_access = jwt.encode(
        {
            "sub": _user.id,
            "type": "access",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=1),
        },
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM,
    )
    client.cookies.set("automl_access", expired_access)

    restored = client.get("/api/auth/session")
    assert restored.status_code == 401

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )

    assert response.status_code == 200


def test_invalid_refresh_token_is_rejected(auth_client) -> None:
    client, _db, _user = auth_client
    client.cookies.set("automl_refresh", "not-a-jwt")
    client.cookies.set("automl_csrf", "csrf-value")

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers("csrf-value"),
    )

    assert response.status_code == 401
    set_cookie = "\n".join(response.headers.get_list("set-cookie"))
    assert "automl_refresh" in set_cookie
    assert "max-age=0" in set_cookie.lower()


def test_refresh_without_cookie_clears_auth_cookies(auth_client) -> None:
    client, _db, _user = auth_client

    response = client.post("/api/auth/refresh")

    assert response.status_code == 401
    assert response.json()["detail"] == "No valid refresh session"
    set_cookie = "\n".join(response.headers.get_list("set-cookie")).lower()
    for cookie_name in ("automl_access", "automl_refresh", "automl_csrf"):
        assert cookie_name in set_cookie
    assert "max-age=0" in set_cookie


def test_revoked_refresh_token_is_rejected_for_inactive_user(auth_client) -> None:
    client, db, user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")
    user.is_active = False
    db.commit()

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )

    assert response.status_code == 401
    set_cookie = "\n".join(response.headers.get_list("set-cookie"))
    assert "automl_refresh" in set_cookie
    assert "max-age=0" in set_cookie.lower()


def test_logout_clears_cookies(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")

    response = client.post(
        "/api/auth/logout",
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 200
    assert "automl_access" not in client.cookies
    assert "automl_refresh" not in client.cookies
    assert "automl_csrf" not in client.cookies


def test_protected_me_requires_authentication_after_logout(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")
    client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})

    response = client.get("/api/auth/me")

    assert response.status_code == 401


def test_refresh_requires_matching_csrf_token(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers("wrong-token"),
    )

    assert response.status_code == 403


def test_refresh_csrf_403_does_not_report_invalid_session(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)

    csrf_cookie = client.cookies.get("automl_csrf")
    response = client.post(
        "/api/auth/refresh",
        headers={
            "X-CSRF-Token": "wrong-token",
            "X-Refresh-Idempotency-Key": REFRESH_KEY,
        },
    )

    assert response.status_code == 403
    assert client.cookies.get("automl_refresh") is not None
    assert client.cookies.get("automl_access") is not None
    assert client.cookies.get("automl_csrf") == csrf_cookie


def test_refresh_origin_403_does_not_report_invalid_session(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")

    response = client.post(
        "/api/auth/refresh",
        headers={
            "X-CSRF-Token": csrf,
            "X-Refresh-Idempotency-Key": REFRESH_KEY,
            "Origin": "http://localhost:3001",
        },
    )

    assert response.status_code == 403
    assert client.cookies.get("automl_refresh") is not None
    assert client.cookies.get("automl_access") is not None


def test_logout_403_is_not_reported_as_success(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)

    response = client.post(
        "/api/auth/logout",
        headers={"X-CSRF-Token": "wrong-token"},
    )

    assert response.status_code == 403
    assert client.cookies.get("automl_refresh") is not None
    assert client.cookies.get("automl_access") is not None


def test_session_restore_is_read_only(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    refresh_before = client.cookies.get("automl_refresh")

    response = client.get("/api/auth/session")

    assert response.status_code == 200
    assert client.cookies.get("automl_refresh") == refresh_before


def test_refresh_rotates_and_old_refresh_is_reuse_protected(auth_client) -> None:
    client, db, _user = auth_client
    login(auth_client)
    old_refresh = client.cookies.get("automl_refresh")
    csrf = client.cookies.get("automl_csrf")

    rotated = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )
    assert rotated.status_code == 200
    new_refresh = client.cookies.get("automl_refresh")
    assert new_refresh != old_refresh

    client.cookies.set("automl_refresh", old_refresh)
    reused = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(
            client.cookies.get("automl_csrf"),
            "22222222-2222-4222-8222-222222222222",
        ),
    )
    assert reused.status_code == 401


def test_same_refresh_request_is_idempotent(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    old_refresh = client.cookies.get("automl_refresh")
    old_csrf = client.cookies.get("automl_csrf")

    first = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(old_csrf),
    )
    assert first.status_code == 200
    first_access = first.json()["access_token"]

    client.cookies.set("automl_refresh", old_refresh)
    client.cookies.set("automl_csrf", old_csrf)
    repeated = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(old_csrf),
    )
    assert repeated.status_code == 200
    assert repeated.json()["access_token"] == first_access


def test_retry_with_different_idempotency_key_revokes_session(auth_client) -> None:
    client, db, _user = auth_client
    login(auth_client)
    old_refresh = client.cookies.get("automl_refresh")
    old_csrf = client.cookies.get("automl_csrf")

    first = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(old_csrf, REFRESH_KEY),
    )
    assert first.status_code == 200

    client.cookies.set("automl_refresh", old_refresh)
    client.cookies.set("automl_csrf", old_csrf)
    reused = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(
            old_csrf,
            "33333333-3333-4333-8333-333333333333",
        ),
    )
    assert reused.status_code == 401

    old_payload = auth_service.decode_token(old_refresh)
    refresh_row = db.get(RefreshSession, str(old_payload["sid"]))
    assert refresh_row.revoked_at is not None


def test_refresh_from_another_browser_session(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    refresh = client.cookies.get("automl_refresh")
    csrf = client.cookies.get("automl_csrf")

    other = TestClient(app)
    other.cookies.set("automl_refresh", refresh)
    other.cookies.set("automl_csrf", csrf)
    response = other.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )

    assert response.status_code == 200
    other.close()


def test_logout_revokes_access_cookie_session(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    access = client.cookies.get("automl_access")
    csrf = client.cookies.get("automl_csrf")

    logout_response = client.post(
        "/api/auth/logout",
        headers={"X-CSRF-Token": csrf},
    )
    assert logout_response.status_code == 200

    client.cookies.set("automl_access", access)
    response = client.get("/api/auth/me")
    assert response.status_code == 401


def test_invalid_refresh_jwt_type_is_rejected(auth_client) -> None:
    client, _db, user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")
    access = client.cookies.get("automl_access")
    client.cookies.set("automl_refresh", access)

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )

    assert response.status_code == 401


def test_origin_lookalike_is_rejected(auth_client, monkeypatch) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")

    response = client.post(
        "/api/auth/refresh",
        headers={
            "X-CSRF-Token": csrf,
            "X-Refresh-Idempotency-Key": REFRESH_KEY,
            "Origin": "http://localhost:3000.evil.example",
        },
    )

    assert response.status_code == 403


def test_deleted_or_inactive_user_is_rejected(auth_client) -> None:
    client, db, user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")
    user.is_active = False
    db.commit()

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )

    assert response.status_code == 401


def test_deleted_user_refresh_is_rejected(auth_client) -> None:
    client, db, user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")
    db.delete(user)
    db.commit()

    response = client.post(
        "/api/auth/refresh",
        headers=refresh_headers(csrf),
    )

    assert response.status_code == 401


def test_legacy_google_code_exchange_is_disabled() -> None:
    from fastapi import HTTPException

    from app.api.routes.auth import reject_legacy_google_code_exchange

    with pytest.raises(HTTPException) as error:
        reject_legacy_google_code_exchange()

    assert error.value.status_code == 410


def test_refresh_requires_idempotency_key(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")

    response = client.post(
        "/api/auth/refresh",
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 400


def test_refresh_rejects_invalid_idempotency_key(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")

    response = client.post(
        "/api/auth/refresh",
        headers={
            "X-CSRF-Token": csrf,
            "X-Refresh-Idempotency-Key": "not-a-uuid",
        },
    )

    assert response.status_code == 400


def test_refresh_token_used_as_bearer_and_access_cookie_is_rejected(auth_client) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    refresh = client.cookies.get("automl_refresh")

    bearer = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {refresh}"},
    )
    assert bearer.status_code == 401

    client.cookies.set("automl_access", refresh)
    cookie = client.get("/api/auth/me")
    assert cookie.status_code == 401


def test_legacy_access_token_without_session_id_is_rejected(auth_client) -> None:
    client, _db, user = auth_client
    legacy_access = auth_service.create_access_token({
        "sub": user.id,
        "type": "access",
    })

    client.cookies.set("automl_access", legacy_access)
    response = client.get("/api/auth/me")

    assert response.status_code == 401


@pytest.mark.parametrize("origin", [
    "null",
    "ftp://localhost:3000",
    "http://localhost:3001",
    "https://localhost:3000",
    "http://localhost:3000.evil.example",
    "http://user@localhost:3000",
    "http://localhost:3000/path",
])
def test_malformed_or_untrusted_origins_are_rejected(auth_client, origin) -> None:
    client, _db, _user = auth_client
    login(auth_client)
    csrf = client.cookies.get("automl_csrf")

    response = client.post(
        "/api/auth/refresh",
        headers={
            "X-CSRF-Token": csrf,
            "X-Refresh-Idempotency-Key": REFRESH_KEY,
            "Origin": origin,
        },
    )

    assert response.status_code == 403


def test_host_only_cookie_creation_and_deletion(auth_client, monkeypatch) -> None:
    client, _db, _user = auth_client
    monkeypatch.setattr(settings, "AUTH_COOKIE_DOMAIN", None)
    login_response = login(auth_client)

    set_cookie = "\n".join(login_response.headers.get_list("set-cookie"))
    assert "domain=" not in set_cookie.lower()
    assert "path=/;" in set_cookie.lower()

    csrf = client.cookies.get("automl_csrf")
    logout_response = client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
    deleted = "\n".join(logout_response.headers.get_list("set-cookie"))
    assert "domain=" not in deleted.lower()
    assert "max-age=0" in deleted.lower()


def test_configured_cookie_domain_is_applied_consistently(auth_client, monkeypatch) -> None:
    client, _db, _user = auth_client
    monkeypatch.setattr(settings, "AUTH_COOKIE_DOMAIN", ".example.com")
    login_response = login(auth_client)

    set_cookie = "\n".join(login_response.headers.get_list("set-cookie")).lower()
    assert set_cookie.count("domain=.example.com") >= 3
    assert set_cookie.count("path=/") >= 3

    csrf_match = re.search(r"automl_csrf=([^;]+)", set_cookie)
    assert csrf_match is not None
    csrf = csrf_match.group(1)
    access_match = re.search(r"automl_access=([^;]+)", set_cookie)
    refresh_match = re.search(r"automl_refresh=([^;]+)", set_cookie)
    assert access_match is not None
    assert refresh_match is not None
    logout_response = client.post(
        "/api/auth/logout",
        headers={
            "X-CSRF-Token": csrf,
            "Cookie": (
                f"automl_access={access_match.group(1)}; "
                f"automl_refresh={refresh_match.group(1)}; "
                f"automl_csrf={csrf}"
            ),
        },
    )
    deleted = "\n".join(logout_response.headers.get_list("set-cookie")).lower()
    assert deleted.count("domain=.example.com") >= 3
    assert deleted.count("max-age=0") >= 3


def test_refresh_response_encryption_round_trip_and_invalid_ciphertext() -> None:
    payload = {
        "access_token": "access-token-must-not-be-logged",
        "refresh_token": "refresh-token-must-not-be-logged",
    }
    ciphertext = auth_service.encrypt_refresh_response(payload)
    assert auth_service.decrypt_refresh_response(ciphertext) == payload
    assert auth_service.decrypt_refresh_response("invalid-ciphertext") is None


def test_refresh_response_encryption_context_changes_with_key(monkeypatch) -> None:
    payload = {"access_token": "first", "refresh_token": "second"}
    monkeypatch.setattr(settings, "SECRET_KEY", "a" * 32)
    ciphertext = auth_service.encrypt_refresh_response(payload)

    monkeypatch.setattr(settings, "SECRET_KEY", "b" * 32)
    assert auth_service.decrypt_refresh_response(ciphertext) is None
