"""Desktop auto local session: no login/registration on desktop.

The endpoint must mint a session only for the Tauri webview talking
to its loopback sidecar, adopt an existing account when one exists
(old desktop login installs keep their data), and stay invisible
(404) on the web and on a desktop profile exposed remotely.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import User
from app.db.session import get_db
from app.main import app
from app.services import auth_service

LAUNCH_SECRET = "test-launch-secret-" + "a" * 48
INSTANCE_ID = "test-instance-" + "b" * 32
DESKTOP_HEADERS = {
    "Origin": "http://tauri.localhost",
    "X-Melyron-Desktop-Session": "1",
    "X-Melyron-Desktop-Launch-Secret": LAUNCH_SECRET,
}


@pytest.fixture
def desktop_client(monkeypatch, tmp_path):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, future=True)
    db = testing_session()

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "ENVIRONMENT", "desktop")
    monkeypatch.setattr(settings, "APP_BASE_URL", "http://127.0.0.1:8100")
    monkeypatch.setattr(settings, "FRONTEND_URL", "http://tauri.localhost")
    monkeypatch.setattr(
        settings,
        "CORS_ORIGINS",
        [
            "http://tauri.localhost",
            "https://tauri.localhost",
            "tauri://localhost",
            "http://127.0.0.1:8100",
        ],
    )
    monkeypatch.setattr(settings, "MELYRON_DESKTOP_LAUNCH_SECRET", LAUNCH_SECRET)
    monkeypatch.setattr(settings, "MELYRON_DESKTOP_INSTANCE_ID", INSTANCE_ID)
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "closed")
    monkeypatch.setattr(settings, "DEPLOYMENT_MODE", "auto")
    # Desktop state profile: rate limiting uses the SQLite store,
    # not Redis (which would fail closed in the remote-posture test).
    monkeypatch.setattr(
        settings, "REDIS_STATE_URL", f"sqlite:///{tmp_path}/state.db"
    )

    @asynccontextmanager
    async def isolated_test_lifespan(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", isolated_test_lifespan)

    with TestClient(
        app,
        base_url="http://127.0.0.1:8100",
        client=("127.0.0.1", 50000),
    ) as client:
        yield client, db

    app.dependency_overrides.pop(get_db, None)
    db.close()


def test_desktop_session_provisions_single_local_user(desktop_client):
    client, db = desktop_client
    response = client.post("/api/auth/desktop-session", headers=DESKTOP_HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["user"]["email"] == "local@melyron.desktop"
    assert body["user"]["is_active"] is True
    assert response.headers.get("x-csrf-token")

    again = client.post("/api/auth/desktop-session", headers=DESKTOP_HEADERS)
    assert again.status_code == 200
    assert again.json()["user"]["id"] == body["user"]["id"]
    users = db.scalars(select(User)).all()
    assert len(users) == 1


def test_desktop_session_adopts_existing_account(desktop_client):
    client, db = desktop_client
    existing = User(
        email="owner@example.com",
        hashed_password=auth_service.get_password_hash("correct horse battery"),
        is_active=True,
    )
    db.add(existing)
    db.commit()
    db.refresh(existing)

    response = client.post("/api/auth/desktop-session", headers=DESKTOP_HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["user"]["id"] == str(existing.id)
    assert len(db.scalars(select(User)).all()) == 1


def test_desktop_session_guards(desktop_client):
    client, _db = desktop_client
    # Missing custom header (simple cross-site request shape).
    assert client.post(
        "/api/auth/desktop-session",
        headers={"Origin": "http://tauri.localhost"},
    ).status_code == 403
    # Arbitrary website origin, even with the header.
    assert client.post(
        "/api/auth/desktop-session",
        headers={"Origin": "https://evil.example", "X-Melyron-Desktop-Session": "1"},
    ).status_code == 403
    # No origin at all.
    assert client.post(
        "/api/auth/desktop-session",
        headers={"X-Melyron-Desktop-Session": "1"},
    ).status_code == 403
    # DNS-rebinding style Host.
    assert client.post(
        "/api/auth/desktop-session",
        headers={**DESKTOP_HEADERS, "Host": "evil.example"},
    ).status_code == 403
    # Linux webview origin is trusted too.
    assert client.post(
        "/api/auth/desktop-session",
        headers={**DESKTOP_HEADERS, "Origin": "tauri://localhost"},
    ).status_code == 200


def test_desktop_session_non_loopback_peer_refused(desktop_client):
    _client, _db = desktop_client
    with TestClient(
        app,
        base_url="http://127.0.0.1:8100",
        client=("203.0.113.9", 50000),
    ) as remote_client:
        assert remote_client.post(
            "/api/auth/desktop-session", headers=DESKTOP_HEADERS
        ).status_code == 403


def test_credential_auth_disabled_on_desktop(desktop_client):
    client, _db = desktop_client
    assert client.get("/api/auth/registration").json() == {
        "mode": "closed",
        "terms_required": False,
    }
    assert client.post(
        "/api/auth/register",
        json={
            "email": "new@example.com",
            "password": "correct horse battery",
            "terms_accepted": True,
        },
    ).status_code == 404
    assert client.post(
        "/api/auth/login",
        json={"email": "owner@example.com", "password": "correct horse battery"},
    ).status_code == 404
    assert client.get("/api/auth/google/start").status_code == 404
    assert client.post(
        "/api/auth/password-reset/request", json={"email": "owner@example.com"}
    ).status_code == 404


def test_desktop_session_invisible_on_web(desktop_client, monkeypatch):
    client, _db = desktop_client
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    assert client.post(
        "/api/auth/desktop-session", headers=DESKTOP_HEADERS
    ).status_code == 404


def test_desktop_session_invisible_when_desktop_exposed_remote(
    desktop_client, monkeypatch
):
    client, _db = desktop_client
    monkeypatch.setattr(settings, "APP_BASE_URL", "https://api.example.org")
    monkeypatch.setattr(settings, "FRONTEND_URL", "https://app.example.org")
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["https://app.example.org"])
    assert client.post(
        "/api/auth/desktop-session", headers=DESKTOP_HEADERS
    ).status_code == 404
    # Web auth is back in that posture (401, not the desktop 404).
    assert client.post(
        "/api/auth/login",
        json={"email": "owner@example.com", "password": "wrong password here"},
    ).status_code == 401


def test_account_endpoints_hidden_on_desktop(desktop_client):
    client, _db = desktop_client
    session = client.post("/api/auth/desktop-session", headers=DESKTOP_HEADERS)
    assert session.status_code == 200, session.text
    headers = {"Authorization": f"Bearer {session.json()['access_token']}"}
    for method, path in [
        ("get", "/api/auth/account/profile"),
        ("patch", "/api/auth/account/profile"),
        ("post", "/api/auth/account/password"),
        ("get", "/api/auth/account/sessions"),
        ("get", "/api/auth/account/export"),
        ("get", "/api/auth/account/export/archive"),
        ("post", "/api/auth/account/deactivate"),
        ("post", "/api/auth/account/delete"),
    ]:
        response = client.request(method, path, headers=headers, json={})
        assert response.status_code == 404, (method, path, response.text)
    # Unauthenticated too: the surface is absent, not merely locked.
    assert client.get("/api/auth/account/profile").status_code == 404
    # Metrics are not served by the sidecar either. (Docs URLs are
    # decided at app construction from the real desktop profile.)
    assert client.get("/metrics").status_code == 404


def test_desktop_session_clears_scheduled_deletion(desktop_client):
    from datetime import datetime, timezone

    client, db = desktop_client
    existing = User(
        email="owner@example.com",
        hashed_password=auth_service.get_password_hash("correct horse battery"),
        is_active=False,
        deactivated_at=datetime.now(timezone.utc),
        deletion_scheduled_at=datetime.now(timezone.utc),
    )
    db.add(existing)
    db.commit()
    db.refresh(existing)

    response = client.post("/api/auth/desktop-session", headers=DESKTOP_HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["user"]["id"] == str(existing.id)
    db.refresh(existing)
    assert existing.is_active is True
    assert existing.deactivated_at is None
    assert existing.deletion_scheduled_at is None
    assert len(db.scalars(select(User)).all()) == 1


def test_desktop_name_only_profile(desktop_client):
    client, _db = desktop_client
    session = client.post("/api/auth/desktop-session", headers=DESKTOP_HEADERS)
    assert session.status_code == 200, session.text
    assert session.json()["user"]["display_name"] is None
    headers = {"Authorization": f"Bearer {session.json()['access_token']}"}
    response = client.patch(
        "/api/auth/me/display-name", headers=headers, json={"display_name": "  Eban  Tbail "}
    )
    assert response.status_code == 200, response.text
    assert response.json()["display_name"] == "Eban Tbail"


def test_desktop_session_requires_per_launch_secret(desktop_client, monkeypatch):
    client, _db = desktop_client
    # Forgeable headers alone (the old contract) no longer mint.
    without = {k: v for k, v in DESKTOP_HEADERS.items()
               if k != "X-Melyron-Desktop-Launch-Secret"}
    assert client.post(
        "/api/auth/desktop-session", headers=without
    ).status_code == 403
    # Wrong secret (another launch / another local user guessing).
    assert client.post(
        "/api/auth/desktop-session",
        headers={**DESKTOP_HEADERS,
                 "X-Melyron-Desktop-Launch-Secret": "wrong-" + "c" * 48},
    ).status_code == 403
    # Correct secret for this launch mints.
    assert client.post(
        "/api/auth/desktop-session", headers=DESKTOP_HEADERS
    ).status_code == 200
    # Unconfigured launch secret fails closed, never falls back.
    monkeypatch.setattr(settings, "MELYRON_DESKTOP_LAUNCH_SECRET", "")
    assert client.post(
        "/api/auth/desktop-session", headers=DESKTOP_HEADERS
    ).status_code == 403


def test_desktop_health_identity_and_signed_proof(desktop_client):
    import hashlib
    import hmac

    client, _db = desktop_client
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert body["instance_id"] == INSTANCE_ID
    assert "proof" not in body
    nonce = "0123456789abcdef" * 2
    signed = client.get(
        "/health", headers={"X-Melyron-Health-Nonce": nonce}
    ).json()
    expected = hmac.new(
        LAUNCH_SECRET.encode(),
        f"melyron-health-v1:{INSTANCE_ID}:{nonce}".encode(),
        hashlib.sha256,
    ).hexdigest()
    assert signed["proof"] == expected
    # A different nonce yields a different proof (no replay), and a
    # malformed nonce gets no proof at all.
    other = client.get(
        "/health", headers={"X-Melyron-Health-Nonce": "f" * 32}
    ).json()
    assert other["proof"] != expected
    assert "proof" not in client.get(
        "/health", headers={"X-Melyron-Health-Nonce": "not-a-nonce"}
    ).json()
    # The secret itself never appears in health output.
    assert LAUNCH_SECRET not in str(signed)


def test_web_health_has_no_desktop_identity(desktop_client, monkeypatch):
    client, _db = desktop_client
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    body = client.get(
        "/health", headers={"X-Melyron-Health-Nonce": "a" * 32}
    ).json()
    assert body["status"] == "healthy"
    assert "instance_id" not in body
    assert "proof" not in body
