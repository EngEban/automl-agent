"""Gate 4: token-expiry behaviour on authenticated download routes.

Downloads carry the short-lived access token; there is no separate
download token. These tests pin the fail-closed contract on a real
download route (account export) plus owner scoping on an artifact
download: expired, tampered, missing, wrong-type and revoked-session
tokens get 401 with no file body, and another user's valid token
cannot reach the owner's session download.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.db.base import Base
from app.db.models import RefreshSession, Session as DatasetSession, User
from app.db.session import get_db
from app.main import app
from app.services import auth_service

EXPORT_PATH = "/api/auth/account/export"


@pytest.fixture
def download_client(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, future=True)
    db = testing_session()
    owner = User(
        email="owner@example.com",
        hashed_password=auth_service.get_password_hash("password-123"),
        is_active=True,
    )
    other = User(
        email="other@example.com",
        hashed_password=auth_service.get_password_hash("password-456"),
        is_active=True,
    )
    db.add_all([owner, other])
    db.commit()
    db.refresh(owner)
    db.refresh(other)
    dataset = DatasetSession(
        user_id=str(owner.id),
        name="owner-data",
        source_type="upload",
        source_path="owner-data.csv",
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "FRONTEND_URL", "http://localhost:3000")

    @asynccontextmanager
    async def isolated_test_lifespan(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", isolated_test_lifespan)

    with TestClient(app) as client:
        yield client, db, owner, other, dataset

    app.dependency_overrides.pop(get_db, None)
    db.close()


def _login(client, email: str, password: str) -> str:
    response = client.post(
        "/api/auth/login", json={"email": email, "password": password}
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _sid_of(token: str) -> str:
    return jwt.decode(token, options={"verify_signature": False})["sid"]


def test_authorized_download_succeeds(download_client) -> None:
    client, _db, _owner, _other, _dataset = download_client
    token = _login(client, "owner@example.com", "password-123")

    response = client.get(EXPORT_PATH, headers=_bearer(token))

    assert response.status_code == 200
    assert "attachment" in response.headers["content-disposition"]


def test_expired_access_token_fails_closed_on_download(download_client) -> None:
    client, _db, owner, _other, _dataset = download_client
    token = _login(client, "owner@example.com", "password-123")
    expired = auth_service.create_access_token(
        {"sub": str(owner.id), "type": "access", "sid": _sid_of(token)},
        expires_minutes=-1,
    )
    client.cookies.clear()

    response = client.get(EXPORT_PATH, headers=_bearer(expired))

    assert response.status_code == 401
    assert "content-disposition" not in response.headers


def test_tampered_and_missing_tokens_fail_closed_on_download(
    download_client,
) -> None:
    client, _db, _owner, _other, _dataset = download_client
    token = _login(client, "owner@example.com", "password-123")
    header, payload, signature = token.split(".")
    tampered = f"{header}.{payload}.{'A' * len(signature)}"
    client.cookies.clear()

    assert client.get(EXPORT_PATH, headers=_bearer(tampered)).status_code == 401
    assert client.get(EXPORT_PATH).status_code == 401
    assert client.get(EXPORT_PATH, headers=_bearer("not-a-jwt")).status_code == 401


def test_refresh_token_is_not_a_download_credential(download_client) -> None:
    client, _db, owner, _other, _dataset = download_client
    token = _login(client, "owner@example.com", "password-123")
    refresh = auth_service.create_refresh_token(
        {"sub": str(owner.id), "sid": _sid_of(token)}
    )
    client.cookies.clear()

    response = client.get(EXPORT_PATH, headers=_bearer(refresh))

    assert response.status_code == 401


def test_revoked_session_token_cannot_be_reused_for_download(
    download_client,
) -> None:
    client, db, _owner, _other, _dataset = download_client
    token = _login(client, "owner@example.com", "password-123")
    assert client.get(EXPORT_PATH, headers=_bearer(token)).status_code == 200

    session_row = db.get(RefreshSession, _sid_of(token))
    from datetime import datetime, timezone

    session_row.revoked_at = datetime.now(timezone.utc)
    db.commit()
    client.cookies.clear()

    assert client.get(EXPORT_PATH, headers=_bearer(token)).status_code == 401


def test_other_users_valid_token_cannot_download_owner_session(
    download_client,
) -> None:
    client, _db, _owner, _other, dataset = download_client
    other_token = _login(client, "other@example.com", "password-456")
    client.cookies.clear()

    response = client.get(
        f"/api/artifacts/{dataset.id}/report", headers=_bearer(other_token)
    )

    # Owner scoping hides existence: 404, never the file or a 403 oracle.
    assert response.status_code == 404
    assert "content-disposition" not in response.headers
