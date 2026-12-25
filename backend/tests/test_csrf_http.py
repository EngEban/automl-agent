"""HTTP-level coverage for cookie-authenticated mutation CSRF checks."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.csrf import ACCESS_COOKIE, CSRF_COOKIE
from app.api.deps import get_db
from app.config.settings import settings
from app.db.base import Base
from app.db.models import AnalysisRun, Session as DatasetSession, User
from app.main import app
from app.services import auth_service

TRUSTED_ORIGIN = "http://localhost:3000"


@pytest_asyncio.fixture
async def csrf_client(monkeypatch):
    """Exercise the actual ASGI app with a disposable in-memory database."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, future=True)
    db = testing_session()
    user = User(
        email="csrf-http@example.com",
        hashed_password=auth_service.get_password_hash("password-123"),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    def override_get_db():
        yield db

    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "FRONTEND_URL", TRUSTED_ORIGIN)

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client, db, user
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        db.close()
        engine.dispose()


async def _login(client: httpx.AsyncClient) -> str:
    response = await client.post(
        "/api/auth/login",
        json={"email": "csrf-http@example.com", "password": "password-123"},
    )
    assert response.status_code == 200
    return response.json()["access_token"]


def _add_session(db, user: User, *, archived: bool = False) -> DatasetSession:
    dataset = DatasetSession(
        id=str(uuid.uuid4()),
        user_id=str(user.id),
        name="CSRF dataset",
        source_type="upload",
        source_path="unused-by-this-test.csv",
        status="ready",
        dataset_meta={},
        archived_at=(datetime.now(timezone.utc) if archived else None),
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset
@pytest.mark.asyncio
async def test_cookie_mutations_reject_missing_csrf_for_all_http_verbs(csrf_client) -> None:
    client, db, user = csrf_client
    await _login(client)
    active_dataset = _add_session(db, user)
    archived_dataset = _add_session(db, user, archived=True)
    cancel_run = AnalysisRun(
        id=str(uuid.uuid4()),
        session_id=active_dataset.id,
        requested_by=str(user.id),
        status="running",
        task_id=str(uuid.uuid4()),
        config_json={},
    )
    retry_run = AnalysisRun(
        id=str(uuid.uuid4()),
        session_id=active_dataset.id,
        requested_by=str(user.id),
        status="queued",
        task_id=str(uuid.uuid4()),
        config_json={},
    )
    db.add_all([cancel_run, retry_run])
    db.commit()

    mutations = [
        ("POST", f"/api/sessions/{active_dataset.id}/archive", None),
        ("POST", f"/api/sessions/{archived_dataset.id}/restore", None),
        ("POST", f"/api/runs/{cancel_run.id}/cancel", None),
        ("POST", f"/api/runs/{retry_run.id}/retry", None),
        ("POST", "/api/auth/account/sessions/revoke-others", None),
        ("POST", "/api/auth/push-subscription", {"endpoint": "https://push.example/sub"}),
        ("PATCH", f"/api/sessions/{active_dataset.id}", {"name": "renamed"}),
        ("DELETE", f"/api/sessions/{active_dataset.id}/recent", None),
        (
            "PUT",
            "/api/settings/ai-providers/assignments/pipeline_agent",
            {"profile_id": str(uuid.uuid4())},
        ),
        ("DELETE", "/api/settings/ai-providers/assignments/pipeline_agent", None),
    ]

    for method, path, body in mutations:
        body_options = {"json": body} if body is not None else {}
        response = await client.request(method, path, **body_options)
        assert response.status_code == 403, f"{method} {path}: {response.text}"

    db.expire_all()
    assert db.get(DatasetSession, active_dataset.id).archived_at is None
    assert db.get(DatasetSession, archived_dataset.id).archived_at is not None
    assert db.get(DatasetSession, active_dataset.id).name == "CSRF dataset"
    assert db.get(AnalysisRun, cancel_run.id).status == "running"
    assert db.get(AnalysisRun, retry_run.id).status == "queued"
    assert db.get(User, user.id).push_subscription is None


@pytest.mark.asyncio
async def test_cookie_post_requires_matching_token_and_trusted_origin_and_reaches_handler(csrf_client) -> None:
    client, db, user = csrf_client
    await _login(client)
    csrf = client.cookies.get(CSRF_COOKIE)
    dataset = _add_session(db, user)
    path = f"/api/sessions/{dataset.id}/archive"

    missing = await client.post(path, headers={"Origin": TRUSTED_ORIGIN})
    wrong = await client.post(
        path,
        headers={"X-CSRF-Token": "wrong-token", "Origin": TRUSTED_ORIGIN},
    )
    untrusted = await client.post(
        path,
        headers={"X-CSRF-Token": csrf, "Origin": "http://attacker.example"},
    )
    client.cookies.delete(CSRF_COOKIE, domain="testserver.local")
    header_without_cookie = await client.post(
        path,
        headers={"X-CSRF-Token": csrf, "Origin": TRUSTED_ORIGIN},
    )
    client.cookies.set(CSRF_COOKIE, csrf, domain="testserver.local")
    form_attack = await client.post(
        path,
        data={"archive": "true"},
        headers={"Origin": "http://attacker.example"},
    )

    assert [missing.status_code, wrong.status_code, untrusted.status_code] == [403, 403, 403]
    assert header_without_cookie.status_code == 403
    assert form_attack.status_code == 403
    assert db.get(DatasetSession, dataset.id).archived_at is None

    accepted = await client.post(
        path,
        headers={"X-CSRF-Token": csrf, "Origin": TRUSTED_ORIGIN},
    )
    assert accepted.status_code == 200
    db.expire_all()
    assert db.get(DatasetSession, dataset.id).archived_at is not None


@pytest.mark.asyncio
async def test_cookie_mutation_accepts_trusted_referer_when_origin_is_absent(csrf_client) -> None:
    client, db, user = csrf_client
    await _login(client)
    csrf = client.cookies.get(CSRF_COOKIE)
    dataset = _add_session(db, user)

    response = await client.post(
        f"/api/sessions/{dataset.id}/archive",
        headers={
            "X-CSRF-Token": csrf,
            "Referer": f"{TRUSTED_ORIGIN}/workspace/datasets",
        },
    )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_bearer_mutation_without_csrf_keeps_existing_authentication(csrf_client) -> None:
    client, db, user = csrf_client
    access_token = await _login(client)
    client.cookies.delete(ACCESS_COOKIE, domain="testserver.local")
    client.cookies.delete(CSRF_COOKIE, domain="testserver.local")
    dataset = _add_session(db, user)

    response = await client.post(
        f"/api/sessions/{dataset.id}/archive",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    account_response = await client.post(
        "/api/auth/account/sessions/revoke-others",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert response.status_code == 200
    assert account_response.status_code == 200


@pytest.mark.asyncio
async def test_refresh_cookie_mutation_requires_origin_and_csrf(csrf_client) -> None:
    client, _db, _user = csrf_client
    await _login(client)
    csrf = client.cookies.get(CSRF_COOKIE)

    response = await client.post(
        "/api/auth/refresh",
        headers={
            "X-CSRF-Token": csrf,
            "X-Refresh-Idempotency-Key": "11111111-1111-4111-8111-111111111111",
        },
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_restore_and_cancel_with_valid_csrf_reach_handlers(csrf_client) -> None:
    client, db, user = csrf_client
    await _login(client)
    csrf = client.cookies.get(CSRF_COOKIE)
    dataset = _add_session(db, user, archived=True)

    restored = await client.post(
        f"/api/sessions/{dataset.id}/restore",
        headers={"X-CSRF-Token": csrf, "Origin": TRUSTED_ORIGIN},
    )
    assert restored.status_code == 200
    assert db.get(DatasetSession, dataset.id).archived_at is None

    run = AnalysisRun(
        id=str(uuid.uuid4()),
        session_id=dataset.id,
        requested_by=str(user.id),
        status="running",
        task_id=str(uuid.uuid4()),
        config_json={},
    )
    db.add(run)
    db.commit()
    cancelled = await client.post(
        f"/api/runs/{run.id}/cancel",
        headers={"X-CSRF-Token": csrf, "Origin": TRUSTED_ORIGIN},
    )
    assert cancelled.status_code == 202
    db.expire_all()
    assert db.get(AnalysisRun, run.id).status == "cancelling"
