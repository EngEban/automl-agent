"""Opt-in PostgreSQL concurrency tests for refresh-session rotation."""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.requests import Request
from fastapi import Response

from app.api.routes import auth as auth_route
from app.db.models import RefreshSession, User
from app.services import auth_service


AUTH_TEST_DATABASE_URL = os.environ.get("AUTH_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not AUTH_TEST_DATABASE_URL,
    reason="Set AUTH_TEST_DATABASE_URL to an explicitly dedicated test database.",
)


def _request(refresh_token: str, csrf: str, idempotency_key: str) -> Request:
    headers = [
        (b"cookie", f"automl_refresh={refresh_token}; automl_csrf={csrf}".encode("ascii")),
        (b"x-csrf-token", csrf.encode("ascii")),
        (b"x-refresh-idempotency-key", idempotency_key.encode("ascii")),
        (b"origin", b"http://localhost:3000"),
    ]
    return Request({
        "type": "http",
        "method": "POST",
        "path": "/api/auth/refresh",
        "headers": headers,
        "query_string": b"",
        "scheme": "http",
        "server": ("testserver", 80),
        "client": ("testclient", 1234),
    })


def test_concurrent_identical_refresh_is_idempotent() -> None:
    assert AUTH_TEST_DATABASE_URL
    engine = create_engine(AUTH_TEST_DATABASE_URL, pool_pre_ping=True)
    RefreshSession.__table__.drop(engine, checkfirst=True)
    User.__table__.drop(engine, checkfirst=True)
    User.__table__.create(engine)
    RefreshSession.__table__.create(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    setup = Session()
    user = User(
        email="postgres-concurrency@example.com",
        hashed_password=auth_service.get_password_hash("password-123"),
        is_active=True,
    )
    setup.add(user)
    setup.commit()
    setup.refresh(user)

    jti = "concurrency-current-jti"
    sid = "11111111-1111-4111-8111-111111111111"
    row = RefreshSession(
        id=sid,
        user_id=user.id,
        current_jti_hash=auth_service.refresh_jti_hash(jti),
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
    )
    setup.add(row)
    setup.commit()
    setup.close()

    refresh_token = auth_service.create_refresh_token({
        "sub": user.id,
        "type": "refresh",
        "sid": sid,
        "jti": jti,
    })
    csrf = "concurrency-csrf"
    idempotency_key = "22222222-2222-4222-8222-222222222222"
    barrier = threading.Barrier(2)

    def invoke() -> tuple[int, object]:
        db = Session()
        barrier.wait()
        result = auth_route.refresh_session(
            _request(refresh_token, csrf, idempotency_key),
            Response(),
            db,
        )
        db.close()
        status = getattr(result, "status_code", 200)
        if isinstance(result, dict):
            return status, result["access_token"]
        return status, result

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _i: invoke(), range(2)))

    assert sorted(status for status, _ in outcomes) == [200, 200]
    assert outcomes[0][1] == outcomes[1][1]

    verify = Session()
    saved = verify.get(RefreshSession, sid)
    assert saved.revoked_at is None
    verify.close()
    engine.dispose()


def test_concurrent_different_refresh_operation_reuses_and_revokes() -> None:
    assert AUTH_TEST_DATABASE_URL
    engine = create_engine(AUTH_TEST_DATABASE_URL, pool_pre_ping=True)
    RefreshSession.__table__.drop(engine, checkfirst=True)
    User.__table__.drop(engine, checkfirst=True)
    User.__table__.create(engine)
    RefreshSession.__table__.create(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    setup = Session()
    user = User(
        email="postgres-replay@example.com",
        hashed_password=auth_service.get_password_hash("password-123"),
        is_active=True,
    )
    setup.add(user)
    setup.commit()
    setup.refresh(user)

    jti = "replay-current-jti"
    sid = "33333333-3333-4333-8333-333333333333"
    setup.add(RefreshSession(
        id=sid,
        user_id=user.id,
        current_jti_hash=auth_service.refresh_jti_hash(jti),
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
    ))
    setup.commit()
    setup.close()

    refresh_token = auth_service.create_refresh_token({
        "sub": user.id,
        "type": "refresh",
        "sid": sid,
        "jti": jti,
    })
    csrf = "replay-csrf"
    keys = (
        "44444444-4444-4444-8444-444444444444",
        "55555555-5555-4555-8555-555555555555",
    )
    barrier = threading.Barrier(2)

    def invoke(key: str) -> int:
        db = Session()
        barrier.wait()
        result = auth_route.refresh_session(
            _request(refresh_token, csrf, key),
            Response(),
            db,
        )
        db.close()
        return getattr(result, "status_code", 200)

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(invoke, keys))

    assert sorted(statuses) == [200, 401]

    verify = Session()
    saved = verify.get(RefreshSession, sid)
    assert saved.revoked_at is not None
    verify.close()
    engine.dispose()
