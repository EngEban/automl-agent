from __future__ import annotations

from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
import os
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import sessions as session_routes
from app.db import crud
from app.db.base import Base
from app.db.models import Session as SessionModel
from app.db.models import SessionRecentUsage, User


@pytest.fixture
def recent_store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="recent-owner@example.test", hashed_password="test-only")
        other = User(email="recent-other@example.test", hashed_password="test-only")
        db.add_all([owner, other])
        db.commit()
        result = SimpleNamespace(factory=factory, owner_id=owner.id, other_id=other.id)
    try:
        yield result
    finally:
        engine.dispose()


def _user(user_id: str):
    return SimpleNamespace(id=user_id)


def _session(db, owner_id: str, *, name: str, source_path: str | None = None) -> SessionModel:
    item = SessionModel(
        id=str(uuid4()),
        user_id=owner_id,
        name=name,
        source_type="upload",
        source_path=source_path or f"/private/{name}.csv",
        status="ready",
        dataset_meta={},
    )
    db.add(item)
    db.flush()
    return item


def test_recent_usage_model_has_owner_session_identity_and_nullable_state(recent_store):
    with recent_store.factory() as db:
        session = _session(db, recent_store.owner_id, name="Weather")
        usage = SessionRecentUsage(
            user_id=recent_store.owner_id,
            session_id=session.id,
            last_used_at=None,
            dismissed_at=None,
        )
        db.add(usage)
        db.commit()

        stored = db.get(
            SessionRecentUsage,
            (recent_store.owner_id, session.id),
        )
        assert stored is not None
        assert stored.last_used_at is None
        assert stored.dismissed_at is None


def test_recent_sessions_are_owned_capped_unique_and_newest_first(recent_store):
    with recent_store.factory() as db:
        base_time = datetime(2026, 12, 1, tzinfo=timezone.utc)
        sessions = [_session(db, recent_store.owner_id, name=f"Dataset {index}") for index in range(7)]
        for index, item in enumerate(sessions):
            db.add(
                SessionRecentUsage(
                    user_id=recent_store.owner_id,
                    session_id=item.id,
                    last_used_at=base_time + timedelta(minutes=index),
                )
            )
        other = _session(db, recent_store.other_id, name="Private other")
        db.add(
            SessionRecentUsage(
                user_id=recent_store.other_id,
                session_id=other.id,
                last_used_at=base_time + timedelta(days=1),
            )
        )
        db.commit()

        recommendations = session_routes.recommend_sessions(db, _user(recent_store.owner_id))

        assert [item.id for item in recommendations] == [item.id for item in sessions[-1:-6:-1]]
        assert len({item.id for item in recommendations}) == 5
        assert all(item.id != other.id for item in recommendations)


def test_search_is_owner_scoped_and_keeps_same_named_sessions_distinct(recent_store):
    with recent_store.factory() as db:
        first = _session(db, recent_store.owner_id, name="Same filename", source_path="/a/data.csv")
        second = _session(db, recent_store.owner_id, name="Same filename", source_path="/b/data.csv")
        other = _session(db, recent_store.other_id, name="Same filename", source_path="/other/data.csv")
        db.commit()

        matches = session_routes.list_sessions(
            db,
            _user(recent_store.owner_id),
            limit=50,
            offset=0,
            search="same filename",
        )

        assert {item.id for item in matches} == {first.id, second.id}
        assert other.id not in {item.id for item in matches}


def test_dismissal_preserves_session_and_reuse_restores_it_to_recent(recent_store):
    with recent_store.factory() as db:
        item = _session(db, recent_store.owner_id, name="Reusable")
        db.commit()

        used = session_routes.use_session(item.id, db, _user(recent_store.owner_id))
        assert used.id == item.id
        assert len(session_routes.recommend_sessions(db, _user(recent_store.owner_id))) == 1

        dismissed = session_routes.dismiss_session_recent(
            item.id, db, _user(recent_store.owner_id)
        )
        assert dismissed.dismissed is True
        assert db.get(SessionModel, item.id) is not None
        assert db.get(SessionRecentUsage, (recent_store.owner_id, item.id)).dismissed_at is not None
        assert session_routes.recommend_sessions(db, _user(recent_store.owner_id)) == []

        session_routes.use_session(item.id, db, _user(recent_store.owner_id))
        restored = session_routes.recommend_sessions(db, _user(recent_store.owner_id))
        assert [recent.id for recent in restored] == [item.id]
        usage = db.get(SessionRecentUsage, (recent_store.owner_id, item.id))
        assert usage.dismissed_at is None
        assert usage.last_used_at is not None


def test_use_and_dismiss_reject_foreign_or_unknown_sessions(recent_store):
    with recent_store.factory() as db:
        foreign = _session(db, recent_store.other_id, name="Foreign")
        db.commit()

        for operation in (
            lambda: session_routes.use_session(foreign.id, db, _user(recent_store.owner_id)),
            lambda: session_routes.dismiss_session_recent(foreign.id, db, _user(recent_store.owner_id)),
            lambda: session_routes.use_session(str(uuid4()), db, _user(recent_store.owner_id)),
        ):
            with pytest.raises(HTTPException) as exc_info:
                operation()
            assert exc_info.value.status_code == 404

        assert db.scalars(select(SessionRecentUsage)).all() == []


def test_concurrent_use_requests_leave_one_recent_usage_row_in_postgresql():
    database_url = os.environ.get("MODEL_REGISTRY_TEST_DATABASE_URL")
    if not database_url or os.environ.get("MODEL_REGISTRY_TEST_DATABASE_DISPOSABLE") != "1":
        pytest.skip(
            "Set MODEL_REGISTRY_TEST_DATABASE_URL and MODEL_REGISTRY_TEST_DATABASE_DISPOSABLE=1 "
            "to an explicitly dedicated PostgreSQL test database."
        )

    engine = create_engine(database_url, pool_pre_ping=True)
    if engine.dialect.name != "postgresql":
        engine.dispose()
        pytest.skip("The dataset picker concurrency test requires PostgreSQL.")

    factory = sessionmaker(bind=engine, expire_on_commit=False)
    owner_id = None
    try:
        Base.metadata.create_all(engine)
        with factory() as db:
            owner = User(
                email=f"dataset-picker-{uuid4()}@example.test",
                hashed_password="test-only",
            )
            db.add(owner)
            db.flush()
            owner_id = str(owner.id)
            item = _session(db, owner_id, name="Concurrent dataset")
            db.commit()
            session_id = item.id

        barrier = threading.Barrier(2)

        def use_session() -> str:
            with factory() as db:
                barrier.wait(timeout=10)
                used = crud.use_session(db, owner_id, session_id)
                assert used is not None
                return used.id

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda _index: use_session(), range(2)))

        assert outcomes == [session_id, session_id]
        with factory() as db:
            rows = db.scalars(
                select(SessionRecentUsage).where(
                    SessionRecentUsage.user_id == owner_id,
                    SessionRecentUsage.session_id == session_id,
                )
            ).all()
            assert len(rows) == 1
            assert rows[0].last_used_at is not None
    finally:
        if owner_id is not None:
            with factory() as db:
                owner = db.get(User, owner_id)
                if owner is not None:
                    db.delete(owner)
                    db.commit()
        engine.dispose()
