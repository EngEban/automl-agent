"""Performance/load budget checks (T-05), opt-in via ``-m perf``.

These guard the phase-9 scaling fixes against regression: bounded
list queries, candidate-scoped deletion previews, and cache hits
must stay cheap as unrelated platform data grows. Budgets are
deliberately generous (shared runners are noisy); the point is
catching order-of-magnitude regressions like the old
scan-everything deletion preview, not micro-benchmarking.

Run: python -m pytest -m perf tests/test_performance_budgets.py
Record results in docs/operations/SCALING.md when they change.
"""
from __future__ import annotations

import time
import uuid

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

pytestmark = pytest.mark.perf


@pytest.fixture()
def db():
    from app.db.base import Base
    import app.db.models  # noqa: F401

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        session.info["engine"] = engine
        yield session


def _seed(db, *, sessions: int, artifacts_per_session: int):
    from app.db.models import Artifact, Session as SessionModel, User

    user = User(
        id=str(uuid.uuid4()),
        email=f"{uuid.uuid4().hex[:8]}@example.com",
        hashed_password="x",
        is_active=True,
    )
    db.add(user)
    rows = []
    for index in range(sessions):
        row = SessionModel(
            id=str(uuid.uuid4()),
            user_id=user.id,
            name=f"s{index}",
            source_type="upload",
            source_path=f"/storage/{index}/data.csv",
            status="ready",
            dataset_meta={},
        )
        db.add(row)
        rows.append(row)
        for artifact_index in range(artifacts_per_session):
            db.add(
                Artifact(
                    id=str(uuid.uuid4()),
                    session_id=row.id,
                    artifact_type="report",
                    file_path=f"/storage/{index}/{artifact_index}.pdf",
                    meta={},
                )
            )
    db.commit()
    return user, rows


def test_deletion_reference_check_scales_with_candidates_not_platform(db, tmp_path):
    """P-03: 200 unrelated sessions must not slow the check."""
    from pathlib import Path

    from app.services.session_service import _path_reference_set

    _user, rows = _seed(db, sessions=200, artifacts_per_session=5)
    candidates = {(tmp_path / "mine.csv").resolve()}
    started = time.perf_counter()
    referenced = _path_reference_set(db, rows[0].id, candidates)
    elapsed = time.perf_counter() - started
    assert referenced == set()
    assert elapsed < 2.0, f"candidate check took {elapsed:.2f}s"
    assert isinstance(candidates.pop(), Path)


def test_bounded_list_query_count_and_time(db):
    """P-06/P-11: list helpers stay one bounded query."""
    from app.db import crud

    _user, rows = _seed(db, sessions=20, artifacts_per_session=50)
    engine = db.info["engine"]
    statements = []

    @event.listens_for(engine, "before_cursor_execute")
    def _count(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    try:
        started = time.perf_counter()
        artifacts = crud.list_artifacts(db, rows[0].id, limit=10)
        elapsed = time.perf_counter() - started
    finally:
        event.remove(engine, "before_cursor_execute", _count)
    assert len(artifacts) == 10
    assert len(statements) == 1
    assert elapsed < 1.0


def test_inference_cache_hit_avoids_reload(tmp_path, monkeypatch):
    """P-04: second load of the same artifact is a cache hit."""
    import joblib

    from app.services import inference_service

    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": list(range(10_000))}, path)
    monkeypatch.setattr(
        inference_service,
        "read_verified_artifact_bytes",
        lambda p, **_k: p.read_bytes(),
    )
    inference_service._artifact_cache.clear()
    first = inference_service._load_artifact_cached(path)
    started = time.perf_counter()
    for _ in range(50):
        assert inference_service._load_artifact_cached(path) is first
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"50 cache hits took {elapsed:.2f}s"
