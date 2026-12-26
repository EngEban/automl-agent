"""Repair phase 6 backend regressions (CR4-15 aggregated reports/counts)."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import Artifact, Session as UserSession, User


@pytest.fixture
def store(tmp_path):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    report_file = tmp_path / "report.html"
    report_file.write_text("<html>report</html>", encoding="utf-8")
    with factory() as db:
        user = User(email="owner@example.test", hashed_password="x", is_active=True)
        other = User(email="other@example.test", hashed_password="x", is_active=True)
        db.add_all([user, other])
        db.flush()
        session = UserSession(
            user_id=user.id, name="ds", source_type="upload",
            source_path="local.csv", status="created",
            dataset_meta={"n_rows": 120, "n_columns": 7},
        )
        empty = UserSession(
            user_id=user.id, name="empty", source_type="upload",
            source_path="local.csv", status="created", dataset_meta={},
        )
        db.add_all([session, empty])
        db.flush()
        db.add(Artifact(
            session_id=session.id, artifact_type="report",
            file_path=str(report_file), meta={},
        ))
        db.commit()
        ids = SimpleNamespace(
            factory=factory, user_id=user.id, other_id=other.id,
            session_id=session.id, empty_id=empty.id,
        )
    try:
        yield ids
    finally:
        engine.dispose()


def test_latest_reports_aggregates_and_hides_foreign_sessions(store):
    from app.api.routes.artifacts import latest_reports

    with store.factory() as db:
        owner = db.get(User, store.user_id)
        foreign_id = str(uuid.uuid4())
        result = latest_reports(
            db, owner,
            session_ids=[store.session_id, store.empty_id, foreign_id],
        )
    by_id = {item.session_id: item.report for item in result.items}
    assert by_id[store.session_id] is not None
    assert by_id[store.session_id].artifact_type == "report"
    assert by_id[store.empty_id] is None
    assert by_id[foreign_id] is None


def test_session_list_item_carries_counts_and_updated_at(store):
    from app.schemas.session import SessionListItem

    with store.factory() as db:
        session = db.get(UserSession, store.session_id)
        item = SessionListItem.model_validate(session)
    assert item.row_count == 120
    assert item.column_count == 7
    assert item.updated_at is not None


def test_run_history_date_bounds_use_caller_timezone(store):
    """CR4-28: a 01:00Z run is on Jan 1 at UTC+2 but Dec 31 at UTC-5."""
    from datetime import date, datetime, timezone

    from app.db.models import AnalysisRun
    from app.services.run_history import list_run_history

    with store.factory() as db:
        db.add(AnalysisRun(
            session_id=store.session_id,
            requested_by=store.user_id,
            task_id=str(uuid.uuid4()),
            status="succeeded",
            config_json={},
            created_at=datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
        ))
        db.commit()
        plus = list_run_history(
            db, owner_id=str(store.user_id),
            date_from=date(2026, 1, 1), date_to=date(2026, 1, 1),
            tz_offset_minutes=120,
        )
        minus = list_run_history(
            db, owner_id=str(store.user_id),
            date_from=date(2026, 1, 1), date_to=date(2026, 1, 1),
            tz_offset_minutes=-300,
        )
    assert plus["total"] == 1
    assert minus["total"] == 0
