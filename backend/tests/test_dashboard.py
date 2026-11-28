from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import configure_mappers, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes.dashboard import dashboard_summary
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Experiment,
    ModelVersion,
    RunEvent,
    Session as DatasetSession,
    User,
)
from app.schemas.dashboard import DashboardSummaryRead
from app.services.dashboard_service import get_dashboard_summary


@pytest.fixture
def dashboard_store():
    configure_mappers()
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    owner = User(email="dashboard-owner@example.test", hashed_password="test")
    other = User(email="dashboard-other@example.test", hashed_password="test")
    db.add_all([owner, other])
    db.flush()
    owner_session = DatasetSession(
        user_id=owner.id,
        name="Owner data",
        source_type="upload",
        source_path="owner-only.csv",
    )
    other_session = DatasetSession(
        user_id=other.id,
        name="Other user's private data",
        source_type="upload",
        source_path="private.csv",
    )
    db.add_all([owner_session, other_session])
    db.commit()
    store = SimpleNamespace(
        engine=engine,
        factory=factory,
        owner_id=owner.id,
        other_id=other.id,
        session_id=owner_session.id,
        other_session_id=other_session.id,
    )
    db.close()
    try:
        yield store
    finally:
        engine.dispose()


def _add_run(store, *, status: str, other_owner: bool = False) -> str:
    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.other_session_id if other_owner else store.session_id,
            requested_by=store.other_id if other_owner else store.owner_id,
            status=status,
            config_json={},
        )
        db.add(run)
        db.commit()
        return run.id


def test_dashboard_empty_counts_and_authenticated_response_schema(dashboard_store):
    with dashboard_store.factory() as db:
        # A fresh owner has no rows, even when another account has a dataset.
        other = User(email="empty-dashboard@example.test", hashed_password="test")
        db.add(other)
        db.commit()
        response = dashboard_summary(db, other, activity_limit=10)

    assert isinstance(response, DashboardSummaryRead)
    assert response.datasets_total == 0
    assert response.runs_total == 0
    assert response.runs_completed == 0
    assert response.models_total == 0
    assert response.activity == []
    assert response.recent_runs == []


def test_dashboard_aggregates_owner_statuses_and_model_versions(dashboard_store):
    statuses = ["succeeded", "partially_completed", "failed", "queued", "running", "cancelled"]
    run_ids = [_add_run(dashboard_store, status=status) for status in statuses]
    other_run_id = _add_run(dashboard_store, status="succeeded", other_owner=True)

    with dashboard_store.factory() as db:
        experiment = Experiment(
            run_id=run_ids[0],
            session_id=dashboard_store.session_id,
            name="Model experiment",
            config_json={},
        )
        db.add(experiment)
        db.flush()
        db.add_all(
            [
                ModelVersion(
                    experiment_id=experiment.id,
                    version=version,
                    model_name=f"model-{version}",
                    artifact_uri=f"artifacts/model-{version}",
                    schema_json={},
                    metrics_json={},
                    parameters_json={},
                )
                for version in (1, 2)
            ]
        )
        other_experiment = Experiment(
            run_id=other_run_id,
            session_id=dashboard_store.other_session_id,
            name="Other user's experiment",
            config_json={},
        )
        db.add(other_experiment)
        db.flush()
        db.add(
            ModelVersion(
                experiment_id=other_experiment.id,
                version=1,
                model_name="private-model",
                artifact_uri="artifacts/private-model",
                schema_json={},
                metrics_json={},
                parameters_json={},
            )
        )
        db.commit()

        summary = get_dashboard_summary(db, user_id=dashboard_store.owner_id)

    assert summary["datasets_total"] == 1
    assert summary["runs_total"] == len(statuses)
    assert summary["runs_completed"] == 2
    assert summary["runs_failed"] == 1
    assert summary["runs_active"] == 2
    assert summary["run_status_counts"]["cancelled"] == 1
    assert summary["models_total"] == 2
    assert sum(item["kind"] == "model" for item in summary["activity"]) == 2
    assert len(summary["recent_runs"]) == 5


def test_dashboard_activity_is_recent_bounded_owner_scoped_and_uses_safe_copy(dashboard_store):
    owner_run = _add_run(dashboard_store, status="running")
    other_run = _add_run(dashboard_store, status="failed", other_owner=True)
    now = datetime.now(timezone.utc)
    with dashboard_store.factory() as db:
        own_session = db.get(DatasetSession, dashboard_store.session_id)
        own_session.created_at = now - timedelta(minutes=3)
        events = [
            RunEvent(
                run_id=owner_run,
                sequence=1,
                event_type="run.started",
                message="private exception /home/secret",
                payload={"api_key": "do-not-return"},
                created_at=now - timedelta(minutes=2),
            ),
            RunEvent(
                run_id=owner_run,
                sequence=2,
                event_type="run.failed",
                message="database credentials are private",
                payload={"source_path": "/internal/path"},
                created_at=now - timedelta(minutes=1),
            ),
            RunEvent(
                run_id=other_run,
                sequence=1,
                event_type="run.failed",
                message="other account detail",
                payload={},
                created_at=now,
            ),
        ]
        db.add_all(events)
        db.commit()

        summary = get_dashboard_summary(db, user_id=dashboard_store.owner_id, activity_limit=2)

    assert len(summary["activity"]) == 2
    assert [item["title"] for item in summary["activity"]] == [
        "Analysis failed",
        "Analysis started",
    ]
    serialized = str(summary["activity"])
    assert "private exception" not in serialized
    assert "do-not-return" not in serialized
    assert "other account detail" not in serialized
    assert all(item["detail"] == "Owner data" for item in summary["activity"])


def test_dashboard_rejects_unbounded_activity_limit(dashboard_store):
    with dashboard_store.factory() as db:
        with pytest.raises(ValueError, match="between 1 and 20"):
            get_dashboard_summary(db, user_id=dashboard_store.owner_id, activity_limit=1000)
