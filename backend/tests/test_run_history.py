from __future__ import annotations

import os
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import configure_mappers, sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.api.routes import runs as run_routes
from app.db.base import Base
from app.db.models import AnalysisRun, Session as DatasetSession, User
from app.schemas.run import RunHistoryPageRead
from app.services.run_history import list_run_history


@pytest.fixture
def history_store():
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
    owner = User(email="history-owner@example.test", hashed_password="test")
    other = User(email="history-other@example.test", hashed_password="test")
    empty = User(email="history-empty@example.test", hashed_password="test")
    db.add_all([owner, other, empty])
    db.flush()
    owner_session = DatasetSession(
        user_id=owner.id,
        name="Owner climate dataset",
        source_type="upload",
        source_path="owner-only.csv",
        task_type="regression",
        target_column="temperature",
    )
    other_session = DatasetSession(
        user_id=other.id,
        name="Private dataset",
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
        empty_id=empty.id,
        session_id=owner_session.id,
        other_session_id=other_session.id,
    )
    db.close()
    try:
        yield store
    finally:
        engine.dispose()


def _add_run(
    store,
    *,
    run_id: str,
    status: str = "queued",
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
    other_owner: bool = False,
    session_id: str | None = None,
    config_json: dict | None = None,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
    current_step: str | None = None,
    user_response_json: dict | None = None,
) -> str:
    owner_id = store.other_id if other_owner else store.owner_id
    resolved_session_id = (
        session_id
        or (store.other_session_id if other_owner else store.session_id)
    )
    timestamp = created_at or datetime(2026, 1, 1, tzinfo=timezone.utc)
    with store.factory() as db:
        db.add(
            AnalysisRun(
                id=run_id,
                session_id=resolved_session_id,
                requested_by=owner_id,
                status=status,
                progress_percent=37,
                current_step=current_step,
                config_json=config_json or {},
                user_response_json=user_response_json,
                started_at=started_at,
                finished_at=finished_at,
                created_at=timestamp,
                updated_at=updated_at or timestamp,
            )
        )
        db.commit()
    return run_id


def _run_id(hex_digit: str) -> str:
    return f"{hex_digit * 8}-{hex_digit * 4}-{hex_digit * 4}-{hex_digit * 4}-{hex_digit * 12}"


def _api_history(db, owner_id: str, **overrides) -> RunHistoryPageRead:
    parameters = {
        "page": 1,
        "page_size": 25,
        "status": None,
        "date_from": None,
        "date_to": None,
        "search": None,
        "sort_by": "created_at",
        "sort_order": "desc",
    }
    parameters.update(overrides)
    return run_routes.get_run_history(db, SimpleNamespace(id=owner_id), **parameters)


def test_run_history_is_owner_scoped_and_empty_for_new_owner(history_store):
    owned_id = _add_run(history_store, run_id=_run_id("a"), status="running")
    private_id = _add_run(history_store, run_id=_run_id("b"), other_owner=True)
    with history_store.factory() as db:
        owned = _api_history(db, history_store.owner_id)
        empty = _api_history(db, history_store.empty_id)

    assert isinstance(owned, RunHistoryPageRead)
    assert [item.id for item in owned.items] == [owned_id]
    assert owned.items[0].dataset_name == "Owner climate dataset"
    assert owned.items[0].task_type == "regression"
    assert owned.items[0].target_column == "temperature"
    assert private_id not in {item.id for item in owned.items}
    assert empty.items == []
    assert empty.total == 0
    assert empty.total_pages == 0
    assert empty.has_next is False


def test_run_history_paginates_with_stable_tie_break_and_current_status(history_store):
    timestamp = datetime(2026, 2, 3, 12, tzinfo=timezone.utc)
    ids = [_run_id(value) for value in ("a", "b", "c")]
    for run_id in ids:
        _add_run(history_store, run_id=run_id, status="awaiting_approval", created_at=timestamp)

    with history_store.factory() as db:
        first = _api_history(
            db,
            history_store.owner_id,
            page=1,
            page_size=1,
            status="awaiting_approval",
        )
        second = _api_history(
            db,
            history_store.owner_id,
            page=2,
            page_size=1,
            status="awaiting_approval",
        )

    assert first.total == 3
    assert first.total_pages == 3
    assert first.has_next is True
    assert first.has_previous is False
    assert second.has_previous is True
    assert first.items[0].id > second.items[0].id
    assert first.items[0].status == "awaiting_approval"
    assert first.items[0].progress_percent == 37


def test_run_history_includes_persisted_times_safe_summary_and_rerun_eligibility(history_store):
    start = datetime(2026, 4, 3, 10, tzinfo=timezone.utc)
    finish = datetime(2026, 4, 3, 10, 12, tzinfo=timezone.utc)
    eligible_id = _add_run(
        history_store,
        run_id=_run_id("e"),
        status="partially_completed",
        config_json={"message": "Analyze the data", "mode": "simple", "analysis_options": {}, "report_mode": "standard"},
        started_at=start,
        finished_at=finish,
        current_step="generate_report",
        user_response_json={
            "outcome": "partial",
            "summary": "Analysis completed, but the report was unavailable.",
            "achievements": [],
            "results": [],
            "limitations": ["The report could not be generated."],
            "next_action": "Review the run details.",
        },
    )
    ineligible_id = _add_run(
        history_store,
        run_id=_run_id("f"),
        status="failed",
        config_json={"legacy_analysis": True, "source_path": "private.csv"},
    )

    with history_store.factory() as db:
        page = _api_history(db, history_store.owner_id, sort_by="created_at", sort_order="asc")

    eligible = next(item for item in page.items if item.id == eligible_id)
    ineligible = next(item for item in page.items if item.id == ineligible_id)
    assert eligible.started_at.replace(tzinfo=timezone.utc) == start
    assert eligible.finished_at.replace(tzinfo=timezone.utc) == finish
    assert eligible.current_step == "report"
    assert eligible.error_summary == "Analysis completed, but the report was unavailable."
    assert eligible.can_rerun is True
    assert eligible.user_response is not None
    assert eligible.user_response.outcome == "partial"
    assert eligible.user_response.results == []
    assert ineligible.can_rerun is False
    assert "private.csv" not in (ineligible.error_summary or "")


def test_run_history_disables_rerun_for_archived_session(history_store):
    run_id = _add_run(
        history_store,
        run_id=_run_id("a"),
        status="failed",
        config_json={"message": "Analyze the data", "mode": "simple", "analysis_options": {}},
    )
    with history_store.factory() as db:
        session = db.get(DatasetSession, history_store.session_id)
        session.archived_at = datetime(2026, 5, 1, tzinfo=timezone.utc)
        db.commit()
        page = _api_history(db, history_store.owner_id)

    run = next(item for item in page.items if item.id == run_id)
    assert run.can_rerun is False


def test_run_history_disables_rerun_when_session_has_an_active_run(history_store):
    terminal_id = _add_run(
        history_store,
        run_id=_run_id("b"),
        status="failed",
        config_json={"message": "Analyze the data", "mode": "simple", "analysis_options": {}},
    )
    _add_run(history_store, run_id=_run_id("c"), status="running")
    with history_store.factory() as db:
        page = _api_history(db, history_store.owner_id)

    terminal = next(item for item in page.items if item.id == terminal_id)
    assert terminal.can_rerun is False


def test_run_history_filters_by_inclusive_created_dates_search_and_sort(history_store):
    january = datetime(2026, 1, 15, 9, tzinfo=timezone.utc)
    february = datetime(2026, 2, 10, 16, tzinfo=timezone.utc)
    failed_id = _add_run(history_store, run_id=_run_id("c"), status="failed", created_at=january)
    recent_id = _add_run(
        history_store,
        run_id=_run_id("d"),
        status="succeeded",
        created_at=february,
        updated_at=february.replace(day=11),
    )
    with history_store.factory() as db:
        by_date_status = list_run_history(
            db,
            owner_id=history_store.owner_id,
            status="failed",
            date_from=date(2026, 1, 15),
            date_to=date(2026, 1, 15),
        )
        by_name = list_run_history(
            db,
            owner_id=history_store.owner_id,
            search="climate",
            sort_by="updated_at",
            sort_order="asc",
        )
        by_identifier = list_run_history(
            db,
            owner_id=history_store.owner_id,
            search=recent_id[:8],
        )

    assert [row["id"] for row in by_date_status["items"]] == [failed_id]
    assert {row["id"] for row in by_name["items"]} == {failed_id, recent_id}
    assert [row["id"] for row in by_identifier["items"]] == [recent_id]
    assert by_name["items"][0]["id"] == failed_id


@pytest.mark.parametrize(
    "overrides",
    [
        {"page": 0},
        {"page_size": 101},
        {"status": "made_up"},
        {"date_from": date(2026, 2, 2), "date_to": date(2026, 2, 1)},
        {"search": "x" * 101},
        {"sort_by": "untrusted"},
        {"sort_order": "sideways"},
    ],
)
def test_run_history_rejects_invalid_query_parameters(history_store, overrides):
    with history_store.factory() as db:
        with pytest.raises(ValueError):
            list_run_history(db, owner_id=history_store.owner_id, **overrides)


@pytest.mark.parametrize("overrides", [{"page": 0}, {"status": "made_up"}])
def test_run_history_api_returns_validation_error_for_invalid_filters(history_store, overrides):
    with history_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            _api_history(db, history_store.owner_id, **overrides)
    assert error.value.status_code == 422


def test_run_detail_returns_not_found_for_another_users_run(history_store, monkeypatch):
    private_id = _add_run(history_store, run_id=_run_id("e"), other_owner=True)
    monkeypatch.setattr(run_routes, "reconcile_run_task_state", lambda db, run_id: db.get(AnalysisRun, run_id))
    monkeypatch.setattr(run_routes.crud, "get_latest_event_sequence", lambda db, run_id: 0)

    with history_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            run_routes.get_run_status(private_id, db, SimpleNamespace(id=history_store.owner_id))

    assert error.value.status_code == 404


def test_provider_attribution_is_returned_in_run_status_and_history(history_store, monkeypatch):
    run_id = _run_id("f")
    attribution = {
        "execution_attempt_id": "attempt-private-internal-id",
        "agent_role": "pipeline_agent",
        "provider_id": "openai",
        "provider_name": "OpenAI",
        "profile_id": "profile-123",
        "profile_name": "Primary profile",
        "model_identifier": "gpt-test",
        "resolved_at": "2026-12-01T12:30:00+00:00",
        "credential": "must-not-be-returned",
    }
    _add_run(
        history_store,
        run_id=run_id,
        config_json={"_provider_attributions": [attribution]},
    )
    monkeypatch.setattr(
        run_routes,
        "reconcile_run_task_state",
        lambda db, value: db.get(AnalysisRun, value),
    )
    monkeypatch.setattr(run_routes.crud, "get_latest_event_sequence", lambda db, value: 0)

    with history_store.factory() as db:
        status = run_routes.get_run_status(run_id, db, SimpleNamespace(id=history_store.owner_id))
        history = _api_history(db, history_store.owner_id)

    assert status.provider_attributions[0].model_identifier == "gpt-test"
    assert status.provider_attributions[0].profile_name == "Primary profile"
    assert "credential" not in status.provider_attributions[0].model_dump()
    assert history.items[0].provider_attributions[0].provider_name == "OpenAI"
    assert "must-not-be-returned" not in history.model_dump_json()


def test_run_history_exposes_targetless_task_and_stable_estimator_identity(history_store):
    run_id = _run_id("a")
    _add_run(
        history_store,
        run_id=run_id,
        status="succeeded",
        config_json={
            "execution_kind": "targetless",
            "execution_configuration": {
                "operation_kind": "targetless",
                "task_type": "clustering",
                "estimator_id": "clustering.kmeans",
            },
            "targetless_result": {"result_artifact_id": "artifact-a"},
        },
    )

    with history_store.factory() as db:
        page = list_run_history(db, owner_id=history_store.owner_id, page=1, page_size=10)
    item = next(row for row in page["items"] if row["id"] == run_id)
    assert item["operation_kind"] == "targetless"
    assert item["task_type"] == "clustering"
    assert item["estimator_id"] == "clustering.kmeans"


def test_run_history_exposes_only_bounded_anomaly_summary_fields(history_store):
    run_id = _run_id("b")
    _add_run(
        history_store,
        run_id=run_id,
        status="succeeded",
        config_json={
            "execution_kind": "targetless",
            "execution_configuration": {"operation_kind": "targetless", "task_type": "anomaly_detection", "estimator_id": "anomaly_detection.isolation_forest"},
            "targetless_result": {
                "task_type": "anomaly_detection",
                "anomaly_summary": {
                    "processed_rows": 100,
                    "detected_anomaly_count": 8,
                    "inlier_count": 92,
                    "anomaly_percentage": 8.0,
                    "normal_anomalous_distribution": {"inlier": 92, "anomaly": 8, "private": "drop"},
                    "raw_score_method": "score_samples",
                    "threshold": {"available": True, "raw_threshold": -0.4, "anomaly_score_threshold": 0.4, "private_path": "drop"},
                    "private_path": "C:\\private\\data.csv",
                },
            },
        },
    )
    with history_store.factory() as db:
        page = list_run_history(db, owner_id=history_store.owner_id, page=1, page_size=10)
    item = next(row for row in page["items"] if row["id"] == run_id)
    assert item["task_type"] == "anomaly_detection"
    assert item["anomaly_summary"]["detected_anomaly_count"] == 8
    assert item["anomaly_summary"]["normal_anomalous_distribution"] == {"inlier": 92, "anomaly": 8}
    assert "private_path" not in str(item["anomaly_summary"])
