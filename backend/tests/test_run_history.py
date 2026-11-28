from __future__ import annotations

from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import configure_mappers, sessionmaker
from sqlalchemy.pool import StaticPool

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
                config_json={},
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
