"""Focused local-database tests for run state, event history, SSE, and tasks."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from sqlalchemy import event
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, configure_mappers
from sqlalchemy.pool import StaticPool
from sse_starlette.sse import ensure_bytes

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.core.run_lifecycle import InvalidRunTransition, transition_run_status
from app.db.base import Base
from app.db import crud
from app.db.models import (
    AnalysisPlan,
    AnalysisRun,
    AIProviderProfile,
    Experiment,
    ModelVersion,
    RunEvent,
    Session as UserSession,
    User,
)
from app.services import run_service
from app.services.run_lease import ExecutionLeaseStatus


@pytest.fixture
def run_store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    user = User(email="run-owner@example.test", hashed_password="not-a-real-password")
    other_user = User(email="other-owner@example.test", hashed_password="not-a-real-password")
    db.add_all([user, other_user])
    db.flush()
    session = UserSession(
        user_id=user.id,
        name="test dataset",
        source_type="upload",
        source_path="local-test-only.csv",
    )
    other_session = UserSession(
        user_id=other_user.id,
        name="other dataset",
        source_type="upload",
        source_path="other-test-only.csv",
    )
    db.add_all([session, other_session])
    db.commit()
    store = SimpleNamespace(
        engine=engine,
        factory=factory,
        user_id=user.id,
        other_user_id=other_user.id,
        session_id=session.id,
        other_session_id=other_session.id,
    )
    db.close()
    try:
        yield store
    finally:
        engine.dispose()


def _new_run(store, *, status: str = "queued", other_owner: bool = False) -> str:
    db = store.factory()
    try:
        owner_id = store.other_user_id if other_owner else store.user_id
        session_id = store.other_session_id if other_owner else store.session_id
        run = AnalysisRun(
            session_id=session_id,
            requested_by=owner_id,
            status=status,
            config_json={},
        )
        db.add(run)
        db.commit()
        return run.id
    finally:
        db.close()


def _run_immediate_mock(coroutine):
    """Resolve mocked async worker results without creating a Windows event loop."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("The mocked Agent coroutine unexpectedly suspended")


class _FakeRunLease:
    instances = []

    def __init__(self, run_id, task_id, attempt_id):
        self.run_id = run_id
        self.task_id = task_id
        self.attempt_id = attempt_id
        self.started = False
        self.closed = False
        self.__class__.instances.append(self)

    def acquire(self):
        return True

    def start_heartbeat(self):
        self.started = True

    def renew_once(self):
        return True

    def close(self):
        self.closed = True
        return True


def _prepare_started_attempt(store, run_id: str) -> tuple[str, str]:
    task_id = str(uuid.uuid4())
    attempt_id = uuid.uuid4().hex
    with store.factory() as db:
        crud.update_run(
            db,
            run_id,
            task_id=task_id,
            config_json={"_execution_attempt_id": attempt_id},
        )
        run_service.emit_event(
            db,
            run_id,
            "run.started",
            step="started",
            progress=1,
            message="Analysis run started.",
        )
    return task_id, attempt_id


def _lease_reader(state: str, attempt_id: str | None):
    return lambda *_args: ExecutionLeaseStatus(state, attempt_id)


@pytest.fixture
def run_routes(run_store, monkeypatch):
    from app.api.routes import runs as routes

    monkeypatch.setattr(routes, "SessionLocal", run_store.factory)
    return routes


def test_run_transitions_set_timestamps_and_protect_terminal_state():
    run = SimpleNamespace(status="queued", started_at=None, finished_at=None)

    assert transition_run_status(run, "running") is True
    assert run.started_at is not None
    assert run.finished_at is None
    assert transition_run_status(run, "partially_completed") is True
    assert run.finished_at is not None

    with pytest.raises(InvalidRunTransition, match="cannot transition"):
        transition_run_status(run, "running")


def test_event_ids_order_payload_sanitization_and_cursor_pagination(run_store):
    run_id = _new_run(run_store)
    db = run_store.factory()
    try:
        first = run_service.emit_event(
            db,
            run_id,
            "step.progress",
            step="profiling",
            progress=10,
            message="Profile available.",
            payload={"rows": [{"private": "dataset row"}], "safe_count": 4},
        )
        repeated = run_service.emit_event(
            db,
            run_id,
            "step.progress",
            step="profiling",
            progress=10,
            message="Profile available.",
            payload={"rows": [{"private": "dataset row"}], "safe_count": 4},
        )
        third = run_service.emit_event(
            db,
            run_id,
            "training.started",
            step="training",
            progress=10,
            message="Training started.",
            payload={"candidate_count": 2},
        )
        all_events = crud.list_events_for_run(db, run_id)
        first_page = crud.list_event_page(db, run_id, limit=2)
        second_page = crud.list_event_page(
            db, run_id, cursor=first_page[-1].id, limit=2
        )

        assert first.id == repeated.id
        assert first.id != third.id
        assert [event.sequence for event in all_events] == [1, 2]
        assert all_events[0].payload == {"safe_count": 4}
        assert json.loads(json.dumps(all_events[0].payload)) == {"safe_count": 4}
        assert [event.id for event in first_page + second_page] == [first.id, third.id]
    finally:
        db.close()


def test_status_update_is_monotonic_and_failed_run_cannot_reopen(run_store):
    run_id = _new_run(run_store)
    db = run_store.factory()
    try:
        crud.update_run(db, run_id, status="running", progress_percent=45)
        run = crud.update_run(db, run_id, progress_percent=12)
        assert run.progress_percent == 45

        crud.update_run(db, run_id, status="failed")
        failed = crud.get_run(db, run_id)
        assert failed.finished_at is not None
        with pytest.raises(InvalidRunTransition):
            crud.update_run(db, run_id, status="running")
        db.rollback()
    finally:
        db.close()


def test_cancellation_waits_for_running_operation_and_cancels_queued_work(
    run_store, monkeypatch
):
    monkeypatch.setattr(run_service, "SessionLocal", run_store.factory)
    running_id = _new_run(run_store, status="running")
    queued_id = _new_run(run_store)
    db = run_store.factory()
    try:
        running, requested = run_service.request_cancellation(db, running_id)
        assert requested is True
        assert running.status == "cancelling"
        assert run_service.is_cancellation_requested(running_id) is True

        queued, requested = run_service.request_cancellation(db, queued_id)
        assert requested is True
        assert queued.status == "cancelled"
        assert queued.finished_at is not None
        assert crud.get_session(db, run_store.session_id).status == "cancelled"
        assert run_service.is_cancellation_requested(queued_id) is True
    finally:
        db.close()


def test_worker_claim_refreshes_stale_identity_mapped_run_state(run_store):
    run_id = _new_run(run_store)
    stale_db = run_store.factory()
    try:
        stale = crud.get_run(stale_db, run_id)
        assert stale.status == "queued"
        stale_db.commit()

        with run_store.factory() as db:
            cancelled, requested = run_service.request_cancellation(db, run_id)
            assert requested is True
            assert cancelled.status == "cancelled"

        latest, claimed = run_service.claim_run(stale_db, run_id)
        assert claimed is False
        assert latest.status == "cancelled"
    finally:
        stale_db.close()


@pytest.mark.parametrize(
    "status",
    ["queued", "running", "cancelling", "awaiting_input", "awaiting_approval"],
)
def test_every_nonterminal_state_blocks_a_duplicate_session_run(run_store, status):
    run_id = _new_run(run_store, status=status)
    with run_store.factory() as db:
        active = crud.get_active_run_for_session(
            db, run_store.session_id, run_store.user_id
        )
        assert active is not None
        assert active.id == run_id
        assert active.status == status


def test_database_lookup_failure_is_not_misreported_as_cancellation(monkeypatch):
    class BrokenDatabase:
        def get(self, *_args):
            raise RuntimeError("database unavailable")

        def close(self):
            pass

    monkeypatch.setattr(run_service, "SessionLocal", BrokenDatabase)
    with pytest.raises(RuntimeError, match="database unavailable"):
        run_service.is_cancellation_requested("run-id")


def test_sqlalchemy_mappers_configure_and_owned_relationships_are_valid(run_store):
    configure_mappers()


def test_analysis_run_and_experiment_session_ownership_constraints(run_store):
    db = run_store.factory()
    try:
        mismatched = AnalysisRun(
            session_id=run_store.other_session_id,
            requested_by=run_store.user_id,
            status="queued",
            config_json={},
        )
        db.add(mismatched)
        with pytest.raises(Exception):
            db.flush()
        db.rollback()

        run = AnalysisRun(
            session_id=run_store.session_id,
            requested_by=run_store.user_id,
            status="queued",
            config_json={},
        )
        db.add(run)
        db.flush()
        mismatched_experiment = Experiment(
            run_id=run.id,
            session_id=run_store.other_session_id,
            name="mismatched",
            config_json={},
        )
        db.add(mismatched_experiment)
        with pytest.raises(Exception):
            db.flush()
    finally:
        db.close()


def test_plan_model_and_provider_database_constraints(run_store):
    db = run_store.factory()
    try:
        run = AnalysisRun(
            session_id=run_store.session_id,
            requested_by=run_store.user_id,
            status="queued",
            config_json={},
        )
        db.add(run)
        db.flush()

        db.add(AnalysisPlan(
            run_id=run.id,
            version=1,
            plan_json={},
            confidence=1.1,
            approval_status="pending",
        ))
        with pytest.raises(Exception):
            db.flush()
        db.rollback()

        run = AnalysisRun(
            session_id=run_store.session_id,
            requested_by=run_store.user_id,
            status="queued",
            config_json={},
        )
        experiment = Experiment(
            session_id=run_store.session_id,
            name="registry",
            config_json={},
        )
        db.add(run)
        db.flush()
        experiment.run_id = run.id
        db.add(experiment)
        db.flush()
        db.add(ModelVersion(
            experiment_id=experiment.id,
            version=0,
            model_name="bad",
            artifact_uri="memory://bad",
            schema_json={},
            metrics_json={},
            parameters_json={},
            lifecycle_status="candidate",
        ))
        with pytest.raises(Exception):
            db.flush()
        db.rollback()

        db.add(AIProviderProfile(
            user_id=run_store.user_id,
            display_name="Broken credentials",
            provider_id="openai",
            model_identifier="gpt-test",
            configuration_json={},
            credential_ciphertext="ciphertext",
            credential_key_version=None,
        ))
        with pytest.raises(Exception):
            db.flush()
    finally:
        db.close()


def test_concurrent_event_emits_allocate_distinct_sequences(run_store):
    if run_store.engine.dialect.name != "postgresql":
        pytest.skip("Concurrent row-lock sequence test requires PostgreSQL")
    run_id = _new_run(run_store)
    barrier = threading.Barrier(2)
    sequences = []
    errors = []

    def emit(index):
        db = run_store.factory()
        try:
            barrier.wait(timeout=5)
            event = run_service.emit_event(
                db,
                run_id,
                "step.progress",
                step=f"step-{index}",
                progress=index,
                message=f"Progress {index}",
                payload={"index": index},
            )
            sequences.append(event.sequence)
        except Exception as exc:
            errors.append(exc)
        finally:
            db.close()

    threads = [
        threading.Thread(target=emit, args=(1,)),
        threading.Thread(target=emit, args=(2,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert sorted(sequences) == [1, 2]


def test_duplicate_worker_delivery_does_not_start_a_second_agent(run_store, monkeypatch):
    from app.tasks import agent_tasks

    monkeypatch.setattr(agent_tasks, "SessionLocal", run_store.factory)
    run_id = _new_run(run_store)
    db = run_store.factory()
    try:
        claimed_run, claimed = run_service.claim_run(db, run_id)
        assert claimed is True
        assert claimed_run.status == "running"
    finally:
        db.close()

    agent = Mock()

    async def should_not_start(*_args, **_kwargs):
        agent()
        return {"status": "completed"}

    monkeypatch.setattr(agent_tasks, "run_agent", should_not_start)
    result = agent_tasks.run_agent_task.run(
        run_id, run_store.session_id, "Analyze the dataset."
    )

    assert result["status"] == "already_running"
    agent.assert_not_called()


def test_retry_reuses_run_replaces_attempt_token_and_rejects_stale_delivery(run_store):
    run_id = _new_run(run_store)
    task_id = str(uuid.uuid4())
    with run_store.factory() as db:
        crud.update_run(db, run_id, task_id=task_id)
        first, claimed = run_service.claim_run(
            db, run_id, execution_attempt_id="attempt-first"
        )
        assert claimed is True
        assert first.status == "running"

        retry_number = run_service.schedule_run_retry(
            db,
            run_id,
            task_id,
            "attempt-first",
            max_retries=2,
        )
        assert retry_number == 1
        queued = crud.get_run(db, run_id)
        assert queued.id == run_id
        assert queued.task_id == task_id
        assert queued.status == "queued"

        second, claimed = run_service.claim_run(
            db, run_id, execution_attempt_id="attempt-second"
        )
        assert claimed is True
        duplicate, claimed = run_service.claim_run(
            db, run_id, execution_attempt_id="attempt-duplicate"
        )
        assert claimed is False
        assert duplicate.config_json["_execution_attempt_id"] == "attempt-second"

        assert run_service.schedule_run_retry(
            db,
            run_id,
            task_id,
            "attempt-first",
            max_retries=2,
        ) is None
        assert run_service.schedule_run_retry(
            db,
            run_id,
            task_id,
            "attempt-second",
            max_retries=1,
        ) is None
        events = crud.list_events_for_run(db, run_id)
        assert [event.event_type for event in events] == [
            "run.started", "run.queued", "run.started",
        ]
        assert events[1].step == "retry"


def test_queued_retry_endpoint_dispatches_same_run_and_requires_missing_lease(
    run_store, run_routes, monkeypatch
):
    from app.services.run_lease import ExecutionLeaseStatus

    run_id = _new_run(run_store)
    task_id = str(uuid.uuid4())
    with run_store.factory() as db:
        crud.update_run(
            db,
            run_id,
            task_id=task_id,
            config_json={
                "message": "analyze this dataset",
                "mode": "simple",
                "analysis_options": {},
            },
        )

    dispatch = Mock()
    monkeypatch.setattr(run_routes.run_agent_task, "apply_async", dispatch)
    monkeypatch.setattr(
        run_routes,
        "inspect_execution_lease",
        lambda *_args: ExecutionLeaseStatus("missing"),
    )

    with run_store.factory() as db:
        result = run_routes.retry_queued_run_dispatch(
            run_id, db, SimpleNamespace(id=run_store.user_id)
        )
        assert result == {
            "run_id": run_id,
            "status": "queued",
            "dispatch_retry": 1,
        }
        stored = crud.get_run(db, run_id)
        assert stored.id == run_id
        assert stored.status == "queued"
        assert stored.task_id == task_id
        assert stored.config_json["_dispatch_retry_count"] == 1

    dispatch.assert_called_once_with(
        args=[run_id, run_store.session_id, "analyze this dataset", "simple", {}],
        task_id=task_id,
    )

    monkeypatch.setattr(
        run_routes,
        "inspect_execution_lease",
        lambda *_args: ExecutionLeaseStatus("active", "attempt-live"),
    )
    with run_store.factory() as db:
        with pytest.raises(HTTPException) as error:
            run_routes.retry_queued_run_dispatch(
                run_id, db, SimpleNamespace(id=run_store.user_id)
            )
        assert error.value.status_code == 409
    dispatch.assert_called_once()


def test_agent_celery_retry_signal_is_not_persisted_as_run_failure(run_store, monkeypatch):
    from celery.exceptions import Retry

    from app.tasks import agent_tasks

    monkeypatch.setattr(agent_tasks, "SessionLocal", run_store.factory)
    monkeypatch.setattr(agent_tasks, "RunExecutionLease", _FakeRunLease)
    monkeypatch.setattr(agent_tasks.asyncio, "run", _run_immediate_mock)
    monkeypatch.setattr(agent_tasks, "resolve_assigned_provider", lambda *_args, **_kwargs: object())
    run_id = _new_run(run_store)
    with run_store.factory() as db:
        crud.update_run(db, run_id, task_id=run_id)

    async def request_retry(*_args, **_kwargs):
        raise Retry()

    monkeypatch.setattr(agent_tasks, "run_agent", request_retry)
    _FakeRunLease.instances.clear()
    with pytest.raises(Retry):
        agent_tasks.run_agent_task.run(
            run_id,
            run_store.session_id,
            "analyze this dataset",
        )

    assert _FakeRunLease.instances[0].closed is True
    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        assert run.status == "running"
        assert not any(
            event.event_type == "run.failed"
            for event in crud.list_events_for_run(db, run_id)
        )


def test_legacy_transient_timeout_schedules_celery_retry_without_failing_run(
    run_store, monkeypatch
):
    from celery.exceptions import Retry

    from app.core.data_loader import DataSourceTimeout
    from app.tasks import analyze

    monkeypatch.setattr(analyze, "SessionLocal", run_store.factory)
    monkeypatch.setattr(analyze, "RunExecutionLease", _FakeRunLease)
    monkeypatch.setattr(analyze.analyze_dataset, "update_state", Mock())
    task_id = str(uuid.uuid4())
    run_id = _new_run(run_store)
    with run_store.factory() as db:
        crud.update_run(
            db,
            run_id,
            task_id=task_id,
            config_json={"legacy_analysis": True},
        )

    _FakeRunLease.instances.clear()
    monkeypatch.setattr(
        analyze,
        "load_from_url",
        lambda _source: (_ for _ in ()).throw(DataSourceTimeout("temporary timeout")),
    )
    retry_call = Mock(side_effect=Retry())
    monkeypatch.setattr(analyze.analyze_dataset, "retry", retry_call)

    analyze.analyze_dataset.push_request(id=task_id, retries=0)
    try:
        with pytest.raises(Retry):
            analyze.analyze_dataset.run("url", "https://example.test/data.csv")
    finally:
        analyze.analyze_dataset.pop_request()

    retry_call.assert_called_once()
    assert retry_call.call_args.kwargs["countdown"] == 1
    assert retry_call.call_args.kwargs["max_retries"] == 2
    assert _FakeRunLease.instances[0].closed is True

    with run_store.factory() as db:
        queued = crud.get_run(db, run_id)
        assert queued.status == "queued"
        assert queued.task_id == task_id
        first_attempt = queued.config_json["_execution_attempt_id"]
        assert queued.config_json["_execution_retry_count"] == 1
        assert not any(
            event.event_type == "run.failed"
            for event in crud.list_events_for_run(db, run_id)
        )

    second_claim = analyze._claim_legacy_analysis(task_id)
    assert second_claim is not None
    assert second_claim[2] == run_id
    with run_store.factory() as db:
        current = crud.get_run(db, run_id)
        assert current.config_json["_execution_attempt_id"] != first_attempt
    assert analyze._claim_legacy_analysis(task_id) is None
    second_claim[3].close()


def test_history_api_paginates_and_hides_other_users_runs(run_store, run_routes):
    run_id = _new_run(run_store, status="running")
    other_run_id = _new_run(run_store, status="running", other_owner=True)
    db = run_store.factory()
    try:
        for index in range(5):
            run_service.emit_event(
                db,
                run_id,
                "step.completed",
                step=f"step-{index}",
                progress=index,
                message=f"Completed step {index}.",
                payload={"index": index},
            )
    finally:
        db.close()

    pages = []
    cursor = None
    for _ in range(4):
        db = run_store.factory()
        try:
            page = run_routes.get_run_event_history(
                run_id,
                db,
                SimpleNamespace(id=run_store.user_id),
                limit=2,
                cursor=cursor,
            )
        finally:
            db.close()
        pages.extend(page["items"])
        if not page["has_more"]:
            break
        cursor = page["next_cursor"]
    else:
        pytest.fail("Event history pagination did not reach its final page")

    assert [item["sequence"] for item in pages] == [1, 2, 3, 4, 5]
    assert len({item["id"] for item in pages}) == 5
    db = run_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            run_routes.get_run_event_history(
                other_run_id,
                db,
                SimpleNamespace(id=run_store.user_id),
            )
        assert error.value.status_code == 404
    finally:
        db.close()


def test_sse_formats_events_and_replays_after_last_event_id(run_store, run_routes):
    run_id = _new_run(run_store, status="running")
    db = run_store.factory()
    try:
        events = [
            run_service.emit_event(
                db,
                run_id,
                "step.completed",
                step=f"step-{index}",
                progress=index,
                message=f"Event {index}.",
                payload={"index": index},
            )
            for index in range(3)
        ]
        run_service.emit_event(
            db,
            run_id,
            "run.succeeded",
            step="finished",
            progress=100,
            message="Run completed.",
        )
    finally:
        db.close()

    async def not_disconnected():
        return False

    request = SimpleNamespace(is_disconnected=not_disconnected)

    async def collect_sse(last_event_id=None):
        db = run_store.factory()
        try:
            response = await run_routes.stream_run_events(
                run_id,
                request,
                db,
                SimpleNamespace(id=run_store.user_id),
                last_event_id=last_event_id,
            )
            assert response.ping_interval == 15
            chunks = []
            async for chunk in response.body_iterator:
                chunks.append(ensure_bytes(chunk, response.sep).decode())
            return "".join(chunks)
        finally:
            db.close()

    initial = asyncio.run(asyncio.wait_for(collect_sse(), timeout=5))
    assert f"id: {events[0].id}" in initial
    assert "event: step.completed" in initial
    assert '"sequence":1' in initial
    assert f"id: {events[2].id}" in initial

    replay = asyncio.run(asyncio.wait_for(collect_sse(events[0].id), timeout=5))
    assert events[0].id not in replay
    assert f"id: {events[1].id}" in replay
    assert f"id: {events[2].id}" in replay

    db = run_store.factory()
    try:
        with pytest.raises(HTTPException) as error:
            asyncio.run(
                run_routes.stream_run_events(
                    run_id,
                    request,
                    db,
                    SimpleNamespace(id=run_store.user_id),
                    last_event_id="not-a-uuid",
                )
            )
        assert error.value.status_code == 400
    finally:
        db.close()


def test_sse_reads_later_events_and_rejects_cross_run_cursor(run_store, run_routes):
    run_id = _new_run(run_store, status="running")
    other_run_id = _new_run(run_store, status="running", other_owner=True)
    db = run_store.factory()
    try:
        first = run_service.emit_event(
            db, run_id, "step.started", step="profiling", message="Started."
        )
        initial, _ = run_routes._read_stream_batch(run_id, None)
        late = run_service.emit_event(
            db, run_id, "step.completed", step="profiling", message="Complete."
        )
        tail, _ = run_routes._read_stream_batch(run_id, first.id)
        foreign = run_service.emit_event(
            db,
            other_run_id,
            "step.started",
            step="other",
            message="Other run.",
        )

        assert [item["id"] for item in initial] == [first.id]
        assert [item["id"] for item in tail] == [late.id]
        with pytest.raises(HTTPException) as error:
            asyncio.run(
                run_routes.stream_run_events(
                    run_id,
                    SimpleNamespace(is_disconnected=lambda: None),
                    db,
                    SimpleNamespace(id=run_store.user_id),
                    last_event_id=foreign.id,
                )
            )
        assert error.value.status_code == 400
    finally:
        db.close()


def test_sse_closes_request_session_and_stops_after_disconnect(run_store, run_routes):
    run_id = _new_run(run_store, status="running")
    db = run_store.factory()
    original_close = db.close
    db.close = Mock(side_effect=original_close)

    async def disconnected():
        return True

    response = asyncio.run(
        run_routes.stream_run_events(
            run_id,
            SimpleNamespace(is_disconnected=disconnected),
            db,
            SimpleNamespace(id=run_store.user_id),
            last_event_id=None,
        )
    )

    async def consume():
        return [chunk async for chunk in response.body_iterator]

    try:
        assert response.ping_interval == 15
        assert db.close.call_count == 1
        assert asyncio.run(consume()) == []
    finally:
        db.close()


def test_cancel_endpoint_records_request_for_owned_run(run_store, run_routes):
    run_id = _new_run(run_store, status="running")
    db = run_store.factory()
    try:
        response = run_routes.cancel_run(
            run_id,
            db,
            SimpleNamespace(id=run_store.user_id),
        )
        assert response["status"] == "cancelling"
        assert response["event_sequence"] == 1
        assert response["cancellation_requested"] is True
    finally:
        db.close()


def test_worker_success_partial_report_failure_and_unexpected_failure(
    run_store, monkeypatch
):
    from app.tasks import agent_tasks

    _FakeRunLease.instances.clear()
    monkeypatch.setattr(agent_tasks.asyncio, "run", _run_immediate_mock)
    monkeypatch.setattr(agent_tasks, "RunExecutionLease", _FakeRunLease)
    monkeypatch.setattr(
        agent_tasks,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: SimpleNamespace(provider_id="test"),
    )

    monkeypatch.setattr(agent_tasks, "SessionLocal", run_store.factory)
    run_id = _new_run(run_store)

    async def completed_with_report_failure(*_args, **_kwargs):
        return {
            "status": "completed",
            "analysis_status": "success",
            "report_status": "failed",
            "content": "Analysis is available.",
            "tool_results": [],
        }

    monkeypatch.setattr(agent_tasks, "run_agent", completed_with_report_failure)
    result = agent_tasks.run_agent_task.run(
        run_id, run_store.session_id, "Analyze the dataset."
    )
    db = run_store.factory()
    try:
        assert result["analysis_status"] == "success"
        completed_run = crud.get_run(db, run_id)
        assert completed_run.status == "succeeded"
        assert completed_run.config_json["_execution_attempt_id"] == _FakeRunLease.instances[-1].attempt_id
        assert [event.event_type for event in crud.list_events_for_run(db, run_id)][-1] == "run.succeeded"
    finally:
        db.close()

    partial_id = _new_run(run_store)

    async def partial(*_args, **_kwargs):
        return {"status": "partial_success", "analysis_status": "partial", "tool_results": []}

    monkeypatch.setattr(agent_tasks, "run_agent", partial)
    agent_tasks.run_agent_task.run(partial_id, run_store.session_id, "Analyze")
    db = run_store.factory()
    try:
        assert crud.get_run(db, partial_id).status == "partially_completed"
    finally:
        db.close()

    failed_id = _new_run(run_store)

    async def fail(*_args, **_kwargs):
        raise RuntimeError("private backend detail")

    monkeypatch.setattr(agent_tasks, "run_agent", fail)
    with pytest.raises(RuntimeError, match="private backend detail"):
        agent_tasks.run_agent_task.run(failed_id, run_store.session_id, "Analyze")
    db = run_store.factory()
    try:
        failed = crud.get_run(db, failed_id)
        failure_events = [
            event for event in crud.list_events_for_run(db, failed_id)
            if event.event_type == "run.failed"
        ]
        assert failed.status == "failed"
        assert failed.finished_at is not None
        assert len(failure_events) == 1
        assert "private backend detail" not in (failure_events[0].message or "")
        assert failure_events[0].payload == {"error_code": "agent_task_failed"}
    finally:
        db.close()
    assert len({lease.attempt_id for lease in _FakeRunLease.instances}) == 3
    assert all(lease.started and lease.closed for lease in _FakeRunLease.instances)


def _age_run(store, run_id: str) -> None:
    db = store.factory()
    try:
        run = crud.get_run(db, run_id)
        run.updated_at = datetime(2020, 1, 1, tzinfo=timezone.utc)
        db.commit()
    finally:
        db.close()


def test_duplicate_lifecycle_event_after_progress_is_idempotent_and_terminal_blocks_stale_progress(run_store):
    run_id = _new_run(run_store)
    db = run_store.factory()
    try:
        started = run_service.emit_event(
            db, run_id, "run.started", step="started", progress=1,
            message="Analysis run started.",
        )
        run_service.emit_event(
            db, run_id, "step.progress", step="training", progress=30,
            message="Training started.", payload={"candidate_count": 2},
        )
        repeated = run_service.emit_event(
            db, run_id, "run.started", step="started", progress=1,
            message="Analysis run started.",
        )
        completed = run_service.emit_event(
            db, run_id, "run.succeeded", step="finished", progress=100,
            message="Run completed.",
        )
        assert repeated.id == started.id
        assert completed.sequence == 3
        with pytest.raises(InvalidRunTransition, match="terminal"):
            run_service.emit_event(
                db, run_id, "step.progress", step="training", progress=40,
                message="Late worker update.",
            )
        assert [event.sequence for event in crud.list_events_for_run(db, run_id)] == [1, 2, 3]
    finally:
        db.close()


def test_stale_run_recovers_only_from_definitive_celery_outcomes(run_store):
    run_id = _new_run(run_store)
    task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)

    db = run_store.factory()
    try:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="FAILURE",
            task_result=RuntimeError("raw worker traceback must not be persisted"),
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader("finished", attempt_id),
        )
        assert recovered.status == "failed"
        assert recovered.finished_at is not None
        assert recovered.error_code == "celery_task_failed"
        failure_events = [
            event for event in crud.list_events_for_run(db, run_id)
            if event.event_type == "run.failed"
        ]
        assert len(failure_events) == 1
        assert failure_events[0].payload == {"error_code": "celery_task_failed"}
        assert "traceback" not in str(failure_events[0].payload)
        session = crud.get_session(db, run_store.session_id)
        assert session.status == "failed"
    finally:
        db.close()


def test_queued_preclaim_failure_remains_available_for_bounded_dispatch_retry(run_store):
    run_id = _new_run(run_store)
    task_id = str(uuid.uuid4())
    with run_store.factory() as db:
        crud.update_run(db, run_id, task_id=task_id)
    _age_run(run_store, run_id)

    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="FAILURE",
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader("missing", None),
        )
        assert recovered.status == "queued"
        assert recovered.finished_at is None
        assert not any(
            event.event_type == "run.failed"
            for event in crud.list_events_for_run(db, run_id)
        )


def test_expired_started_lease_is_recovered_only_after_grace(run_store):
    run_id = _new_run(run_store)
    _task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)

    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="STARTED",
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader("expired", attempt_id),
        )
        assert recovered.status == "failed"
        assert recovered.error_code == "worker_lease_expired"
        assert [event.event_type for event in crud.list_events_for_run(db, run_id)][-1] == "run.failed"


def test_stale_already_running_celery_result_uses_expired_attempt_lease(run_store):
    run_id = _new_run(run_store)
    _task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)
    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="SUCCESS",
            task_result={"status": "already_running"},
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader("expired", attempt_id),
        )
        assert recovered.status == "failed"
        assert recovered.error_code == "worker_lease_expired"


def test_expired_lease_does_not_bypass_recovery_grace(run_store):
    run_id = _new_run(run_store)
    _task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        now = run.updated_at + timedelta(seconds=29)
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="STARTED",
            now=now,
            minimum_age_seconds=30,
            lease_reader=_lease_reader("expired", attempt_id),
        )
        assert recovered.status == "running"


def test_revoked_queued_task_without_execution_lease_is_cancelled(run_store):
    run_id = _new_run(run_store)
    with run_store.factory() as db:
        crud.update_run(db, run_id, task_id=str(uuid.uuid4()))
    _age_run(run_store, run_id)

    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="REVOKED",
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader("missing", None),
        )
        assert recovered.status == "cancelled"


@pytest.mark.parametrize("lease_state", ["unknown", "missing"])
def test_unknown_or_missing_started_lease_never_fails_run(run_store, lease_state):
    run_id = _new_run(run_store)
    _task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)
    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="STARTED",
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader(lease_state, attempt_id),
        )
        assert recovered.status == "running"
        assert not [
            event for event in crud.list_events_for_run(db, run_id)
            if event.event_type == "run.failed"
        ]


def test_redis_unavailable_during_recovery_leaves_run_unchanged(run_store):
    run_id = _new_run(run_store)
    _task_id, _attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)

    def unavailable(*_args):
        raise ConnectionError("Redis is unavailable")

    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="STARTED",
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=unavailable,
        )
        assert recovered.status == "running"
        assert recovered.finished_at is None


def test_worker_completion_wins_race_with_expired_lease_recovery(run_store):
    run_id = _new_run(run_store)
    _task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)
    with run_store.factory() as db:
        def lease_expired_after_worker_completion(*_args):
            run_service.emit_event(
                db,
                run_id,
                "run.succeeded",
                step="finished",
                progress=100,
                message="Run completed.",
            )
            return ExecutionLeaseStatus("expired", attempt_id)

        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state="STARTED",
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=lease_expired_after_worker_completion,
        )
        assert recovered.status == "succeeded"
        assert len([
            event for event in crud.list_events_for_run(db, run_id)
            if event.event_type == "run.succeeded"
        ]) == 1


@pytest.mark.parametrize("task_state", ["PENDING", "RECEIVED", "STARTED", "RETRY"])
def test_stale_but_active_or_recoverable_celery_states_are_not_failed(run_store, task_state):
    run_id = _new_run(run_store)
    _task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)

    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state=task_state,
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader("active", attempt_id),
        )
        assert recovered.status == "running"
        assert recovered.finished_at is None
        assert not [
            event for event in crud.list_events_for_run(db, run_id)
            if event.event_type in {"run.failed", "run.cancelled"}
        ]


def test_stale_undispatched_run_is_failed_and_evented(run_store):
    run_id = _new_run(run_store)
    _age_run(run_store, run_id)
    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
        )
        assert recovered.status == "failed"
        assert recovered.error_code == "task_dispatch_missing"
        assert [event.event_type for event in crud.list_events_for_run(db, run_id)] == ["run.failed"]


@pytest.mark.parametrize(
    ("task_state", "task_result", "expected_status", "expected_session_status"),
    [
        ("SUCCESS", {"status": "completed"}, "succeeded", "completed"),
        ("SUCCESS", {"status": "partial_success"}, "partially_completed", "completed"),
        ("REVOKED", None, "cancelled", "cancelled"),
    ],
)
def test_stale_run_recovers_backend_confirmed_success_or_revocation(
    run_store, task_state, task_result, expected_status, expected_session_status
):
    run_id = _new_run(run_store)
    _task_id, attempt_id = _prepare_started_attempt(run_store, run_id)
    _age_run(run_store, run_id)

    with run_store.factory() as db:
        recovered = run_service.reconcile_run_task_state(
            db,
            run_id,
            task_state=task_state,
            task_result=task_result,
            now=datetime.now(timezone.utc),
            minimum_age_seconds=1,
            lease_reader=_lease_reader("finished", attempt_id),
        )
        assert recovered.status == expected_status
        assert recovered.finished_at is not None
        assert crud.get_session(db, run_store.session_id).status == expected_session_status


def test_legacy_celery_progress_and_finish_share_the_run_lifecycle(run_store, monkeypatch):
    from app.tasks import analyze

    monkeypatch.setattr(analyze, "SessionLocal", run_store.factory)
    monkeypatch.setattr(analyze, "RunExecutionLease", _FakeRunLease)
    task_id = str(uuid.uuid4())
    run_id = _new_run(run_store)
    with run_store.factory() as db:
        crud.update_run(db, run_id, task_id=task_id)

    _FakeRunLease.instances.clear()
    claim = analyze._claim_legacy_analysis(task_id, "legacy-attempt-1")
    assert claim is not None
    assert claim[:3] == (run_store.session_id, run_store.user_id, run_id)
    assert claim[3].started is True
    assert analyze._claim_legacy_analysis(task_id) is None
    analyze._update_legacy_progress(task_id, "training", 55)
    analyze._finish_legacy_analysis(
        task_id,
        status="succeeded",
        target_column="target",
        task_type="classification",
    )

    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        events = crud.list_events_for_run(db, run_id)
        session = crud.get_session(db, run_store.session_id)
        assert run.status == "succeeded"
        assert run.config_json["_execution_attempt_id"] == "legacy-attempt-1"
        assert run.started_at is not None
        assert run.finished_at is not None
        assert [event.event_type for event in events] == [
            "run.started", "step.progress", "run.succeeded",
        ]
        assert [event.sequence for event in events] == [1, 2, 3]
        assert session.status == "completed"
    claim[3].close()
    assert claim[3].closed is True


def _legacy_task_context(run_store, monkeypatch, tmp_path):
    from app.tasks import analyze

    task_id = str(uuid.uuid4())
    run_id = _new_run(run_store)
    with run_store.factory() as db:
        crud.update_run(db, run_id, task_id=task_id)

    frame = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0, 4.0],
        "target": ["a", "b", "a", "b"],
    })
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    model_dir.mkdir()
    report_dir.mkdir()
    monkeypatch.setattr(analyze, "SessionLocal", run_store.factory)
    monkeypatch.setattr(run_service, "SessionLocal", run_store.factory)
    monkeypatch.setattr(analyze, "RunExecutionLease", _FakeRunLease)
    monkeypatch.setattr(analyze, "load_from_path", lambda _source: frame)
    monkeypatch.setattr(analyze, "persist_legacy_analysis_dataset", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(analyze.settings, "MODEL_DIR", model_dir)
    monkeypatch.setattr(analyze.settings, "REPORT_DIR", report_dir)
    monkeypatch.setattr(analyze.analyze_dataset, "update_state", Mock())
    return analyze, task_id, run_id, frame, model_dir, report_dir


def _request_legacy_cancellation(run_store, run_id):
    with run_store.factory() as db:
        run, requested = run_service.request_cancellation(db, run_id)
        assert requested is True
        assert run.status == "cancelling"


def _run_legacy_task(analyze, task_id):
    analyze.analyze_dataset.push_request(id=task_id)
    try:
        return analyze.analyze_dataset.run("upload", "dataset.csv", "target")
    finally:
        analyze.analyze_dataset.pop_request()


def _fake_legacy_training():
    return {
        "task_type": "classification",
        "best_model": "trained-pipeline",
        "best_model_name": "DecisionTree",
        "comparison_chart": "model-comparison-chart",
        "target_encoder": None,
        "preprocessing_operations": [],
        "memory_summary": {},
    }


def test_legacy_cancellation_during_training_stops_pipeline_and_finishes_cancelled(
    run_store, monkeypatch, tmp_path
):
    from app.workflows.tabular_workflow import TabularWorkflow
    from app.core.trainer import TrainingCancelled

    analyze, task_id, run_id, _frame, model_dir, _report_dir = _legacy_task_context(
        run_store, monkeypatch, tmp_path
    )
    eda = Mock()
    report = Mock()
    artifact_registration = Mock()
    monkeypatch.setattr(TabularWorkflow, "run_eda", eda)
    monkeypatch.setattr(analyze, "generate_report_safely", report)
    monkeypatch.setattr(analyze, "_record_legacy_artifact", artifact_registration)
    captured = {}

    def cancel_during_training(*_args, cancel_check=None, **_kwargs):
        captured["callback"] = cancel_check
        _request_legacy_cancellation(run_store, run_id)
        assert cancel_check()
        raise TrainingCancelled("cancelled during training")

    monkeypatch.setattr(analyze, "train_and_evaluate", cancel_during_training)

    result = _run_legacy_task(analyze, task_id)

    assert result["status"] == "cancelled"
    assert callable(captured["callback"])
    eda.assert_not_called()
    report.assert_not_called()
    artifact_registration.assert_not_called()
    assert list(model_dir.iterdir()) == []
    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        events = crud.list_events_for_run(db, run_id)
        assert run.status == "cancelled"
        assert "run.succeeded" not in [item.event_type for item in events]
        assert events[-1].event_type == "run.cancelled"


def test_legacy_cancellation_after_training_prevents_model_and_report_persistence(
    run_store, monkeypatch, tmp_path
):
    from app.workflows.tabular_workflow import TabularWorkflow

    analyze, task_id, run_id, _frame, model_dir, _report_dir = _legacy_task_context(
        run_store, monkeypatch, tmp_path
    )
    eda = Mock()
    report = Mock()
    artifact_registration = Mock()
    monkeypatch.setattr(TabularWorkflow, "run_eda", eda)
    monkeypatch.setattr(analyze, "generate_report_safely", report)
    monkeypatch.setattr(analyze, "_record_legacy_artifact", artifact_registration)

    training_result = _fake_legacy_training()
    captured = {}

    def fake_train(*_args, cancel_check=None, **_kwargs):
        assert callable(cancel_check)
        captured["training_result"] = training_result
        return training_result

    cancellation_checks = 0

    def cancel_after_training(_run_id):
        nonlocal cancellation_checks
        cancellation_checks += 1
        if cancellation_checks == 2:
            _request_legacy_cancellation(run_store, run_id)
            return True
        return False

    monkeypatch.setattr(analyze, "train_and_evaluate", fake_train)
    monkeypatch.setattr(analyze, "is_cancellation_requested", cancel_after_training)

    result = _run_legacy_task(analyze, task_id)

    assert result["status"] == "cancelled"
    assert cancellation_checks == 2
    assert captured["training_result"] is training_result
    eda.assert_not_called()
    report.assert_not_called()
    artifact_registration.assert_not_called()
    assert list(model_dir.iterdir()) == []
    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        events = crud.list_events_for_run(db, run_id)
        assert run.status == "cancelled"
        assert "run.succeeded" not in [item.event_type for item in events]
        assert events[-1].event_type == "run.cancelled"


def test_legacy_normal_completion_still_registers_model_and_succeeds(
    run_store, monkeypatch, tmp_path
):
    from app.workflows.tabular_workflow import TabularWorkflow

    analyze, task_id, run_id, _frame, model_dir, _report_dir = _legacy_task_context(
        run_store, monkeypatch, tmp_path
    )
    eda = Mock(return_value={
        "summary": {},
        "figures": {"model_comparison": "eda-chart"},
    })
    report = Mock(return_value={"status": "failed", "pdf_path": None, "html_path": None})
    monkeypatch.setattr(TabularWorkflow, "run_eda", eda)
    monkeypatch.setattr(analyze, "generate_report_safely", report)
    monkeypatch.setattr(analyze, "train_and_evaluate", lambda *_args, **_kwargs: _fake_legacy_training())

    result = _run_legacy_task(analyze, task_id)

    assert result["status"] == "success"
    eda.assert_called_once()
    report.assert_called_once()
    model_path = model_dir / f"{task_id}.pkl"
    assert model_path.is_file()
    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        artifacts = crud.list_artifacts(db, run_store.session_id)
        events = crud.list_events_for_run(db, run_id)
        assert run.status == "succeeded"
        assert any(item.artifact_type == "model" and item.file_path == str(model_path) for item in artifacts)
        assert events[-1].event_type == "run.succeeded"


def test_legacy_cancellation_before_report_removes_registered_model_artifact(
    run_store, monkeypatch, tmp_path
):
    from app.workflows.tabular_workflow import TabularWorkflow

    analyze, task_id, run_id, _frame, model_dir, _report_dir = _legacy_task_context(
        run_store, monkeypatch, tmp_path
    )
    eda = Mock(return_value={
        "summary": {},
        "figures": {"model_comparison": "eda-chart"},
    })
    report = Mock()
    monkeypatch.setattr(TabularWorkflow, "run_eda", eda)
    monkeypatch.setattr(analyze, "generate_report_safely", report)
    monkeypatch.setattr(
        analyze,
        "train_and_evaluate",
        lambda *_args, **_kwargs: _fake_legacy_training(),
    )

    checks = 0

    def cancel_before_report(_run_id):
        nonlocal checks
        checks += 1
        if checks == 6:
            _request_legacy_cancellation(run_store, run_id)
            return True
        return False

    monkeypatch.setattr(analyze, "is_cancellation_requested", cancel_before_report)

    result = _run_legacy_task(analyze, task_id)

    assert result["status"] == "cancelled"
    eda.assert_called_once()
    report.assert_not_called()
    assert list(model_dir.iterdir()) == []
    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        artifacts = crud.list_artifacts(db, run_store.session_id)
        events = crud.list_events_for_run(db, run_id)
        assert run.status == "cancelled"
        assert not any(item.artifact_type == "model" for item in artifacts)
        assert "run.succeeded" not in [item.event_type for item in events]
        assert events[-1].event_type == "run.cancelled"


def test_legacy_finish_cannot_succeed_after_cancellation_is_accepted(
    run_store, monkeypatch
):
    from app.tasks import analyze

    monkeypatch.setattr(analyze, "SessionLocal", run_store.factory)
    task_id = str(uuid.uuid4())
    run_id = _new_run(run_store, status="running")
    with run_store.factory() as db:
        crud.update_run(db, run_id, task_id=task_id)
        run_service.request_cancellation(db, run_id)

    final_status = analyze._finish_legacy_analysis(task_id, status="succeeded")

    with run_store.factory() as db:
        run = crud.get_run(db, run_id)
        events = crud.list_events_for_run(db, run_id)
        assert final_status == "cancelled"
        assert run.status == "cancelled"
        assert "run.succeeded" not in [item.event_type for item in events]
        assert events[-1].event_type == "run.cancelled"


def test_legacy_eda_runs_after_training_with_resolved_task_type(
    monkeypatch, tmp_path
):
    from app.tasks import analyze
    from app.workflows.tabular_workflow import TabularWorkflow

    owner_id = "legacy-owner"
    session_id = "legacy-session"
    run_id = "legacy-run"
    task_id = str(uuid.uuid4())
    frame = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0, 4.0],
        "target": ["a", "b", "a", "b"],
    })
    session = SimpleNamespace(
        user_id=owner_id,
        target_column=None,
        task_type=None,
    )
    events = []
    captured_report = {}
    target_detection_calls = []
    eda_result = {"summary": {}, "figures": {"target": "target-chart"}}
    model_dir = tmp_path / "models"

    class FakeDB:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def commit(self):
            pass

    class FakeLease:
        def renew_once(self):
            return True

        def close(self):
            pass

    def fake_train(*_args, **_kwargs):
        events.append("training")
        return {
            "task_type": "classification",
            "best_model": "trained-pipeline",
            "best_model_name": "DecisionTree",
            "comparison_chart": "model-comparison-chart",
            "target_encoder": None,
            "preprocessing_operations": [],
            "memory_summary": {},
        }

    def fake_run_eda(_workflow, received_frame, target=None, task_type=None):
        events.append("eda")
        captured_report["eda_call"] = (received_frame, target, task_type)
        return eda_result

    def fake_detect_target(_workflow, received_frame, explicit_target=None):
        target_detection_calls.append((received_frame, explicit_target))
        return {"status": "selected", "selected": explicit_target}

    def fake_report(**kwargs):
        captured_report.update(kwargs)
        return {"status": "failed", "pdf_path": None, "html_path": None}

    monkeypatch.setattr(
        analyze,
        "_claim_legacy_analysis",
        lambda *_args: (session_id, owner_id, run_id, FakeLease()),
    )
    monkeypatch.setattr(analyze, "SessionLocal", FakeDB)
    monkeypatch.setattr(analyze, "load_from_path", lambda _source: frame)
    monkeypatch.setattr(analyze, "persist_legacy_analysis_dataset", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(analyze.crud, "get_session", lambda *_args: session)
    monkeypatch.setattr(analyze, "_update_legacy_progress", lambda *_args: None)
    monkeypatch.setattr(analyze, "is_cancellation_requested", lambda *_args: False)
    monkeypatch.setattr(analyze, "_finish_legacy_analysis", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(analyze, "_record_legacy_artifact", lambda *_args: None)
    monkeypatch.setattr(analyze, "train_and_evaluate", fake_train)
    monkeypatch.setattr(
        TabularWorkflow,
        "detect_target_column",
        fake_detect_target,
    )
    monkeypatch.setattr(TabularWorkflow, "run_eda", fake_run_eda)
    monkeypatch.setattr(analyze, "generate_report_safely", fake_report)
    monkeypatch.setattr(analyze.settings, "MODEL_DIR", model_dir)
    monkeypatch.setattr(analyze.analyze_dataset, "update_state", Mock())

    analyze.analyze_dataset.push_request(id=task_id)
    try:
        result = analyze.analyze_dataset.run("upload", "dataset.csv", "target")
    finally:
        analyze.analyze_dataset.pop_request()

    assert events == ["training", "eda"]
    assert len(target_detection_calls) == 1
    assert target_detection_calls[0][0] is frame
    assert target_detection_calls[0][1] == "target"
    assert captured_report["eda_call"] == (frame, "target", "classification")
    assert captured_report["eda"] is eda_result
    assert eda_result["figures"]["model_comparison"] == "model-comparison-chart"
    assert result["task_type"] == "classification"
    assert result["target_column"] == "target"


def test_run_status_api_returns_current_state_and_event_sequence(run_store, run_routes):
    run_id = _new_run(run_store)
    with run_store.factory() as db:
        run_service.emit_event(
            db, run_id, "run.started", step="started", progress=1,
            message="Analysis run started.",
        )
        run_service.emit_event(
            db, run_id, "step.progress", step="training", progress=55,
            message="Training is running.",
        )

    with run_store.factory() as db:
        response = run_routes.get_run_status(
            run_id,
            db,
            SimpleNamespace(id=run_store.user_id),
        )
        assert response.status == "running"
        assert response.progress_percent == 55
        assert response.event_sequence == 2
