"""Repair phase 2 regressions: stuck states and concurrency (backend).

Covers CR2-02 (planning locks), CR2-03 (awaiting_input reply/expiry),
CR2-05 (undispatched queued recovery, retry counter), CR2-06 (approve
atomicity/rollback) and CR2-08 (latest-message window + cursor).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import crud
from app.db.base import Base
from app.db.models import (
    AnalysisPlan,
    AnalysisRun,
    Message,
    Session as UserSession,
    User,
)
from app.services import run_service
from app.services.run_lease import ExecutionLeaseStatus


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        user = User(email="owner@example.test", hashed_password="x")
        db.add(user)
        db.flush()
        session = UserSession(
            user_id=user.id, name="ds", source_type="upload",
            source_path="local.csv", status="waiting",
        )
        db.add(session)
        db.commit()
        ids = SimpleNamespace(
            factory=factory, user_id=user.id, session_id=session.id
        )
    try:
        yield ids
    finally:
        engine.dispose()


def _run(store, *, status, config=None, task_id=None, age_seconds=0):
    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.session_id,
            requested_by=store.user_id,
            status=status,
            task_id=task_id,
            config_json=config or {
                "execution_kind": "agent",
                "message": "analyze",
                "mode": "simple",
                "analysis_options": {},
                "report_mode": "standard",
            },
        )
        db.add(run)
        db.commit()
        run_id = run.id
        if age_seconds:
            past = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
            run.created_at = past
            run.updated_at = past
            db.commit()
        return run_id


def _routes(monkeypatch):
    from app.api.routes import runs

    monkeypatch.setattr(
        runs, "inspect_execution_lease",
        lambda *_a: ExecutionLeaseStatus("missing"),
    )
    return runs


# --- CR2-02: planning holds no row locks -------------------------------

def test_plan_route_takes_no_row_locks(store, monkeypatch):
    runs = _routes(monkeypatch)
    monkeypatch.setattr(
        runs, "lock_active_user",
        lambda *_a: pytest.fail("planning locked the user row"),
    )
    import app.api.routes.chat as chat

    monkeypatch.setattr(
        chat, "lock_active_session_for_new_analysis",
        lambda *_a: pytest.fail("planning locked the session row"),
    )
    monkeypatch.setattr(runs, "load_dataset", lambda *_a: object())
    monkeypatch.setattr(
        runs, "generate_execution_plan",
        lambda *_a, **_k: SimpleNamespace(ok=True),
    )
    with store.factory() as db:
        result = runs.plan_standard_execution(
            runs.ExecutionPlanRequest(
                session_id=store.session_id, request="Predict target."
            ),
            db,
            SimpleNamespace(id=store.user_id),
        )
    assert result.ok is True


def test_planning_llm_call_runs_outside_db_transaction(store, monkeypatch):
    import pandas as pd

    from app.services import execution_planning_service as planning
    from app.services import provider_runtime

    captured = {}
    monkeypatch.setattr(
        provider_runtime, "resolve_assigned_provider",
        lambda *_a, **_k: SimpleNamespace(),
    )

    def complete_sync(*_a, **_k):
        captured["in_transaction"] = captured["db"].in_transaction()
        raise provider_runtime.ProviderRuntimeError(
            "down", code="provider_unavailable"
        )

    monkeypatch.setattr(provider_runtime, "complete_sync", complete_sync)
    with store.factory() as db:
        captured["db"] = db
        session = crud.get_session(db, store.session_id)
        with pytest.raises(planning.ExecutionPlanningError):
            planning.generate_execution_plan(
                db,
                session=session,
                user_id=store.user_id,
                request_text="Predict",
                frame=pd.DataFrame({"a": [1]}),
            )
    assert captured["in_transaction"] is False


# --- CR2-03: awaiting_input reply + expiry -----------------------------

def test_awaiting_input_reply_resumes_run(store, monkeypatch):
    runs = _routes(monkeypatch)
    run_id = _run(store, status="awaiting_input", task_id=str(uuid.uuid4()))
    dispatch = Mock()
    monkeypatch.setattr(runs.run_agent_task, "apply_async", dispatch)
    with store.factory() as db:
        result = runs.reply_to_awaiting_input_run(
            run_id,
            runs.RunInputRequest(message="Use column label"),
            db,
            SimpleNamespace(id=store.user_id),
        )
        assert result["status"] == "queued"
        stored = crud.get_run(db, run_id)
        assert stored.status == "queued"
        assert stored.config_json["message"] == "Use column label"
        assert "_execution_attempt_id" not in stored.config_json
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs["args"][2] == "Use column label"
    # A second reply is rejected: exactly one resume.
    with store.factory() as db:
        with pytest.raises(HTTPException) as error:
            runs.reply_to_awaiting_input_run(
                run_id,
                runs.RunInputRequest(message="again"),
                db,
                SimpleNamespace(id=store.user_id),
            )
        assert error.value.status_code == 409


def test_awaiting_input_dispatch_failure_rolls_back_to_waiting(store, monkeypatch):
    runs = _routes(monkeypatch)
    run_id = _run(store, status="awaiting_input", task_id=str(uuid.uuid4()))
    monkeypatch.setattr(
        runs.run_agent_task, "apply_async",
        Mock(side_effect=ConnectionError("broker down")),
    )
    with store.factory() as db:
        with pytest.raises(HTTPException) as error:
            runs.reply_to_awaiting_input_run(
                run_id,
                runs.RunInputRequest(message="answer"),
                db,
                SimpleNamespace(id=store.user_id),
            )
        assert error.value.status_code == 503
        assert crud.get_run(db, run_id).status == "awaiting_input"


def test_awaiting_input_expires_and_frees_session(store, monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "AWAITING_INPUT_TIMEOUT_SECONDS", 60)
    run_id = _run(store, status="awaiting_input", age_seconds=3600)
    with store.factory() as db:
        recovered = run_service.reconcile_run_task_state(db, run_id)
        assert recovered.status == "failed"
        assert recovered.error_code == "input_timeout"
        assert crud.get_session(db, store.session_id).status == "failed"
    # A fresh waiting run is untouched.
    fresh_id = _run(store, status="awaiting_input")
    with store.factory() as db:
        assert run_service.reconcile_run_task_state(db, fresh_id).status == (
            "awaiting_input"
        )


# --- CR2-06: approve atomicity -----------------------------------------

def _awaiting_approval(store):
    run_id = _run(store, status="awaiting_approval", task_id=str(uuid.uuid4()))
    with store.factory() as db:
        plan = AnalysisPlan(run_id=run_id, plan_json={}, confidence=0.5)
        db.add(plan)
        db.commit()
        return run_id, plan.id


def test_approve_dispatch_failure_restores_pending_plan(store, monkeypatch):
    runs = _routes(monkeypatch)
    run_id, plan_id = _awaiting_approval(store)
    monkeypatch.setattr(
        runs.run_agent_task, "apply_async",
        Mock(side_effect=ConnectionError("broker down")),
    )
    with store.factory() as db:
        with pytest.raises(HTTPException) as error:
            runs.approve_plan(
                run_id, runs.PlanApprovalRequest(plan_id=plan_id), db,
                SimpleNamespace(id=store.user_id),
            )
        assert error.value.status_code == 503
        assert crud.get_run(db, run_id).status == "awaiting_approval"
        plan = crud.get_plan(db, plan_id)
        assert plan.approval_status == "pending"
        assert plan.approved_by is None
    # Retry after the broker recovers succeeds exactly once.
    dispatch = Mock()
    monkeypatch.setattr(runs.run_agent_task, "apply_async", dispatch)
    with store.factory() as db:
        result = runs.approve_plan(
            run_id, runs.PlanApprovalRequest(plan_id=plan_id), db,
            SimpleNamespace(id=store.user_id),
        )
        assert result["status"] == "queued"
        assert crud.get_plan(db, plan_id).approval_status == "approved"
    with store.factory() as db:
        with pytest.raises(HTTPException) as error:
            runs.approve_plan(
                run_id, runs.PlanApprovalRequest(plan_id=plan_id), db,
                SimpleNamespace(id=store.user_id),
            )
        assert error.value.status_code == 409
    dispatch.assert_called_once()


# --- CR2-05: undispatched queued recovery ------------------------------

def test_retry_dispatch_failure_does_not_consume_attempts(store, monkeypatch):
    runs = _routes(monkeypatch)
    task_id = str(uuid.uuid4())
    run_id = _run(store, status="queued", task_id=task_id)
    monkeypatch.setattr(
        runs.run_agent_task, "apply_async",
        Mock(side_effect=ConnectionError("broker down")),
    )
    for _ in range(3):
        with store.factory() as db:
            with pytest.raises(HTTPException) as error:
                runs.retry_queued_run_dispatch(
                    run_id, db, SimpleNamespace(id=store.user_id)
                )
            assert error.value.status_code == 503
    with store.factory() as db:
        config = crud.get_run(db, run_id).config_json
        assert "_dispatch_retry_count" not in config
    dispatch = Mock()
    monkeypatch.setattr(runs.run_agent_task, "apply_async", dispatch)
    with store.factory() as db:
        result = runs.retry_queued_run_dispatch(
            run_id, db, SimpleNamespace(id=store.user_id)
        )
        assert result["dispatch_retry"] == 1
        assert crud.get_run(db, run_id).config_json["_dispatch_retry_count"] == 1


def test_stale_undispatched_queued_run_recovers_on_read(store, monkeypatch):
    runs = _routes(monkeypatch)
    task_id = str(uuid.uuid4())
    run_id = _run(store, status="queued", task_id=task_id, age_seconds=3600)
    dispatch = Mock()
    monkeypatch.setattr(runs.run_agent_task, "apply_async", dispatch)
    with store.factory() as db:
        run = crud.get_run(db, run_id)
        runs._maybe_recover_undispatched_run(
            db, run, SimpleNamespace(id=store.user_id)
        )
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs["task_id"] == task_id
    # A fresh queued run is not redispatched.
    fresh_id = _run(store, status="queued", task_id=str(uuid.uuid4()))
    with store.factory() as db:
        runs._maybe_recover_undispatched_run(
            db, crud.get_run(db, fresh_id), SimpleNamespace(id=store.user_id)
        )
    dispatch.assert_called_once()


def test_sequential_benchmark_candidate_not_recovered_early(store, monkeypatch):
    runs = _routes(monkeypatch)
    base = {
        "execution_kind": "image_classification",
        "image": {},
        "image_benchmark": {"benchmark_id": "bench-1", "candidate_index": 0},
    }
    first_id = _run(
        store, status="running", config=dict(base), task_id=str(uuid.uuid4()),
        age_seconds=3600,
    )
    second_config = {
        **base,
        "image_benchmark": {"benchmark_id": "bench-1", "candidate_index": 1},
    }
    second_id = _run(
        store, status="queued", config=second_config,
        task_id=str(uuid.uuid4()), age_seconds=3600,
    )
    dispatch = Mock()
    monkeypatch.setattr(runs.run_image_training_task, "apply_async", dispatch)
    with store.factory() as db:
        runs._maybe_recover_undispatched_run(
            db, crud.get_run(db, second_id), SimpleNamespace(id=store.user_id)
        )
    dispatch.assert_not_called()
    assert first_id != second_id


# --- CR2-08: latest message window -------------------------------------

def test_messages_window_is_latest_with_before_cursor(store):
    with store.factory() as db:
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for index in range(250):
            db.add(Message(
                session_id=store.session_id, role="user",
                content=f"m{index}",
                created_at=base + timedelta(seconds=index),
            ))
        db.commit()
        latest = crud.list_messages(db, store.session_id, limit=200)
        assert [m.content for m in latest[:2]] == ["m50", "m51"]
        assert latest[-1].content == "m249"
        older = crud.list_messages(
            db, store.session_id, limit=200, before_id=latest[0].id
        )
        assert [m.content for m in older] == [f"m{i}" for i in range(50)]
        # Agent memory slice sees the newest messages too.
        assert crud.list_messages(db, store.session_id)[-1].content == "m249"


def test_messages_limit_is_bounded():
    from app.api.routes.chat import list_messages

    import typing

    hints = typing.get_type_hints(list_messages, include_extras=True)
    query = hints["limit"].__metadata__[0]
    metadata = {type(item).__name__: item for item in query.metadata}
    assert metadata["Ge"].ge == 1
    assert metadata["Le"].le == 200
