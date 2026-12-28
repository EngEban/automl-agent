"""Focused coverage for provider-free Standard AutoML runs."""
from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import httpx
import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import crud
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Artifact,
    Experiment,
    ModelVersion,
    Session as UserSession,
    User,
)
from app.schemas.execution_configuration import (
    ExecutionConfiguration,
    ExecutionNeedsInput,
    ExecutionOptions,
)
from app.services.execution_configuration import validate_execution_configuration


@pytest.fixture
def standard_store():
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
    with factory() as db:
        owner = User(email="standard-owner@example.test", hashed_password="test")
        other = User(email="standard-other@example.test", hashed_password="test")
        db.add_all([owner, other])
        db.flush()
        session = UserSession(
            user_id=owner.id,
            name="standard test dataset",
            source_type="upload",
            source_path="local-standard-test.csv",
        )
        other_session = UserSession(
            user_id=other.id,
            name="other test dataset",
            source_type="upload",
            source_path="local-other-test.csv",
        )
        db.add_all([session, other_session])
        db.commit()
        store = SimpleNamespace(
            engine=engine,
            factory=factory,
            owner_id=owner.id,
            other_id=other.id,
            session_id=session.id,
            other_session_id=other_session.id,
            canonical_configuration=None,
        )
    try:
        yield store
    finally:
        engine.dispose()


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"label": ["yes", "no"] * 30, "value": range(60)})


def _options() -> ExecutionOptions:
    return ExecutionOptions(
        target_column="label",
        task_type="classification",
        model_selection=["DecisionTree"],
        cv_folds=2,
        tuning_enabled=False,
    )


def _canonical(store) -> dict:
    if store.canonical_configuration is not None:
        return store.canonical_configuration
    with store.factory() as db:
        session = crud.get_session(db, store.session_id)
        configuration = validate_execution_configuration(
            session.id,
            _options(),
            _frame(),
            stored_target=session.target_column,
            report_mode="standard",
        ).model_dump(mode="json")
    store.canonical_configuration = configuration
    return configuration


def _planning_receipt(
    store,
    configuration: dict | None = None,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
) -> str:
    from app.services.execution_provenance import issue_planning_approval_receipt

    config = _canonical(store) if configuration is None else configuration
    token, _ = issue_planning_approval_receipt(
        plan_id="test-plan-id",
        user_id=str(user_id or store.owner_id),
        session_id=session_id or store.session_id,
        configuration=ExecutionConfiguration.model_validate(config),
        provider_attribution={
            "agent_role": "pipeline_agent",
            "provider_id": "provider-test",
            "provider_name": "Test Provider",
            "profile_id": None,
            "profile_name": None,
            "model_identifier": "test-model",
            "resolved_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return token


class _FakePlanningProvider:
    agent_role = "pipeline_agent"

    def attribution(self, *, execution_attempt_id: str) -> dict[str, str | None]:
        return {
            "execution_attempt_id": execution_attempt_id,
            "agent_role": self.agent_role,
            "provider_id": "provider-test",
            "provider_name": "Test Provider",
            "profile_id": None,
            "profile_name": None,
            "model_identifier": "test-model",
            "resolved_at": datetime.now(timezone.utc).isoformat(),
        }


def _create_standard_run(store, *, status: str = "queued") -> str:
    from app.services.execution_provenance import new_execution_provenance

    run_id = str(uuid.uuid4())
    configuration = ExecutionConfiguration.model_validate(_canonical(store))
    with store.factory() as db:
        run = AnalysisRun(
            id=run_id,
            session_id=store.session_id,
            requested_by=store.owner_id,
            status=status,
            task_id=run_id,
            config_json={
                "execution_kind": "standard_automl",
                "execution_configuration": configuration.model_dump(mode="json"),
                "execution_provenance": new_execution_provenance(
                    run_id=run_id,
                    session_id=store.session_id,
                    origin="standard_manual",
                    execution_provider_required=False,
                    effective_configuration=configuration,
                ),
            },
        )
        db.add(run)
        db.commit()
        return run.id


def test_standard_route_creates_canonical_run_and_dispatches_provider_free_task(
    standard_store, monkeypatch
):
    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    dispatches = []
    monkeypatch.setattr(
        runs.run_standard_automl_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: pytest.fail("Standard AutoML resolved a provider"),
    )
    user = SimpleNamespace(id=standard_store.owner_id)
    payload = runs.StandardRunRequest(
        session_id=standard_store.session_id,
        options=_options(),
    )

    with standard_store.factory() as db:
        accepted = runs.start_standard_run(
            payload, db, user, idempotency_key="standard-key"
        )
    with standard_store.factory() as db:
        repeated = runs.start_standard_run(
            payload, db, user, idempotency_key="standard-key"
        )
        run = crud.get_run(db, accepted.run_id)
        events = crud.list_events_for_run(db, accepted.run_id)

    assert accepted.run_id == repeated.run_id
    assert accepted.status == "queued"
    assert dispatches == [{"args": [accepted.run_id], "task_id": accepted.run_id}]
    assert run.config_json["execution_kind"] == "standard_automl"
    assert run.config_json["execution_configuration"]["session_id"] == standard_store.session_id
    assert run.config_json["execution_configuration"]["report_mode"] == "standard"
    provenance = run.config_json["execution_provenance"]
    assert provenance["origin"] == "standard_manual"
    assert provenance["execution_provider_required"] is False
    assert provenance["effective_configurations"][0]["configuration"] == run.config_json["execution_configuration"]
    assert provenance["planning"] is None
    assert [event.event_type for event in events] == ["run.created", "run.queued"]

    with standard_store.factory() as db:
        experiment = Experiment(
            run_id=accepted.run_id,
            session_id=standard_store.session_id,
            name="traceability fixture",
            config_json={},
        )
        db.add(experiment)
        db.commit()
        run = crud.get_run(db, accepted.run_id)
        monkeypatch.setattr(runs, "reconcile_run_task_state", lambda *_args: run)
        detail = runs.get_run_status(
            accepted.run_id, db, SimpleNamespace(id=standard_store.owner_id)
        )
        assert detail.execution_provenance.origin == "standard_manual"
        assert detail.execution_provenance.experiment_ids == [experiment.id]
        with pytest.raises(HTTPException) as hidden:
            runs.get_run_status(
                accepted.run_id, db, SimpleNamespace(id=standard_store.other_id)
            )
        assert hidden.value.status_code == 404


def test_ai_plan_uses_metadata_only_and_does_not_create_or_dispatch_a_run(
    standard_store, monkeypatch
):
    import json

    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    calls = []
    provider = _FakePlanningProvider()
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **kwargs: calls.append(("resolve", kwargs)) or provider,
    )
    proposal = {
        "options": _options().model_dump(mode="json"),
        "summary": "Predict the label using a decision tree.",
        "setting_explanations": [
            {"setting": "target_column", "explanation": "The request asks to predict label."},
            {"setting": "model_selection", "explanation": "A decision tree is a supported baseline."},
        ],
    }

    def complete(_provider, **kwargs):
        calls.append(("complete", kwargs))
        return {"choices": [{"message": {"content": json.dumps(proposal)}}]}

    monkeypatch.setattr(provider_runtime, "complete_sync", complete)
    dispatches = []
    monkeypatch.setattr(
        runs.run_standard_automl_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )

    with standard_store.factory() as db:
        response = runs.plan_standard_execution(
            runs.ExecutionPlanRequest(
                session_id=standard_store.session_id,
                request="Predict the label with a simple model.",
            ),
            db,
            SimpleNamespace(id=standard_store.owner_id),
        )
        assert db.scalar(
            select(AnalysisRun).where(AnalysisRun.session_id == standard_store.session_id)
        ) is None

    call = next(args for name, args in calls if name == "complete")
    provider_messages = json.dumps(call["messages"])
    assert call["role"] == "pipeline_agent"
    assert call["tools"] is None
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["strict"] is True
    assert "label" in provider_messages and "int64" in provider_messages
    assert "yes" not in provider_messages
    assert "target_column" not in provider_messages
    assert response.suggested_options == _options()
    assert response.validated_configuration.target_column == "label"
    assert response.validated_configuration.report_mode == "standard"
    assert response.setting_explanations[0].setting == "target_column"
    assert response.plan_id
    assert response.approval_token
    assert response.planning_provider.provider_id == "provider-test"
    assert dispatches == []


@pytest.mark.parametrize(
    "content, expected_status, expected_code",
    [
        ("not json", 502, "malformed_provider_proposal"),
        (
            '{"options": {}, "summary": "", "setting_explanations": []}',
            502,
            "malformed_provider_proposal",
        ),
    ],
)
def test_ai_plan_rejects_malformed_or_incomplete_provider_output_without_run(
    standard_store, monkeypatch, content, expected_status, expected_code
):
    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: SimpleNamespace(agent_role="pipeline_agent"),
    )
    monkeypatch.setattr(
        provider_runtime,
        "complete_sync",
        lambda *_args, **_kwargs: {"choices": [{"message": {"content": content}}]},
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.session_id,
                    request="Predict the label.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
        assert rejected.value.status_code == expected_status
        assert rejected.value.detail["code"] == expected_code
        assert db.scalar(select(AnalysisRun)) is None


def test_ai_plan_returns_dataset_validation_errors_without_dispatching(
    standard_store, monkeypatch
):
    import json

    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: SimpleNamespace(agent_role="pipeline_agent"),
    )
    invalid_proposal = {
        "options": {"target_column": "not-a-column", "task_type": "classification"},
        "summary": "Predict a column.",
        "setting_explanations": [],
    }
    monkeypatch.setattr(
        provider_runtime,
        "complete_sync",
        lambda *_args, **_kwargs: {
            "choices": [{"message": {"content": json.dumps(invalid_proposal)}}]
        },
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.session_id,
                    request="Predict a column.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
        assert rejected.value.status_code == 422
        assert rejected.value.detail["code"] == "unsupported_configuration"
        assert db.scalar(select(AnalysisRun)) is None


def test_ai_plan_reports_ambiguous_target_candidates(standard_store, monkeypatch):
    import json

    from app.api.routes import runs
    from app.schemas.execution_configuration import ExecutionNeedsInput
    from app.services import execution_planning_service, provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: SimpleNamespace(agent_role="pipeline_agent"),
    )
    monkeypatch.setattr(
        provider_runtime,
        "complete_sync",
        lambda *_args, **_kwargs: {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "options": {},
                                "summary": "Analyze the dataset.",
                                "setting_explanations": [],
                            }
                        )
                    }
                }
            ]
        },
    )
    monkeypatch.setattr(
        execution_planning_service,
        "validate_execution_configuration",
        lambda *_args, **_kwargs: ExecutionNeedsInput(
            error="Choose a target column before training.",
            target_candidates=["label", "value"],
        ),
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.session_id,
                    request="Find a useful prediction task.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
        assert rejected.value.status_code == 422
        assert rejected.value.detail == {
            "code": "target_selection_required",
            "message": "Choose a target column before training.",
            "target_candidates": ["label", "value"],
        }
        assert db.scalar(select(AnalysisRun)) is None


def test_ai_plan_maps_missing_provider_to_safe_service_error(standard_store, monkeypatch):
    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            provider_runtime.ProviderRuntimeError(
                "Configure a Pipeline Agent provider.",
                code="provider_assignment_required",
            )
        ),
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.session_id,
                    request="Predict the label.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
        assert rejected.value.status_code == 503
        assert rejected.value.detail["code"] == "provider_unavailable"
        assert db.scalar(select(AnalysisRun)) is None


def test_ai_plan_maps_provider_completion_failure_without_creating_a_run(
    standard_store, monkeypatch
):
    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: SimpleNamespace(agent_role="pipeline_agent"),
    )
    monkeypatch.setattr(
        provider_runtime,
        "complete_sync",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            provider_runtime.ProviderRuntimeError(
                "The provider did not respond before the configured timeout.",
                code="provider_timeout",
                retryable=True,
            )
        ),
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.session_id,
                    request="Predict the label.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
        assert rejected.value.status_code == 503
        assert rejected.value.detail["code"] == "provider_unavailable"
        assert db.scalar(select(AnalysisRun)) is None


def test_ai_plan_rejects_task_type_conflicting_with_dataset(standard_store, monkeypatch):
    import json

    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: SimpleNamespace(agent_role="pipeline_agent"),
    )
    incompatible_options = _options().model_dump(mode="json")
    incompatible_options["task_type"] = "regression"
    monkeypatch.setattr(
        provider_runtime,
        "complete_sync",
        lambda *_args, **_kwargs: {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "options": incompatible_options,
                                "summary": "Predict the label as a numeric outcome.",
                                "setting_explanations": [],
                            }
                        )
                    }
                }
            ]
        },
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.session_id,
                    request="Predict the label as a numeric outcome.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
        assert rejected.value.status_code == 422
        assert rejected.value.detail["code"] == "unsupported_configuration"
        assert db.scalar(select(AnalysisRun)) is None


def test_ai_plan_reuses_owned_active_session_guard_before_provider_resolution(
    standard_store, monkeypatch
):
    from app.api.routes import runs
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(
        runs,
        "load_dataset",
        lambda *_args: pytest.fail("Dataset loaded before session ownership was verified"),
    )
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: pytest.fail("Provider resolved before session ownership was verified"),
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.other_session_id,
                    request="Predict the target.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
    assert rejected.value.status_code == 404


def test_ai_plan_rejects_archived_session_before_loading_or_resolving_provider(
    standard_store, monkeypatch
):
    from app.api.routes import runs
    from app.services import provider_runtime

    with standard_store.factory() as db:
        session = crud.get_session(db, standard_store.session_id)
        session.archived_at = datetime.now(timezone.utc)
        db.commit()
    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(
        runs,
        "load_dataset",
        lambda *_args: pytest.fail("Dataset loaded for an archived session"),
    )
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: pytest.fail("Provider resolved for an archived session"),
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.plan_standard_execution(
                runs.ExecutionPlanRequest(
                    session_id=standard_store.session_id,
                    request="Predict the target.",
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
    assert rejected.value.status_code == 409


def test_standard_route_revalidates_approved_canonical_plan(standard_store, monkeypatch):
    from app.api.routes import runs
    from app.schemas.execution_configuration import ExecutionConfiguration
    from app.services import provider_runtime

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: pytest.fail("Approved Standard plan resolved an AI provider"),
    )
    dispatches = []
    monkeypatch.setattr(
        runs.run_standard_automl_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )
    canonical = ExecutionConfiguration.model_validate(_canonical(standard_store))
    payload = runs.StandardRunRequest(
        session_id=standard_store.session_id,
        execution_configuration=canonical,
        planning_approval_token=_planning_receipt(standard_store),
    )
    with standard_store.factory() as db:
        accepted = runs.start_standard_run(
            payload, db, SimpleNamespace(id=standard_store.owner_id), None
        )
    assert accepted.status == "queued"
    assert dispatches == [{"args": [accepted.run_id], "task_id": accepted.run_id}]
    with standard_store.factory() as db:
        run = crud.get_run(db, accepted.run_id)
        assert run.config_json["execution_configuration"]["target_column"] == "label"
        provenance = run.config_json["execution_provenance"]
        assert provenance["origin"] == "standard_ai_assisted"
        assert provenance["execution_provider_required"] is False
        assert provenance["planning"]["plan_id"] == "test-plan-id"
        assert provenance["planning"]["provider"]["provider_id"] == "provider-test"
        assert len(provenance["effective_configurations"]) == 1


def test_standard_route_rejects_configuration_tampered_after_ai_approval(
    standard_store, monkeypatch
):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    approved_configuration = _canonical(standard_store)
    token = _planning_receipt(standard_store, approved_configuration)
    tampered_configuration = dict(approved_configuration)
    tampered_configuration["effective_training"] = {
        **approved_configuration["effective_training"],
        "random_state": approved_configuration["effective_training"]["random_state"] + 1,
    }
    payload = runs.StandardRunRequest(
        session_id=standard_store.session_id,
        execution_configuration=ExecutionConfiguration.model_validate(tampered_configuration),
        planning_approval_token=token,
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.start_standard_run(
                payload, db, SimpleNamespace(id=standard_store.owner_id), None
            )
        assert rejected.value.status_code == 422
        assert rejected.value.detail["code"] == "invalid_planning_approval"
        assert db.scalar(select(AnalysisRun)) is None


@pytest.mark.parametrize(
    "receipt_owner,receipt_session",
    [("other-user", None), (None, "other-session")],
)
def test_standard_route_binds_ai_approval_to_owner_and_session(
    standard_store, monkeypatch, receipt_owner, receipt_session
):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    canonical = _canonical(standard_store)
    token = _planning_receipt(
        standard_store,
        canonical,
        user_id=receipt_owner,
        session_id=receipt_session,
    )
    payload = runs.StandardRunRequest(
        session_id=standard_store.session_id,
        execution_configuration=ExecutionConfiguration.model_validate(canonical),
        planning_approval_token=token,
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.start_standard_run(
                payload, db, SimpleNamespace(id=standard_store.owner_id), None
            )
        assert rejected.value.status_code == 422
        assert rejected.value.detail["code"] == "invalid_planning_approval"
        assert db.scalar(select(AnalysisRun)) is None


def test_standard_request_requires_approval_receipt_for_ai_configuration(standard_store):
    from app.api.routes import runs

    with pytest.raises(ValueError, match="requires its planning approval token"):
        runs.StandardRunRequest(
            session_id=standard_store.session_id,
            execution_configuration=ExecutionConfiguration.model_validate(
                _canonical(standard_store)
            ),
        )


def test_planning_approval_receipt_expires(standard_store):
    import jwt

    from app.config.settings import settings
    from app.services.execution_provenance import (
        PlanningReceiptError,
        verify_planning_approval_receipt,
    )

    configuration = ExecutionConfiguration.model_validate(_canonical(standard_store))
    claims = jwt.decode(
        _planning_receipt(standard_store), options={"verify_signature": False}
    )
    claims["exp"] = datetime.now(timezone.utc).timestamp() - 60
    expired_token = jwt.encode(
        claims,
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM,
    )
    with pytest.raises(PlanningReceiptError, match="invalid or expired"):
        verify_planning_approval_receipt(
            expired_token,
            user_id=str(standard_store.owner_id),
            session_id=standard_store.session_id,
            configuration=configuration,
        )


def test_agent_execution_snapshot_binds_safe_provider_and_is_immutable(standard_store):
    from app.services.execution_provenance import (
        new_execution_provenance,
        record_effective_configuration,
    )
    from app.services.run_service import append_execution_configuration_snapshot

    configuration = ExecutionConfiguration.model_validate(_canonical(standard_store))
    attribution = {
        "execution_attempt_id": "attempt-safe-1",
        "agent_role": "pipeline_agent",
        "provider_id": "provider-test",
        "provider_name": "Test Provider",
        "profile_id": None,
        "profile_name": None,
        "model_identifier": "test-model",
        "resolved_at": datetime.now(timezone.utc).isoformat(),
        "api_key": "never-copy-this",
    }
    with standard_store.factory() as db:
        run = AnalysisRun(
            session_id=standard_store.session_id,
            requested_by=standard_store.owner_id,
            status="running",
            config_json={
                "_execution_attempt_id": "attempt-safe-1",
                "_provider_attributions": [attribution],
            },
        )
        db.add(run)
        db.flush()
        run_id = run.id
        run.config_json = {
            **run.config_json,
            "execution_provenance": new_execution_provenance(
                run_id=run.id,
                session_id=run.session_id,
                origin="agent",
                execution_provider_required=True,
            ),
        }
        db.commit()
        execution_id = record_effective_configuration(
            db, run=run, configuration=configuration
        )
        stored = crud.get_run(db, run_id)
        provenance = stored.config_json["execution_provenance"]
        assert provenance["effective_configurations"], stored.config_json
        snapshot = provenance["effective_configurations"][0]
        assert snapshot["execution_id"] == execution_id
        assert snapshot["execution_provider"]["provider_id"] == "provider-test"
        assert "api_key" not in str(provenance)

        changed_snapshot = {
            **snapshot,
            "configuration": {
                **snapshot["configuration"],
                "target_column": "changed-target",
            },
        }
        with pytest.raises(ValueError, match="cannot be replaced"):
            append_execution_configuration_snapshot(
                db,
                run_id,
                expected_owner_id=standard_store.owner_id,
                expected_session_id=standard_store.session_id,
                snapshot=changed_snapshot,
            )

    with standard_store.factory() as db:
        stored = crud.get_run(db, run_id)
        assert stored.config_json["execution_provenance"]["effective_configurations"][0] == snapshot


def test_malformed_persisted_provenance_is_omitted_from_owner_run_detail(standard_store, monkeypatch):
    from app.api.routes import runs

    run_id = _create_standard_run(standard_store)
    with standard_store.factory() as db:
        run = crud.get_run(db, run_id)
        run.config_json = {
            "execution_provenance": {
                "origin": "provider-secret",
                "access_token": "must-not-be-exposed",
            }
        }
        db.commit()
        monkeypatch.setattr(runs, "reconcile_run_task_state", lambda *_args: run)
        response = runs.get_run_status(
            run_id, db, SimpleNamespace(id=standard_store.owner_id)
        )
    assert response.execution_provenance is None
    assert "access_token" not in response.model_dump_json()


def test_standard_route_rejects_canonical_configuration_for_another_session(
    standard_store, monkeypatch
):
    from app.api.routes import runs
    from app.schemas.execution_configuration import ExecutionConfiguration

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    canonical_data = _canonical(standard_store)
    canonical_data["session_id"] = standard_store.other_session_id
    payload = runs.StandardRunRequest(
        session_id=standard_store.session_id,
        execution_configuration=ExecutionConfiguration.model_validate(canonical_data),
        planning_approval_token=_planning_receipt(standard_store, canonical_data),
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.start_standard_run(
                payload, db, SimpleNamespace(id=standard_store.owner_id), None
            )
        assert rejected.value.status_code == 422
        assert db.scalar(
            select(AnalysisRun).where(AnalysisRun.session_id == standard_store.session_id)
        ) is None


def test_standard_request_rejects_conflicting_options_and_canonical_configuration(
    standard_store,
):
    from app.api.routes import runs
    from app.schemas.execution_configuration import ExecutionConfiguration

    with pytest.raises(ValueError, match="either manual options or an approved"):
        runs.StandardRunRequest(
            session_id=standard_store.session_id,
            options=_options(),
            execution_configuration=ExecutionConfiguration.model_validate(
                _canonical(standard_store)
            ),
        )


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="The ASGI route request blocks under the Windows test event loop; run in the isolated Docker test environment.",
)
async def test_standard_route_rejects_nonstandard_report_mode_on_approved_config(
    standard_store,
):
    from app.api.deps import get_current_user
    from app.db.session import get_db
    from app.main import app

    canonical_data = _canonical(standard_store)
    approval_token = _planning_receipt(standard_store, canonical_data)
    request_configuration = {**canonical_data, "report_mode": "ai"}
    with standard_store.factory() as db:
        session_before = crud.get_session(db, standard_store.session_id)
        session_state_before = (
            session_before.status,
            session_before.target_column,
            session_before.dataset_meta,
            session_before.archived_at,
        )

    def override_get_db():
        with standard_store.factory() as db:
            yield db

    def override_current_user():
        return SimpleNamespace(id=standard_store.owner_id)

    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_current_user
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            response = await client.post(
                "/api/runs/standard",
                json={
                    "session_id": standard_store.session_id,
                    "execution_configuration": request_configuration,
                    "planning_approval_token": approval_token,
                },
            )
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)

    assert response.status_code == 422
    assert any("report_mode" in str(error) for error in response.json()["detail"])
    with standard_store.factory() as db:
        assert db.scalar(select(AnalysisRun)) is None
        session_after = crud.get_session(db, standard_store.session_id)
        assert (
            session_after.status,
            session_after.target_column,
            session_after.dataset_meta,
            session_after.archived_at,
        ) == session_state_before


def test_standard_route_rejects_ambiguous_target_without_creating_run(
    standard_store, monkeypatch
):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        runs,
        "validate_execution_configuration",
        lambda *_args, **_kwargs: ExecutionNeedsInput(
            error="Choose a target column before training.",
            target_candidates=["label", "value"],
        ),
    )
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.start_standard_run(
                runs.StandardRunRequest(session_id=standard_store.session_id),
                db,
                SimpleNamespace(id=standard_store.owner_id),
                None,
            )
        assert rejected.value.status_code == 422
        assert "label, value" in rejected.value.detail
        assert crud.get_active_run_for_session(
            db, standard_store.session_id, standard_store.owner_id
        ) is None


def test_standard_route_rejects_invalid_target_configuration_without_queuing(
    standard_store, monkeypatch
):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.start_standard_run(
                runs.StandardRunRequest(
                    session_id=standard_store.session_id,
                    options=ExecutionOptions(
                        target_column="missing-column",
                        task_type="classification",
                    ),
                ),
                db,
                SimpleNamespace(id=standard_store.owner_id),
                None,
            )
        assert rejected.value.status_code == 422
        assert crud.get_active_run_for_session(
            db, standard_store.session_id, standard_store.owner_id
        ) is None


@pytest.mark.parametrize("restriction, expected_status", [("unowned", 404), ("archived", 409)])
def test_standard_route_enforces_session_ownership_and_archive(
    standard_store, monkeypatch, restriction, expected_status
):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    if restriction == "archived":
        with standard_store.factory() as db:
            session = crud.get_session(db, standard_store.session_id)
            session.archived_at = datetime.now(timezone.utc)
            db.commit()
        target_session_id = standard_store.session_id
    else:
        target_session_id = standard_store.other_session_id

    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.start_standard_run(
                runs.StandardRunRequest(session_id=target_session_id),
                db,
                SimpleNamespace(id=standard_store.owner_id),
            )
    assert rejected.value.status_code == expected_status


def test_standard_route_rejects_another_active_run_before_loading_dataset(
    standard_store, monkeypatch
):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(
        runs, "load_dataset", lambda *_args: pytest.fail("Dataset loaded despite active run")
    )
    with standard_store.factory() as db:
        active = AnalysisRun(
            session_id=standard_store.session_id,
            requested_by=standard_store.owner_id,
            status="running",
            config_json={},
        )
        db.add(active)
        db.commit()
        active_id = active.id
    with standard_store.factory() as db:
        with pytest.raises(HTTPException) as rejected:
            runs.start_standard_run(
                runs.StandardRunRequest(session_id=standard_store.session_id),
                db,
                SimpleNamespace(id=standard_store.owner_id),
                None,
            )
    assert rejected.value.status_code == 409
    assert rejected.value.detail["run_id"] == active_id


def test_standard_queued_dispatch_retry_uses_the_standard_worker(
    standard_store, monkeypatch
):
    from app.api.routes import runs

    run_id = _create_standard_run(standard_store)
    dispatches = []
    monkeypatch.setattr(
        runs,
        "inspect_execution_lease",
        lambda *_args: SimpleNamespace(state="missing"),
    )
    monkeypatch.setattr(
        runs.run_standard_automl_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )

    with standard_store.factory() as db:
        result = runs.retry_queued_run_dispatch(
            run_id, db, SimpleNamespace(id=standard_store.owner_id)
        )
    assert result == {"run_id": run_id, "status": "queued", "dispatch_retry": 1}
    assert dispatches == [{"args": [run_id], "task_id": run_id}]
    with standard_store.factory() as db:
        run = crud.get_run(db, run_id)
        assert run.config_json["_dispatch_retry_count"] == 1
        assert len(run.config_json["execution_provenance"]["effective_configurations"]) == 1


class _FakeLease:
    def __init__(self, *_args, **_kwargs):
        self.closed = False

    def acquire(self):
        return True

    def start_heartbeat(self):
        return None

    def renew_once(self):
        return True

    def close(self):
        self.closed = True


def _patch_worker(standard_store, monkeypatch):
    from app.tasks import standard_tasks

    monkeypatch.setattr(standard_tasks, "SessionLocal", standard_store.factory)
    monkeypatch.setattr(standard_tasks, "RunExecutionLease", _FakeLease)
    monkeypatch.setattr(standard_tasks, "is_cancellation_requested", lambda _run_id: False)
    return standard_tasks


def test_standard_task_is_registered_with_the_existing_celery_app():
    from app.tasks.standard_tasks import run_standard_automl_task
    from app.worker.worker import celery_app

    assert "app.tasks.standard_tasks" in celery_app.conf.include
    assert celery_app.tasks["run_standard_automl_task"].name == run_standard_automl_task.name


def _training_result():
    return {
        "best_model": "DecisionTree",
        "task_type": "classification",
        "best_score": 0.9,
        "metric": "Accuracy",
        "results": [{"model": "DecisionTree", "score": 0.9}],
    }


def test_standard_worker_uses_core_service_and_shared_run_lifecycle_without_provider(
    standard_store, monkeypatch
):
    from app.services import provider_runtime

    worker = _patch_worker(standard_store, monkeypatch)
    run_id = _create_standard_run(standard_store)
    with standard_store.factory() as db:
        snapshot_id = crud.get_run(db, run_id).config_json[
            "execution_provenance"
        ]["effective_configurations"][0]["execution_id"]
    core_calls = []
    monkeypatch.setattr(
        worker,
        "execute_training_configuration",
        lambda configuration, _db, **kwargs: core_calls.append((configuration, kwargs)) or _training_result(),
    )
    monkeypatch.setattr(worker, "_generate_report_inputs", lambda *_args: {})
    monkeypatch.setattr(
        worker,
        "generate_and_register_report",
        lambda *_args, **kwargs: {
            "status": "success",
            "artifact_registered": True,
        },
    )
    monkeypatch.setattr(
        provider_runtime,
        "resolve_assigned_provider",
        lambda *_args, **_kwargs: pytest.fail("Standard worker resolved a provider"),
    )

    result = worker.run_standard_automl_task.run(run_id)

    with standard_store.factory() as db:
        run = crud.get_run(db, run_id)
        session = crud.get_session(db, standard_store.session_id)
        events = crud.list_events_for_run(db, run_id)
    assert result == {"status": "success", "run_id": run_id}
    assert len(core_calls) == 1
    configuration, kwargs = core_calls[0]
    assert configuration.session_id == standard_store.session_id
    assert configuration.report_mode == "standard"
    assert kwargs == {"run_id": run_id, "user_id": standard_store.owner_id}
    assert run.status == "succeeded"
    assert run.config_json["execution_provenance"]["effective_configurations"][0]["execution_id"] == snapshot_id
    assert run.config_json.get("_provider_attributions") is None
    assert session.status == "completed"
    assert run.user_response_json["outcome"] == "completed"
    assert [item["label"] for item in run.user_response_json["results"]] == [
        "View results", "View report"
    ]
    assert [event.event_type for event in events] == [
        "run.started", "run.succeeded"
    ]


def test_standard_worker_persists_core_model_and_registered_standard_report(
    standard_store, monkeypatch, tmp_path
):
    from sklearn.dummy import DummyClassifier

    from app.config.settings import settings
    from app.services import core_execution_service, provider_runtime

    worker = _patch_worker(standard_store, monkeypatch)
    run_id = _create_standard_run(standard_store)
    with standard_store.factory() as db:
        original_provenance = crud.get_run(db, run_id).config_json["execution_provenance"]
    storage_root = tmp_path / "storage"
    report_root = tmp_path / "reports"
    report_root.mkdir()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    monkeypatch.setattr(settings, "REPORT_DIR", report_root)
    monkeypatch.setattr(core_execution_service, "SESSIONS_DIR", storage_root / "sessions")
    monkeypatch.setattr(core_execution_service, "SessionLocal", standard_store.factory)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(core_execution_service, "_check_run_cancellation", lambda _run_id: None)
    monkeypatch.setattr(core_execution_service, "is_cancellation_requested", lambda _run_id: False)

    def deterministic_training(*_args, **_kwargs):
        return {
            "best_model_name": "DecisionTree",
            "best_model": DummyClassifier(strategy="most_frequent"),
            "best_score": 0.9,
            "metric": "Accuracy",
            "metric_names": ["Accuracy"],
            "results": [{"model": "DecisionTree", "score": 0.9}],
            "evaluation": {"accuracy": 0.9},
            "final_test_metrics": {"Accuracy": 0.9},
            "feature_selection": {"enabled": False},
            "preprocessing_operations": [],
            "training_controls": {"cv_folds": 2, "tuning_enabled": False},
            "preprocessing_config": {},
            "failures": [],
            "tuning_params": {},
            "target_encoder": None,
        }

    monkeypatch.setattr(
        core_execution_service, "run_training_evaluation", deterministic_training
    )
    monkeypatch.setattr(worker, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(provider_runtime, "resolve_assigned_provider", lambda *_a, **_kw: pytest.fail("Provider resolution was called"))
    report_calls = []

    def deterministic_report(**kwargs):
        report_calls.append(kwargs)
        pdf_path = report_root / "standard-run.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\nstandard report test artifact")
        return {
            "status": "success",
            "pdf_path": str(pdf_path),
            "html_path": None,
            "report_mode": "standard",
            "report_type": "machine_learning_analysis",
            "storage_id": kwargs["storage_id"],
        }

    monkeypatch.setattr(core_execution_service, "generate_standard_report", deterministic_report)

    result = worker.run_standard_automl_task.run(run_id)

    with standard_store.factory() as db:
        run = crud.get_run(db, run_id)
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))
        version = db.scalar(
            select(ModelVersion).where(ModelVersion.experiment_id == experiment.id)
        )
        report = db.scalar(
            select(Artifact).where(
                Artifact.session_id == standard_store.session_id,
                Artifact.artifact_type == "report",
            )
        )
    assert result == {"status": "success", "run_id": run_id}
    assert run.status == "succeeded"
    assert run.config_json["execution_provenance"] == original_provenance
    assert experiment.config_json["target"] == "label"
    assert version.model_name == "DecisionTree"
    assert version.metrics_json["best_score"] == 0.9
    assert Path(version.artifact_uri).is_file()
    assert report.meta["run_id"] == run_id
    assert Path(report.file_path).is_file()
    assert report_calls[0]["report_mode"] == "standard"
    assert report_calls[0]["training"]["best_model_name"] == "DecisionTree"


@pytest.mark.parametrize(
    ("core_behavior", "expected_status", "response_outcome"),
    [
        ("cancel", "cancelled", "cancelled"),
        ("fail", "failed", "failed"),
        ("report_fail", "partially_completed", "partial"),
    ],
)
def test_standard_worker_preserves_cancel_failure_and_partial_report_semantics(
    standard_store, monkeypatch, core_behavior, expected_status, response_outcome
):
    worker = _patch_worker(standard_store, monkeypatch)
    run_id = _create_standard_run(standard_store)
    with standard_store.factory() as db:
        original_provenance = crud.get_run(db, run_id).config_json["execution_provenance"]
    if core_behavior == "cancel":
        def execution(*_args, **_kwargs):
            return {"status": "cancelled"}
    elif core_behavior == "fail":
        def execution(*_args, **_kwargs):
            raise ValueError("safe test failure")
    else:
        def execution(*_args, **_kwargs):
            return _training_result()
        monkeypatch.setattr(
            worker,
            "_generate_report_inputs",
            lambda *_args: (_ for _ in ()).throw(RuntimeError("report input error")),
        )
    monkeypatch.setattr(worker, "execute_training_configuration", execution)

    result = worker.run_standard_automl_task.run(run_id)

    with standard_store.factory() as db:
        run = crud.get_run(db, run_id)
        events = crud.list_events_for_run(db, run_id)
    expected_task_result = {
        "partially_completed": "partial_success",
    }.get(expected_status, expected_status)
    assert result["status"] == expected_task_result
    assert run.status == expected_status
    assert run.config_json["execution_provenance"] == original_provenance
    assert run.user_response_json["outcome"] == response_outcome
    if core_behavior == "report_fail":
        assert any(event.event_type == "report.failed" for event in events)
        assert run.user_response_json["results"][0]["label"] == "View results"
        assert run.error_code is None
    elif core_behavior == "fail":
        assert run.error_code == "standard_execution_failed"

