"""P1 Simple Auto Policy: opt-out, pre-execution persistence, projection."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sklearn.dummy import DummyClassifier

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.agents.pipeline_agent.agent import _apply_trusted_options, _validate_mode_options
from app.agents.pipeline_agent.planning import (
    feature_selection_opt_out_requested,
    prepare_request_plan,
)
from app.core import trainer
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Experiment,
    Session as DatasetSession,
    User,
)
from app.schemas.chat import ChatRequest
from app.services import core_execution_service
from app.services.model_registry import _feature_selection_execution_projection
from app.services.report_training_state import (
    load_report_training_state,
    save_report_training_state,
)


@pytest.mark.parametrize(
    "message",
    [
        "Train a model without feature selection",
        "train the model with no feature selection please",
        "Disable feature selection and train a classifier",
        "درّب نموذج بدون اختيار ميزات",
        "درب الموديل من دون اختيار الخصائص",
        "لا تستخدم اختيار الميزات، درّب نموذج تصنيف",
    ],
)
def test_opt_out_negation_arabic_and_english(message):
    assert feature_selection_opt_out_requested(message) is True
    plan = prepare_request_plan(session_id="s", user_message=message, mode="simple")
    assert plan.feature_selection_opt_out is True


@pytest.mark.parametrize(
    "message",
    [
        "Train a model",
        "درّب نموذج تصنيف",
        "Explain feature selection",
        '"train without feature selection" — what does this mean?',
    ],
)
def test_no_opt_out_without_refusal(message):
    assert feature_selection_opt_out_requested(message) is False


def test_simple_mode_accepts_only_the_opt_out_option():
    request = ChatRequest(
        message="train",
        mode="simple",
        analysis_options={"feature_selection_opt_out": True},
    )
    assert request.analysis_options.feature_selection_opt_out is True
    with pytest.raises(ValueError):
        ChatRequest(
            message="train",
            mode="simple",
            analysis_options={"cv_folds": 3},
        )
    assert _validate_mode_options("simple", {"feature_selection_opt_out": True}) == {
        "feature_selection_opt_out": True
    }
    with pytest.raises(ValueError):
        _validate_mode_options("simple", {"cv_folds": 3})


def test_trusted_options_opt_out_removes_any_selector():
    plan = prepare_request_plan(
        session_id="s",
        user_message="Train a model without feature selection",
        mode="simple",
    )
    arguments = _apply_trusted_options(
        "train_models",
        {"feature_selection": {"method": "rfe", "top_k": 5}},
        {},
        plan,
    )
    assert "feature_selection" not in arguments
    assert arguments["feature_selection_opt_out"] is True


def test_eligibility_respects_opt_out_sources():
    simple = {"execution_kind": "agent", "mode": "simple", "analysis_options": {}}
    assert core_execution_service._simple_agent_auto_policy_eligible(
        SimpleNamespace(config_json=simple), None
    ) is True
    for config in (
        {**simple, "analysis_options": {"feature_selection_opt_out": True}},
        {
            **simple,
            "feature_selection_opt_out": {"opted_out": True, "source": "user_request"},
        },
        {**simple, "feature_selection_opt_out": True},
    ):
        run = SimpleNamespace(config_json=config)
        assert core_execution_service._simple_agent_auto_policy_eligible(run, None) is False
        assert core_execution_service._feature_selection_opt_out(run)["opted_out"] is True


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
        owner = User(email="p1-owner@example.test", hashed_password="x")
        db.add(owner)
        db.flush()
        session = DatasetSession(
            user_id=owner.id,
            name="p1 fixture",
            source_type="upload",
            source_path="p1-fixture.csv",
        )
        db.add(session)
        db.commit()
        result = SimpleNamespace(factory=factory, owner_id=owner.id, session_id=session.id)
    try:
        yield result
    finally:
        engine.dispose()


def _wide_frame(seed: int = 41, rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(rows, 40))
    frame = pd.DataFrame(values, columns=[f"feature_{i}" for i in range(40)])
    frame["label"] = np.where(values[:, 0] + rng.normal(scale=0.35, size=rows) > 0, "yes", "no")
    return frame


def _run(store, config_json) -> str:
    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.session_id,
            requested_by=store.owner_id,
            status="running",
            config_json=config_json,
        )
        db.add(run)
        db.commit()
        return run.id


def _context(frame, session_dir: Path, store, **extra):
    return core_execution_service.CoreExecutionContext(
        dataset_loader=lambda _db, _sid: frame.copy(),
        session_dir=session_dir,
        check_cancellation=lambda _rid: None,
        cancellation_requested=lambda _rid: False,
        session_factory=store.factory,
        **extra,
    )


def _fast_candidate(monkeypatch):
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda _task_type, **_kwargs: [
            ("dummy_classifier", DummyClassifier(strategy="most_frequent"))
        ],
    )
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_a: "chart")
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_a: "chart")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_a: "chart")


_ARGUMENTS = {
    "target_column": "label",
    "task_type": "classification",
    "model_selection": ["LogisticRegression"],
    "cv_folds": 2,
    "tuning_enabled": False,
}
_SIMPLE = {"execution_kind": "agent", "mode": "simple", "analysis_options": {}}


def test_opt_out_trains_baseline_and_records_user_refusal(store, monkeypatch, tmp_path):
    _fast_candidate(monkeypatch)
    run_id = _run(
        store,
        {
            **_SIMPLE,
            "feature_selection_opt_out": {
                "opted_out": True,
                "source": "user_request",
                "reason": "user asked to train without feature selection",
            },
        },
    )
    with store.factory() as db:
        result = core_execution_service.execute_training(
            store.session_id,
            dict(_ARGUMENTS),
            db,
            run_id=run_id,
            user_id=store.owner_id,
            context=_context(_wide_frame(), tmp_path / "opt-out", store),
        )
        run = db.get(AnalysisRun, run_id)
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))

    execution = result["feature_selection_execution"]
    assert execution["outcome"] == "opted_out"
    assert execution["effective"]["applied"] is False
    assert execution["opt_out"]["source"] == "user_request"
    assert "opted out" in execution["policy"]["decision_reason"]
    assert result["feature_selection"] == {"enabled": False}
    assert "feature_selection_shadow" not in result
    record = run.config_json["feature_selection_auto_policy"]
    assert record["status"] == "completed"
    assert record["outcome"] == "opted_out"
    assert record["recorded_before_training"] is True
    assert experiment.config_json["feature_selection"] is None
    assert experiment.config_json["feature_selection_execution"] == execution


def test_resolved_config_persisted_before_training_and_updated(store, monkeypatch, tmp_path):
    _fast_candidate(monkeypatch)
    run_id = _run(store, dict(_SIMPLE))
    seen_during_training = {}
    original = core_execution_service.run_training_evaluation

    def observing_training(*args, **kwargs):
        with store.factory() as db:
            run = db.get(AnalysisRun, run_id)
            seen_during_training.update(run.config_json.get("feature_selection_auto_policy") or {})
        return original(*args, **kwargs)

    monkeypatch.setattr(core_execution_service, "run_training_evaluation", observing_training)
    with store.factory() as db:
        result = core_execution_service.execute_training(
            store.session_id,
            dict(_ARGUMENTS),
            db,
            run_id=run_id,
            user_id=store.owner_id,
            context=_context(_wide_frame(), tmp_path / "planned", store),
        )
        run = db.get(AnalysisRun, run_id)
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))

    # Before training: planned decision with method/parameters/reason/rule/
    # policy version/fingerprint/fallback chain, not yet applied.
    assert seen_during_training["status"] == "planned"
    assert seen_during_training["recorded_before_training"] is True
    assert seen_during_training["policy"]["applied"] is False
    assert seen_during_training["policy"]["config"]["method"] == "univariate_test"
    assert seen_during_training["policy"]["decision_reason"]
    assert seen_during_training["policy"]["policy_rule_id"] == "R4"
    assert seen_during_training["policy"]["policy_version"]
    assert seen_during_training["dataset_fingerprint"]["status"] == "available"
    assert seen_during_training["planned_fallback_chain"][-1]["method"] == "baseline"
    assert seen_during_training["execution_provenance_id"]

    # After training: same record carries the actual outcome, and the
    # Experiment documents the effective selector instead of None.
    record = run.config_json["feature_selection_auto_policy"]
    assert record["status"] == "completed"
    assert record["outcome"] == "selector_applied"
    assert record["execution"] == result["feature_selection_execution"]
    assert record["execution"]["policy"]["applied"] is True
    # ML-8: attempts end with the baseline comparison record; the
    # effective selector attempt carries the applied configuration.
    selector_attempt = next(
        a for a in result["feature_selection_execution"]["attempts"]
        if a["final_effective_method"]
    )
    assert experiment.config_json["feature_selection"]["top_k"] == (
        selector_attempt["configuration"]["top_k"]
    )
    assert experiment.config_json["feature_selection"]["method"] == "univariate_test"


def test_resolved_config_survives_training_failure(store, monkeypatch, tmp_path):
    _fast_candidate(monkeypatch)
    run_id = _run(store, dict(_SIMPLE))

    def failing_training(*_args, **_kwargs):
        raise RuntimeError("candidate training exploded")

    context = _context(
        _wide_frame(), tmp_path / "failed", store, training_function=failing_training
    )
    with store.factory() as db:
        with pytest.raises(RuntimeError, match="exploded"):
            core_execution_service.execute_training(
                store.session_id,
                dict(_ARGUMENTS),
                db,
                run_id=run_id,
                user_id=store.owner_id,
                context=context,
            )
        run = db.get(AnalysisRun, run_id)

    record = run.config_json["feature_selection_auto_policy"]
    assert record["status"] == "failed"
    assert record["error_type"] == "RuntimeError"
    assert record["policy"]["config"]["method"] == "univariate_test"
    assert record["policy"]["applied"] is False
    assert record["planned_fallback_chain"]
    assert record["dataset_fingerprint"]["status"] == "available"


def test_registry_projection_carries_decision_without_mapping():
    execution = {
        "schema_version": 1,
        "source": "simple_agent_auto_policy",
        "outcome": "baseline_after_selection_failures",
        "policy": {
            "config": {"method": "univariate_test", "top_k": 20},
            "policy_rule_id": "R4",
            "policy_version": "1",
            "applied": False,
            "fallback_plan": ["variance_filter", "baseline"],
            "decision_reason": "Wide dataset.",
            "policy_inputs": {"training_rows": 96},
        },
        "attempts": [
            {
                "attempt": 1,
                "method": "univariate_test",
                "configuration": {"method": "univariate_test", "top_k": 20},
                "status": "selector_failed",
                "failure_phase": "fit",
                "failure_category": "selector_failed_safely",
                "failure_reason": "safe text",
            }
        ],
        "effective": {
            "applied": False,
            "method": None,
            "configuration": None,
            "selected_feature_count": 0,
            "excluded_feature_count": 12,
            "original_feature_mapping": {"secret": "mapping"},
        },
        "dataset_fingerprint": {
            "status": "available",
            "algorithm": "sha256:melyron-dataframe-v1",
            "sha256": "abc123",
        },
    }
    projection = _feature_selection_execution_projection(execution)
    assert projection["outcome"] == "baseline_after_selection_failures"
    assert projection["policy"]["decision_reason"] == "Wide dataset."
    assert projection["policy"]["policy_version"] == "1"
    assert projection["policy"]["fallback_plan"] == ["variance_filter", "baseline"]
    assert projection["attempts"][0]["failure_category"] == "selector_failed_safely"
    assert projection["effective"]["excluded_feature_count"] == 12
    assert projection["dataset_fingerprint"]["sha256"] == "abc123"
    assert "original_feature_mapping" not in projection["effective"]
    assert "policy_inputs" not in projection["policy"]
    assert _feature_selection_execution_projection({"source": "shadow"}) is None


def test_report_snapshot_keeps_execution_record(tmp_path, monkeypatch):
    from app.services import report_training_state

    monkeypatch.setattr(report_training_state.settings, "STORAGE_DIR", tmp_path)
    execution = {"source": "simple_agent_auto_policy", "outcome": "opted_out"}
    save_report_training_state(
        "session-1",
        "run-1",
        {"results": [{"model": "m"}], "feature_selection_execution": execution},
    )
    loaded = load_report_training_state("session-1", "run-1")
    assert loaded["feature_selection_execution"] == execution
