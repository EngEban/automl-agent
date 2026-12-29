"""Direct provider-free application service tests for Core execution."""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sklearn.dummy import DummyClassifier

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.core import trainer
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    Artifact,
    Experiment,
    ModelVersion,
    RunEvent,
    Session as DatasetSession,
    User,
)
from app.services import core_execution_service
from app.schemas.execution_configuration import ExecutionConfiguration
from app.services.execution_configuration import (
    adapt_tool_arguments,
    validate_execution_configuration,
)


@pytest.fixture
def execution_store():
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
        owner = User(email="core-owner@example.test", hashed_password="not-a-real-password")
        db.add(owner)
        db.flush()
        dataset_session = DatasetSession(
            user_id=owner.id,
            name="deterministic fixture",
            source_type="upload",
            source_path="provider-free-fixture.csv",
        )
        db.add(dataset_session)
        db.commit()
        store = SimpleNamespace(
            factory=factory,
            owner_id=owner.id,
            session_id=dataset_session.id,
        )
    try:
        yield store
    finally:
        engine.dispose()


def _run(store, *, status: str = "running", config_json: dict | None = None) -> str:
    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.session_id,
            requested_by=store.owner_id,
            status=status,
            config_json=config_json or {},
        )
        db.add(run)
        db.commit()
        return run.id


def _fixture_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal": list(range(24)),
            "label": ["no", "yes"] * 12,
        }
    )


def _install_fast_real_candidate(monkeypatch):
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda _task_type, **_kwargs: [
            ("dummy_classifier", DummyClassifier(strategy="most_frequent"))
        ],
    )
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_args: "confusion")
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_args: "importance")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_args: "comparison")


def _execution_context(frame: pd.DataFrame, session_dir: Path, store):
    return core_execution_service.CoreExecutionContext(
        dataset_loader=lambda _db, _session_id: frame.copy(),
        session_dir=session_dir,
        check_cancellation=lambda _run_id: None,
        cancellation_requested=lambda _run_id: False,
        session_factory=store.factory,
    )


def test_direct_execution_trains_evaluates_and_registers_run_scoped_outputs(
    execution_store, monkeypatch, tmp_path
):
    _install_fast_real_candidate(monkeypatch)
    frame = _fixture_frame()
    run_id = _run(execution_store)
    session_dir = tmp_path / "session"

    # The service has no Agent/provider import edge and works with only a DB run,
    # validated arguments, and deterministic dataset inputs.
    source = inspect.getsource(core_execution_service)
    assert "pipeline_agent" not in source.lower()
    assert "provider_runtime" not in source.lower()
    assert "resolve_assigned_provider" not in source

    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=_execution_context(frame, session_dir, execution_store),
        )

        assert result["best_model"] == "dummy_classifier"
        assert result["evaluation"]
        assert result["results"]

        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))
        model = db.scalar(select(ModelVersion).where(ModelVersion.experiment_id == experiment.id))
        assert experiment.session_id == execution_store.session_id
        assert model.lifecycle_status == "candidate"
        execution_id = experiment.config_json["execution_provenance_id"]
        run = db.get(AnalysisRun, run_id)
        provenance = run.config_json["execution_provenance"]
        assert provenance["origin"] == "agent"
        assert provenance["execution_provider_required"] is True
        snapshot = provenance["effective_configurations"][0]
        assert snapshot["execution_id"] == execution_id
        assert snapshot["execution_provider"] is None
        assert Path(model.artifact_uri).is_file()
        expected_run_key = hashlib.sha256(run_id.encode("utf-8")).hexdigest()
        assert Path(model.artifact_uri).parent == (
            session_dir / "training_runs" / expected_run_key
        )
        run = db.get(AnalysisRun, run_id)
        assert run.status == "running"  # terminal ownership remains with the caller
        events = list(
            db.scalars(
                select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.sequence)
            )
        )
        event_types = [item.event_type for item in events]
        assert event_types[0] == "training.started"
        assert event_types[-1] == "training.completed"
        assert "model_evaluated" in event_types[1:-1]


def test_simple_agent_policy_baseline_is_persisted_as_actual_execution(
    execution_store, monkeypatch, tmp_path
):
    import json
    import joblib

    _install_fast_real_candidate(monkeypatch)
    frame = _fixture_frame()
    run_id = _run(
        execution_store,
        config_json={
            "execution_kind": "agent",
            "mode": "simple",
            "analysis_options": {},
        },
    )
    session_dir = tmp_path / "simple-agent"
    saved_state = {}
    context = core_execution_service.CoreExecutionContext(
        **{
            **_execution_context(frame, session_dir, execution_store).__dict__,
            "load_state": lambda _session_id: {},
            "save_state": lambda _session_id, value: saved_state.update(value),
        }
    )

    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=context,
        )
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))
        model = db.scalar(select(ModelVersion).where(ModelVersion.experiment_id == experiment.id))
        run = db.get(AnalysisRun, run_id)

    execution = result["feature_selection_execution"]
    assert execution["source"] == "simple_agent_auto_policy"
    assert execution["outcome"] == "no_selection_required"
    assert execution["policy"]["policy_rule_id"] == "R0"
    assert execution["effective"]["applied"] is False
    assert execution["dataset_fingerprint"]["status"] == "available"
    assert result["feature_selection"] == {"enabled": False}
    assert experiment.config_json["feature_selection"] is None
    assert experiment.config_json["feature_selection_execution"] == execution
    assert "feature_selection_shadow" not in model.metrics_json
    assert model.metrics_json["feature_selection_execution"] == execution
    assert "feature_selection_shadow" not in run.config_json
    assert saved_state["feature_selection_execution"] == execution
    assert saved_state["feature_selection"] == {"enabled": False}

    bundle = joblib.load(model.artifact_uri)
    assert bundle["feature_selection_execution"] == execution
    assert "feature_selection" not in bundle["pipeline"].named_steps
    results_json = json.loads((session_dir / "training_results.json").read_text(encoding="utf-8"))
    assert results_json["feature_selection_execution"] == execution
    assert results_json["feature_selection"] == {"enabled": False}


def test_auto_policy_eligibility_excludes_other_modes_and_explicit_feature_selection():
    simple = SimpleNamespace(
        config_json={"execution_kind": "agent", "mode": "simple", "analysis_options": {}}
    )
    assert core_execution_service._simple_agent_auto_policy_eligible(simple, None) is True
    assert core_execution_service._simple_agent_auto_policy_eligible(simple, {"method": "rfe"}) is False
    for config in (
        {"execution_kind": "agent", "mode": "advanced", "analysis_options": {}},
        {"execution_kind": "agent", "mode": "simple", "analysis_options": {"target_column": "y"}},
        {"execution_kind": "standard_automl", "mode": "simple", "analysis_options": {}},
        {"execution_kind": "targetless", "mode": "simple", "analysis_options": {}},
    ):
        assert core_execution_service._simple_agent_auto_policy_eligible(
            SimpleNamespace(config_json=config), None
        ) is False


def _wide_auto_policy_frame(seed: int = 41, rows: int = 120) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(seed)
    values = rng.normal(size=(rows, 40))
    frame = pd.DataFrame(values, columns=[f"feature_{index}" for index in range(40)])
    frame["label"] = np.where(values[:, 0] + rng.normal(scale=0.35, size=rows) > 0, "yes", "no")
    return frame


def _simple_auto_run(store) -> str:
    return _run(
        store,
        config_json={
            "execution_kind": "agent",
            "mode": "simple",
            "analysis_options": {},
        },
    )


def test_simple_agent_applies_resolved_selector_and_persists_actual_method(
    execution_store, monkeypatch, tmp_path
):
    import numpy as np

    _install_fast_real_candidate(monkeypatch)
    frame = _wide_auto_policy_frame()
    run_id = _simple_auto_run(execution_store)
    session_dir = tmp_path / "auto-policy-applied"
    captured_training_rows = []
    resolve = core_execution_service.feature_selection_resolution_service.resolve_feature_selection

    def capture_resolution(*args, **kwargs):
        captured_training_rows.append(len(kwargs["X_train_raw"]))
        return resolve(*args, **kwargs)

    monkeypatch.setattr(
        core_execution_service.feature_selection_resolution_service,
        "resolve_feature_selection",
        capture_resolution,
    )
    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=_execution_context(frame, session_dir, execution_store),
        )
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))
        model = db.scalar(select(ModelVersion).where(ModelVersion.experiment_id == experiment.id))

    execution = result["feature_selection_execution"]
    assert captured_training_rows == [int(np.floor(len(frame) * 0.8))]
    assert execution["policy"]["policy_rule_id"] == "R4"
    assert execution["policy"]["policy_inputs"]["training_rows"] == captured_training_rows[0]
    assert execution["outcome"] == "selector_applied"
    assert execution["effective"]["method"] == "univariate_test"
    assert execution["effective"]["applied"] is True
    # The persisted policy copy may claim applied only because a selector
    # really was fitted; the resolver proposal itself never applies.
    assert execution["policy"]["applied"] is True
    assert "fallback_attempts" not in execution["policy"]
    assert "benchmark_reference" not in execution["policy"]
    assert execution["effective"]["original_feature_mapping"]["available"] is True
    # ML-8: selector compared against the baseline on the same folds
    # and kept because it scored better; both attempts are recorded.
    assert [a["status"] for a in execution["attempts"]] == [
        "selector_applied", "baseline_compared_not_selected",
    ]
    comparison = execution["baseline_comparison"]
    assert comparison["selected"] == "selector"
    assert comparison["selector_cv_score"] >= comparison["baseline_cv_score"]
    assert comparison["same_cv_folds"] is True
    assert execution["selector_timing"]["fit_calls"] > 0
    assert model.metrics_json["feature_selection_execution"] == execution
    assert experiment.config_json["feature_selection_execution"] == execution


def test_simple_agent_advances_only_after_typed_selector_failure_and_discards_failed_progress(
    execution_store, monkeypatch, tmp_path
):
    _install_fast_real_candidate(monkeypatch)
    frame = _wide_auto_policy_frame(seed=42)
    run_id = _simple_auto_run(execution_store)
    original_run_training = core_execution_service.run_training_evaluation
    calls = []

    def fail_first_selector(*args, **kwargs):
        config = kwargs["trainer_options"].get("feature_selection_config")
        calls.append(config["method"] if config else "baseline")
        if len(calls) == 1:
            kwargs["progress_callback"]("model_evaluated", {"model": "discarded-attempt"})
            raise trainer.AutoPolicySelectorFailure(
                "univariate_test",
                "fit",
                trainer.FeatureSelectionError("synthetic typed selector failure"),
            )
        return original_run_training(*args, **kwargs)

    monkeypatch.setattr(core_execution_service, "run_training_evaluation", fail_first_selector)
    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=_execution_context(frame, tmp_path / "auto-policy-fallback", execution_store),
        )
        events = list(
            db.scalars(select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.sequence))
        )

    execution = result["feature_selection_execution"]
    assert calls == ["univariate_test", "variance_filter", "baseline"]
    assert execution["outcome"] == "selector_applied"
    assert execution["effective"]["method"] == "variance_filter"
    assert [attempt["status"] for attempt in execution["attempts"]] == [
        "selector_failed",
        "selector_applied",
        "baseline_compared_not_selected",
    ]
    assert execution["attempts"][0]["failure_category"] == "selector_failed_safely"
    assert all(event.payload.get("model") != "discarded-attempt" for event in events)


def test_simple_agent_does_not_fallback_for_generic_model_failure(
    execution_store, monkeypatch, tmp_path
):
    frame = _wide_auto_policy_frame(seed=43)
    run_id = _simple_auto_run(execution_store)
    calls = []

    def model_failure(*args, **kwargs):
        calls.append(kwargs["feature_selection_config"]["method"])
        raise RuntimeError("all candidate models failed")

    context = core_execution_service.CoreExecutionContext(
        **{
            **_execution_context(frame, tmp_path / "auto-policy-model-error", execution_store).__dict__,
            "training_function": model_failure,
        }
    )
    with execution_store.factory() as db:
        with pytest.raises(RuntimeError, match="all candidate models failed"):
            core_execution_service.execute_training(
                execution_store.session_id,
                {
                    "target_column": "label",
                    "task_type": "classification",
                    "model_selection": ["LogisticRegression"],
                    "cv_folds": 2,
                    "tuning_enabled": False,
                },
                db,
                run_id=run_id,
                user_id=execution_store.owner_id,
                context=context,
            )
    assert calls == ["univariate_test"]


def test_simple_agent_records_baseline_after_all_selector_fallbacks_fail(
    execution_store, monkeypatch, tmp_path
):
    _install_fast_real_candidate(monkeypatch)
    frame = _wide_auto_policy_frame(seed=44)
    run_id = _simple_auto_run(execution_store)
    original_run_training = core_execution_service.run_training_evaluation
    calls = []

    def fail_selector_attempts(*args, **kwargs):
        config = kwargs["trainer_options"].get("feature_selection_config")
        method = config["method"] if config else "baseline"
        calls.append(method)
        if method != "baseline":
            raise trainer.AutoPolicySelectorFailure(
                method,
                "fit",
                trainer.FeatureSelectionError("synthetic typed selector failure"),
            )
        return original_run_training(*args, **kwargs)

    monkeypatch.setattr(core_execution_service, "run_training_evaluation", fail_selector_attempts)
    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=_execution_context(frame, tmp_path / "auto-policy-baseline-fallback", execution_store),
        )

    execution = result["feature_selection_execution"]
    assert calls == ["univariate_test", "variance_filter", "baseline"]
    assert execution["outcome"] == "baseline_after_selection_failures"
    assert execution["effective"]["applied"] is False
    assert execution["effective"]["method"] is None
    assert [attempt["status"] for attempt in execution["attempts"]] == [
        "selector_failed",
        "selector_failed",
        "baseline_used",
    ]
    assert result["feature_selection"] == {"enabled": False}


def test_canonical_configuration_is_accepted_by_core_execution_service(
    execution_store, monkeypatch, tmp_path
):
    _install_fast_real_candidate(monkeypatch)
    frame = _fixture_frame()
    run_id = _run(execution_store)
    options = adapt_tool_arguments(
        {
            "target_column": "label",
            "task_type": "classification",
            "model_selection": ["LogisticRegression"],
            "cv_folds": 2,
            "tuning_enabled": False,
        }
    )
    configuration = validate_execution_configuration(
        execution_store.session_id,
        options,
        frame,
    )
    assert isinstance(configuration, ExecutionConfiguration)

    with execution_store.factory() as db:
        result = core_execution_service.execute_training_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=_execution_context(
                frame, tmp_path / "canonical-session", execution_store
            ),
        )

        assert result["best_model"] == "dummy_classifier"
        assert result["task_type"] == "classification"
        assert "training_controls" in result
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))
        assert experiment.config_json["target"] == "label"
        assert experiment.config_json["task_type"] == "classification"
        assert experiment.config_json["execution_provenance_id"] is None


def test_sfs_resolved_selection_is_saved_with_the_provenance_link(
    execution_store, monkeypatch, tmp_path
):
    _install_fast_real_candidate(monkeypatch)
    frame = _fixture_frame()
    run_id = _run(execution_store)
    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "feature_selection": {"method": "sfs", "top_k": 1, "direction": "forward"},
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=_execution_context(frame, tmp_path / "sfs-session", execution_store),
        )
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))
        resolved = experiment.config_json["feature_selection_result"]
        assert resolved["method"] == "sfs"
        assert resolved["configuration"]["direction"] == "forward"
        assert resolved["configuration"]["inner_cv_folds"] == 2
        assert resolved["selected_feature_names"] == result["feature_selection"]["selected_feature_names"]
        assert resolved["sfs_run_telemetry"]["actual_estimator_fits"] > 0


def test_training_cancellation_does_not_register_a_model(
    execution_store, monkeypatch, tmp_path
):
    run_id = _run(execution_store)

    def cancel_during_training(*_args, **_kwargs):
        raise trainer.TrainingCancelled("cancelled at a safe checkpoint")

    monkeypatch.setattr(core_execution_service.trainer_mod, "train_and_evaluate", cancel_during_training)
    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {"target_column": "label", "task_type": "classification"},
            db,
            run_id=run_id,
            context=_execution_context(_fixture_frame(), tmp_path / "session", execution_store),
        )
        assert result["status"] == "cancelled"
        assert db.scalar(select(Experiment).where(Experiment.run_id == run_id)) is None
        events = list(
            db.scalars(
                select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.sequence)
            )
        )
        assert [item.event_type for item in events] == [
            "training.started",
            "training.cancelled",
        ]


def test_service_rejects_an_unowned_session_before_loading_data(
    execution_store, tmp_path
):
    run_id = _run(execution_store)
    loaded = []
    context = core_execution_service.CoreExecutionContext(
        dataset_loader=lambda *_args: loaded.append(True),
        session_dir=tmp_path / "session",
        check_cancellation=lambda _run_id: None,
    )
    with execution_store.factory() as db:
        with pytest.raises(PermissionError, match="session does not belong"):
            core_execution_service.execute_training(
                execution_store.session_id,
                {"target_column": "label"},
                db,
                run_id=run_id,
                user_id="another-user",
                context=context,
            )
    assert loaded == []


def test_report_artifact_failure_keeps_confirmed_model_outcome(
    execution_store, monkeypatch, tmp_path
):
    _install_fast_real_candidate(monkeypatch)
    frame = _fixture_frame()
    run_id = _run(execution_store)
    session_dir = tmp_path / "session"
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    monkeypatch.setattr(core_execution_service.settings, "REPORT_DIR", report_dir)

    def render_report(*, task_id, **_kwargs):
        output = report_dir / f"{task_id}.pdf"
        output.write_bytes(b"%PDF-1.4\nfixture\n")
        return output

    monkeypatch.setattr(core_execution_service.standard_report_service, "generate_report", render_report)

    with execution_store.factory() as db:
        training_result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=_execution_context(frame, session_dir, execution_store),
        )
        assert training_result["best_model"] == "dummy_classifier"

        report_inputs = {
            "data": {"rows": len(frame), "columns": len(frame.columns)},
            "eda": {"summary": {}, "figures": {}},
            "operations": [],
            "training": training_result,
            "task_type": "classification",
            "target_column": "label",
        }
        successful_report = core_execution_service.generate_and_register_report(
            db,
            session_id=execution_store.session_id,
            run_id=run_id,
            report_mode="standard",
            storage_id="report-storage-success",
            user_id=execution_store.owner_id,
            report_inputs=report_inputs,
            emit_events=True,
            cancellation_check=lambda _run_id: None,
        )
        assert successful_report["status"] == "success"
        assert successful_report["artifact_registered"] is True
        registered_report = db.scalar(
            select(Artifact).where(
                Artifact.session_id == execution_store.session_id,
                Artifact.artifact_type == "report",
            )
        )
        assert registered_report.meta["run_id"] == run_id
        assert Path(registered_report.file_path).is_file()

        def reject_artifact(*_args, **_kwargs):
            raise RuntimeError("artifact store unavailable")

        report_result = core_execution_service.generate_and_register_report(
            db,
            session_id=execution_store.session_id,
            run_id=run_id,
            report_mode="standard",
            storage_id="report-storage-failure",
            user_id=execution_store.owner_id,
            report_inputs=report_inputs,
            emit_events=True,
            artifact_creator=reject_artifact,
            cancellation_check=lambda _run_id: None,
        )

        assert report_result["status"] == "failed"
        assert report_result["artifact_registered"] is False
        assert db.scalar(select(ModelVersion).join(Experiment).where(Experiment.run_id == run_id))
        assert len(
            list(
                db.scalars(
                    select(Artifact).where(
                        Artifact.session_id == execution_store.session_id
                    )
                )
            )
        ) == 1
        # The run orchestrator receives the failed report result and decides
        # whether the final status is partially_completed.
        assert db.get(AnalysisRun, run_id).status == "running"


def test_non_auto_run_records_shadow_without_applying_it(
    execution_store, monkeypatch, tmp_path
):
    """P0: production caller records Shadow when Auto does not apply."""
    import json

    import joblib

    _install_fast_real_candidate(monkeypatch)
    frame = _wide_auto_policy_frame(seed=45)
    # No Simple Agent config: Auto policy must not apply, Shadow must record.
    run_id = _run(execution_store)
    session_dir = tmp_path / "shadow-production"
    saved_state = {}
    context = core_execution_service.CoreExecutionContext(
        **{
            **_execution_context(frame, session_dir, execution_store).__dict__,
            "load_state": lambda _session_id: {"feature_selection_execution": {"stale": True}},
            "save_state": lambda _session_id, value: saved_state.update(value),
        }
    )

    with execution_store.factory() as db:
        result = core_execution_service.execute_training(
            execution_store.session_id,
            {
                "target_column": "label",
                "task_type": "classification",
                "model_selection": ["LogisticRegression"],
                "cv_folds": 2,
                "tuning_enabled": False,
            },
            db,
            run_id=run_id,
            user_id=execution_store.owner_id,
            context=context,
        )
        experiment = db.scalar(select(Experiment).where(Experiment.run_id == run_id))
        model = db.scalar(select(ModelVersion).where(ModelVersion.experiment_id == experiment.id))

    shadow = result["feature_selection_shadow"]
    assert shadow["status"] == "resolved"
    assert shadow["applied"] is False
    assert shadow["policy_rule_id"] == "R4"
    assert shadow["decision_reason"]
    assert shadow["config"]["method"] == "univariate_test"
    assert shadow["dataset_fingerprint"]["status"] == "available"
    assert shadow["dataset_fingerprint"]["sha256"]
    assert shadow["original_feature_mapping"]["available"] is True
    assert "fallback_attempts" not in shadow
    assert "benchmark_reference" not in shadow
    # Nothing was applied: no selector in the summary or the pipeline, and no
    # Auto execution record (the stale one must not survive in state).
    assert result["feature_selection"] == {"enabled": False}
    assert "feature_selection_execution" not in result
    assert saved_state["feature_selection_shadow"] == shadow
    assert "feature_selection_execution" not in saved_state
    assert model.metrics_json["feature_selection_shadow"] == shadow
    assert experiment.config_json["feature_selection_shadow"] == shadow
    bundle = joblib.load(model.artifact_uri)
    assert bundle["feature_selection_shadow"] == shadow
    assert "feature_selection" not in bundle["pipeline"].named_steps
    results_json = json.loads((session_dir / "training_results.json").read_text(encoding="utf-8"))
    assert results_json["feature_selection_shadow"] == shadow
