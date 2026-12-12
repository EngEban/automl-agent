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


def _run(store, *, status: str = "running") -> str:
    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.session_id,
            requested_by=store.owner_id,
            status=status,
            config_json={},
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
