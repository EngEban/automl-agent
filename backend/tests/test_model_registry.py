"""Focused tests for AnalysisRun-aware model registry persistence."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pandas as pd
from pathlib import Path

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import configure_mappers, sessionmaker
from sqlalchemy.pool import StaticPool
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from app.api.routes import model_registry as model_registry_routes
from app.agents.pipeline_agent import executor
from app.core.preprocessing import IntelligentPreprocessor
from app.db.base import Base
from app.db.crud import next_model_version
from app.db.models import AnalysisRun, Experiment, ModelVersion, Session as DatasetSession, User
from app.services import model_registry as model_registry_service


def _training_result() -> dict:
    return {
        "best_model": object(),
        "target_encoder": LabelEncoder().fit(["class-a", "class-b"]),
        "best_model_name": "RandomForest",
        "best_score": 0.91,
        "metric": "F1_Weighted",
        "selection_metric": "F1_Weighted",
        "cv_selection_score": 0.91,
        "metric_names": ["Accuracy", "F1_Weighted"],
        "results": [{"model": "RandomForest", "F1_Weighted": 0.91}],
        "evaluation": {
            "available": True,
            "method": "stratified_holdout",
            "test_size": 0.2,
            "test_rows": 10,
            "random_state": 42,
            "metrics": {"F1_Weighted": 0.8},
        },
        "final_test_metrics": {"F1_Weighted": 0.8},
        "tuning_params": {"n_estimators": 20},
    }


def _patch_training(monkeypatch, tmp_path, *, run):
    # user_id mirrors the real Session model: artifact signing binds the
    # sidecar metadata to the session owner (M2 owner binding).
    session = SimpleNamespace(id="session-1", target_column="target", user_id="user-1")
    db = Mock()
    db.saved_artifacts = []
    db.training_result = _training_result()
    X = pd.DataFrame({"feature": [float(value) for value in range(60)]})
    y = pd.Series([0, 1] * 30, name="target")

    monkeypatch.setattr(executor, "_session_dir", lambda _: tmp_path)
    monkeypatch.setattr(
        executor,
        "_load_raw",
        lambda *_: pd.DataFrame({"feature": [float(value) for value in range(60)], "target": [0, 1] * 30}),
    )
    monkeypatch.setattr(executor, "get_session", lambda *_: session)
    monkeypatch.setattr(executor, "get_run", lambda *_: run)
    monkeypatch.setattr(
        executor.core_execution_service,
        "record_effective_configuration",
        lambda *_args, **_kwargs: "execution-test",
    )
    monkeypatch.setattr(executor, "_check_run_cancellation", lambda *_: None)
    monkeypatch.setattr(executor, "emit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        executor.prep_mod,
        "prepare_xy_for_training",
        lambda *_: (X, y, []),
    )
    monkeypatch.setattr(executor.prep_mod, "build_preprocessor", lambda *_: (object(), []))
    monkeypatch.setattr(
        executor.trainer_mod,
        "train_and_evaluate",
        lambda *_args, **_kwargs: db.training_result,
    )
    monkeypatch.setattr(executor, "_load_state", lambda _: {})
    monkeypatch.setattr(executor, "_save_state", lambda *_: None)
    monkeypatch.setattr(executor, "next_model_version", lambda *_args, **_kwargs: 1)
    monkeypatch.setattr(executor, "update_session", lambda *_args, **_kwargs: None)
    def fake_dump(artifact, path):
        db.saved_artifacts.append((artifact, path))
        Path(path).write_bytes(b"test-artifact")

    monkeypatch.setattr(executor.joblib, "dump", fake_dump)
    return db, session


def test_training_registers_against_actual_run_and_session(monkeypatch, tmp_path) -> None:
    run = SimpleNamespace(id="run-actual", session_id="session-1")
    db, session = _patch_training(monkeypatch, tmp_path, run=run)
    from app.core.model_catalog import get_estimator_spec

    db.training_result["best_model"] = Pipeline([
        ("model", get_estimator_spec("classification.random_forest").factory())
    ])
    experiment = SimpleNamespace(id="experiment-1")
    experiment_call = {}
    model_version_call = {}
    version_request = {}

    def fake_create_experiment(_db, **kwargs):
        experiment_call.update(kwargs)
        return experiment

    def fake_create_model_version(_db, **kwargs):
        model_version_call.update(kwargs)
        return SimpleNamespace(id="model-version-1")

    monkeypatch.setattr(executor, "create_experiment", fake_create_experiment)
    monkeypatch.setattr(executor, "create_model_version", fake_create_model_version)
    monkeypatch.setattr(
        executor,
        "next_model_version",
        lambda _db, **kwargs: version_request.update(kwargs) or 3,
    )

    result = executor._tool_train_models(
        session.id,
        {"task_type": "classification"},
        db,
        run_id=run.id,
    )

    assert result["best_model"] == "RandomForest"
    assert experiment_call["run_id"] == run.id
    assert experiment_call["session_id"] == session.id
    assert experiment_call["commit"] is False
    assert model_version_call["experiment_id"] == experiment.id
    assert model_version_call["version"] == 3
    assert version_request == {
        "session_id": session.id,
        "model_name": "RandomForest",
        "task_type": "classification",
        "target_column": "target",
    }
    assert model_version_call["commit"] is False
    assert model_version_call["artifact_uri"].endswith("best_model.pkl")
    assert model_version_call["schema_json"] == {"feature": "float64"}
    assert model_version_call["metrics_json"]["results"]
    assert model_version_call["metrics_json"]["cv_selection_score"] == 0.91
    assert model_version_call["metrics_json"]["selection_metric"] == "F1_Weighted"
    assert model_version_call["metrics_json"]["evaluation"]["metrics"]["F1_Weighted"] == 0.8
    assert model_version_call["metrics_json"]["final_test_metrics"]["F1_Weighted"] == 0.8
    assert result["cv_selection_score"] == 0.91
    assert result["selection_metric"] == "F1_Weighted"
    assert result["evaluation"]["method"] == "stratified_holdout"
    assert result["final_test_metrics"]["F1_Weighted"] == 0.8
    assert model_version_call["parameters_json"] == {"n_estimators": 20}
    saved_bundle, saved_path = next(
        (artifact, path)
        for artifact, path in db.saved_artifacts
        if str(path).endswith("best_model.pkl")
    )
    assert saved_path == (
        tmp_path
        / "training_runs"
        / hashlib.sha256(run.id.encode("utf-8")).hexdigest()
        / "best_model.pkl"
    )
    assert saved_bundle["artifact_format_version"] == 1
    assert saved_bundle["pipeline"] is db.training_result["best_model"]
    assert list(saved_bundle["target_encoder"].classes_) == ["class-a", "class-b"]
    assert saved_bundle["task_type"] == "classification"
    assert saved_bundle["input_columns"] == ["feature"]
    assert saved_bundle["model_manifest"]["estimator_id"] == "classification.random_forest"
    assert model_version_call["metrics_json"]["artifact_metadata"]["artifact_format_version"] == 1
    assert model_version_call["metrics_json"]["artifact_metadata"]["model_manifest"] == saved_bundle["model_manifest"]
    assert model_version_call["artifact_uri"] == str(saved_path)
    db.commit.assert_called_once_with()


def test_training_persists_date_like_object_metadata_from_fitted_preprocessor(
    monkeypatch, tmp_path
):
    run = SimpleNamespace(id="run-date-schema", session_id="session-1")
    db, session = _patch_training(monkeypatch, tmp_path, run=run)
    X = pd.DataFrame({
        "event_date": [
            "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04",
        ],
        "description": ["alpha", "beta", "alpha", "gamma"],
    })
    y = pd.Series([0, 1, 0, 1], name="target")
    pipeline = Pipeline([
        ("prep", IntelligentPreprocessor(list(X.columns))),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])
    pipeline.fit(X, y)
    assert pipeline.named_steps["prep"].date_columns_ == ["event_date"]
    db.training_result["best_model"] = pipeline
    workflow = SimpleNamespace(
        detect_target_column=lambda _frame, explicit_target=None: {
            "status": "selected",
            "selected": explicit_target,
            "candidates": [],
        },
        prepare_training_data=lambda *_args, **_kwargs: SimpleNamespace(
            X=X,
            y=y,
            preprocessor=pipeline.named_steps["prep"],
            preprocessing_config={},
            preprocessing_operations=[],
        )
    )
    monkeypatch.setattr(executor, "TabularWorkflow", lambda: workflow)
    monkeypatch.setattr(
        executor, "create_experiment", lambda *_args, **_kwargs: SimpleNamespace(id="experiment-date")
    )
    registered = {}
    monkeypatch.setattr(
        executor,
        "create_model_version",
        lambda _db, **kwargs: registered.update(kwargs) or SimpleNamespace(id="model-date"),
    )

    executor._tool_train_models(
        session.id,
        {"task_type": "classification"},
        db,
        run_id=run.id,
    )

    assert registered["schema_json"] == {
        "__melyron_schema_version__": 2,
        "__melyron_features__": {
            "event_date": "object",
            "description": "object",
        },
        "__melyron_feature_metadata__": {
            "event_date": {"logical_type": "date_like"},
        },
    }
    assert "2024-01-01" not in repr(registered["schema_json"])


def test_feature_selection_configuration_and_results_are_persisted(monkeypatch, tmp_path):
    run = SimpleNamespace(id="run-feature-selection", session_id="session-1")
    db, session = _patch_training(monkeypatch, tmp_path, run=run)
    db.training_result["feature_selection"] = {
        "enabled": True,
        "method": "mutual_information",
        "configuration": {"top_k": 1, "min_features": 1},
        "fit_partition": "training_partition_excluding_holdout",
        "fit_rows": 40,
        "original_source_features": 1,
        "input_features": 1,
        "retained_features": 1,
        "selected_feature_names": ["num__feature"],
        "selected_features": [{
            "name": "num__feature", "source_feature": "feature", "score": 0.8, "rank": 1,
        }],
        "excluded_features": [],
        "cross_validation_folds": [],
    }
    captured_training = {}
    monkeypatch.setattr(
        executor.trainer_mod,
        "train_and_evaluate",
        lambda *_args, **kwargs: captured_training.update(kwargs) or db.training_result,
    )
    model_version_call = {}
    monkeypatch.setattr(
        executor, "create_experiment",
        lambda *_args, **kwargs: SimpleNamespace(id="experiment-feature-selection"),
    )
    monkeypatch.setattr(
        executor, "create_model_version",
        lambda _db, **kwargs: model_version_call.update(kwargs) or SimpleNamespace(id="version-1"),
    )

    result = executor._tool_train_models(
        session.id,
        {
            "task_type": "classification",
            "feature_selection": {"method": "mutual_information", "top_k": 1},
            "preprocessing": {"numeric_imputation": "mean", "scaling": "automatic"},
        },
        db,
        run_id=run.id,
    )

    assert captured_training["feature_selection_config"] == {
        "method": "mutual_information", "top_k": 1, "min_features": 1,
    }
    assert captured_training["preprocessing_config"] == {
        "numeric_imputation": "mean", "scaling": "automatic",
    }
    assert result["feature_selection"]["selected_feature_names"] == ["num__feature"]
    assert model_version_call["metrics_json"]["feature_selection"] == result["feature_selection"]
    bundle = next(value for value, path in db.saved_artifacts if str(path).endswith("best_model.pkl"))
    assert bundle["artifact_format_version"] == 1
    assert bundle["feature_selection"] == result["feature_selection"]
    assert bundle["preprocessing_config"] == captured_training["preprocessing_config"]
    saved_results = json.loads((tmp_path / "training_results.json").read_text(encoding="utf-8"))
    assert saved_results["feature_selection"]["method"] == "mutual_information"


@pytest.mark.parametrize(
    ("run_id", "run", "message"),
    [
        (None, None, "explicit AnalysisRun context"),
        ("missing-run", None, "was not found"),
        (
            "other-run",
            SimpleNamespace(id="other-run", session_id="other-session"),
            "does not belong",
        ),
    ],
)
def test_invalid_run_context_does_not_register_experiment(
    monkeypatch,
    tmp_path,
    run_id,
    run,
    message,
) -> None:
    db, session = _patch_training(monkeypatch, tmp_path, run=run)
    create_experiment = Mock()
    monkeypatch.setattr(executor, "create_experiment", create_experiment)

    with pytest.raises(ValueError, match=message):
        executor._tool_train_models(session.id, {}, db, run_id=run_id)

    create_experiment.assert_not_called()


def test_registry_persistence_failure_is_returned_as_tool_error(monkeypatch, tmp_path) -> None:
    run = SimpleNamespace(id="run-actual", session_id="session-1")
    db, session = _patch_training(monkeypatch, tmp_path, run=run)
    monkeypatch.setattr(
        executor,
        "create_experiment",
        lambda *_args, **_kwargs: SimpleNamespace(id="experiment-1"),
    )
    monkeypatch.setattr(
        executor,
        "create_model_version",
        Mock(side_effect=RuntimeError("registry insert failed")),
    )

    result = executor.execute_tool(
        session.id,
        "train_models",
        {"task_type": "classification"},
        db,
        run_id=run.id,
    )

    assert result["ok"] is False
    assert result["error_type"] == "ModelRegistryPersistenceError"
    assert "Model Registry persistence failed" in result["error"]
    db.rollback.assert_called_once_with()


def test_execute_tool_passes_run_context_without_changing_tool_arguments(monkeypatch) -> None:
    captured = {}

    def fake_train(session_id, arguments, db, run_id=None):
        captured.update(
            session_id=session_id,
            arguments=arguments,
            db=db,
            run_id=run_id,
        )
        return {"status": "trained"}

    monkeypatch.setitem(executor._DISPATCH, "train_models", fake_train)
    # crud no longer swallows programming errors (CR2-09); a stub DB
    # must answer get() like a real session with no such row.
    db = SimpleNamespace(get=lambda *_a: None, rollback=lambda: None)
    arguments = {"task_type": "classification"}

    result = executor.execute_tool(
        "session-1",
        "train_models",
        arguments,
        db,
        run_id="run-actual",
    )

    assert result == {"ok": True, "tool": "train_models", "status": "trained"}
    assert captured == {
        "session_id": "session-1",
        "arguments": arguments,
        "db": db,
        "run_id": "run-actual",
    }


@pytest.fixture
def model_registry_store():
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
    with factory() as db:
        owner = User(email="registry-owner@example.test", hashed_password="test")
        other = User(email="registry-other@example.test", hashed_password="test")
        db.add_all([owner, other])
        db.flush()
        owner_session = DatasetSession(
            user_id=owner.id,
            name="Owner training data",
            source_type="upload",
            source_path="private-owner-source.csv",
        )
        other_session = DatasetSession(
            user_id=other.id,
            name="Other private data",
            source_type="upload",
            source_path="private-other-source.csv",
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
    try:
        yield store
    finally:
        engine.dispose()


def _add_registry_version(
    db,
    *,
    session_id: str,
    owner_id: str,
    version: int = 1,
    model_name: str = "RandomForest",
    experiment_name: str = "Training experiment",
    artifact_uri: str = "missing-model.pkl",
    config: object | None = None,
    schema: object | None = None,
    metrics: object | None = None,
    parameters: object | None = None,
):
    run = AnalysisRun(
        session_id=session_id,
        requested_by=owner_id,
        status="succeeded",
        config_json={},
        created_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
    )
    db.add(run)
    db.flush()
    experiment = Experiment(
        run_id=run.id,
        session_id=session_id,
        name=experiment_name,
        config_json=config if config is not None else {"task_type": "classification", "target": "label"},
    )
    db.add(experiment)
    db.flush()
    model = ModelVersion(
        experiment_id=experiment.id,
        version=version,
        model_name=model_name,
        artifact_uri=artifact_uri,
        schema_json=schema if schema is not None else {"feature": "float64"},
        metrics_json=metrics if metrics is not None else {"best_score": 0.9, "metric": "F1_Weighted"},
        parameters_json=parameters if parameters is not None else {"n_estimators": 20},
        created_at=datetime(2026, 3, version, tzinfo=timezone.utc),
    )
    db.add(model)
    db.flush()
    return model, experiment, run


def test_model_registry_listing_is_owner_scoped_ordered_filtered_and_paginated(model_registry_store):
    with model_registry_store.factory() as db:
        experiment_run = AnalysisRun(
            session_id=model_registry_store.session_id,
            requested_by=model_registry_store.owner_id,
            status="succeeded",
            config_json={},
        )
        db.add(experiment_run)
        db.flush()
        experiment = Experiment(
            run_id=experiment_run.id,
            session_id=model_registry_store.session_id,
            name="Classification experiment",
            config_json={"task_type": "classification", "target": "label"},
        )
        db.add(experiment)
        db.flush()
        for version in (1, 2):
            db.add(ModelVersion(
                experiment_id=experiment.id,
                version=version,
                model_name="RandomForest",
                artifact_uri="missing.pkl",
                schema_json={"feature": "float64"},
                metrics_json={"best_score": 0.8 + version / 100, "metric": "F1_Weighted"},
                parameters_json={},
                created_at=datetime(2026, 3, version, tzinfo=timezone.utc),
            ))
        _add_registry_version(
            db,
            session_id=model_registry_store.other_session_id,
            owner_id=model_registry_store.other_id,
            model_name="PrivateEstimator",
        )
        db.commit()

        first = model_registry_service.list_model_registry(
            db,
            model_registry_store.owner_id,
            page=1,
            page_size=1,
            search="Random",
            task_type="classification",
            sort_by="version",
            sort_order="desc",
        )
        second = model_registry_service.list_model_registry(
            db,
            model_registry_store.owner_id,
            page=2,
            page_size=1,
            search="Random",
            task_type="classification",
            sort_by="version",
            sort_order="desc",
        )

    assert first.total == 2
    assert first.total_pages == 2
    assert first.has_more is True
    assert first.items[0].version == 2
    assert second.items[0].version == 1
    assert first.items[0].version_count == second.items[0].version_count == 2
    assert first.items[0].experiment_id == second.items[0].experiment_id
    assert first.items[0].dataset_name == "Owner training data"
    assert first.items[0].task_type == "classification"
    assert first.items[0].artifact_available is False
    assert "PrivateEstimator" not in {item.model_name for item in first.items + second.items}


def test_model_registry_can_filter_to_the_exact_owned_run(model_registry_store):
    with model_registry_store.factory() as db:
        _first, _first_experiment, selected_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            model_name="SelectedRunModel",
        )
        _second, _second_experiment, _other_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            model_name="DifferentRunModel",
        )
        _private, _private_experiment, private_run = _add_registry_version(
            db,
            session_id=model_registry_store.other_session_id,
            owner_id=model_registry_store.other_id,
            model_name="PrivateRunModel",
        )
        db.commit()

        result = model_registry_service.list_model_registry(
            db,
            model_registry_store.owner_id,
            run_id=str(selected_run.id),
            page=1,
            page_size=100,
        )
        inaccessible = model_registry_service.list_model_registry(
            db,
            model_registry_store.owner_id,
            run_id=str(private_run.id),
            page=1,
            page_size=100,
        )

    assert result.total == 1
    assert [item.model_name for item in result.items] == ["SelectedRunModel"]
    assert result.items[0].run_id == str(selected_run.id)
    assert inaccessible.total == 0
    assert inaccessible.items == []


def test_model_registry_can_filter_to_an_exact_owned_session(model_registry_store):
    with model_registry_store.factory() as db:
        _owned, _owned_experiment, _owned_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            model_name="OwnedDatasetModel",
        )
        _private, _private_experiment, _private_run = _add_registry_version(
            db,
            session_id=model_registry_store.other_session_id,
            owner_id=model_registry_store.other_id,
            model_name="PrivateDatasetModel",
        )
        db.commit()

        owned = model_registry_service.list_model_registry(
            db,
            model_registry_store.owner_id,
            session_id=model_registry_store.session_id,
            page=1,
            page_size=100,
        )
        foreign = model_registry_service.list_model_registry(
            db,
            model_registry_store.owner_id,
            session_id=model_registry_store.other_session_id,
            page=1,
            page_size=100,
        )

    assert owned.total == 1
    assert [item.model_name for item in owned.items] == ["OwnedDatasetModel"]
    assert all(item.session_id == model_registry_store.session_id for item in owned.items)
    assert foreign.total == 0
    assert foreign.items == []


def test_authenticated_registry_route_returns_the_typed_owner_page(model_registry_store):
    with model_registry_store.factory() as db:
        _model, _experiment, run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            model_name="RouteEstimator",
        )
        db.commit()
        response = model_registry_routes.list_registered_models(
            db,
            SimpleNamespace(id=model_registry_store.owner_id),
            page=1,
            page_size=10,
            run_id=run.id,
            session_id=model_registry_store.session_id,
            search="Route",
            task_type="classification",
            sort_by="created_at",
            sort_order="desc",
        )
    assert response.total == 1
    assert response.items[0].model_name == "RouteEstimator"
    assert response.items[0].run_id == str(run.id)
    assert response.items[0].session_id == model_registry_store.session_id
    assert response.items[0].artifact_available is False


def test_model_registry_details_sanitize_metadata_and_report_contained_artifact_availability(
    model_registry_store, monkeypatch, tmp_path
):
    storage_root = tmp_path / "storage"
    model_dir = storage_root / "sessions" / model_registry_store.session_id
    model_dir.mkdir(parents=True)
    artifact = model_dir / "model.pkl"
    artifact.write_bytes(b"existing synthetic model artifact")
    monkeypatch.setattr(model_registry_service.settings, "STORAGE_DIR", storage_root)

    with model_registry_store.factory() as db:
        model, _experiment, _run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            artifact_uri=str(artifact),
            config={
                "task_type": "classification",
                "target": "label",
                "api_key": "must-not-be-returned",
                "feature_selection": {"method": "mutual_information", "top_k": 3, "password": "hidden"},
                "preprocessing_config": {"scaling": "standard", "api_key": "hidden"},
                "training_controls": {"cv_folds": 4, "token": "hidden"},
            },
            schema={
                "__melyron_schema_version__": 2,
                "__melyron_features__": {
                    "feature": "float64",
                    "event_date": "object",
                    "internal_path": "C:\\private\\data.csv",
                },
                "__melyron_feature_metadata__": {
                    "event_date": {"logical_type": "date_like"},
                    "internal_path": {"logical_type": "date_like"},
                    "unregistered": {"logical_type": "date_like"},
                },
            },
            metrics={
                "best_score": 0.93,
                "metric": "F1_Weighted",
                "results": [
                    {"model": "RandomForest", "Accuracy": 0.81, "F1_Weighted": 0.82},
                ],
                "cv_selection_score": 0.93,
                "selection_metric": "F1_Weighted",
                "loading_metadata": {"source_path": "C:\\private\\data.csv"},
                "evaluation": {
                    "available": True,
                    "method": "stratified_holdout",
                    "test_size": 0.2,
                    "test_rows": 10,
                    "random_state": 42,
                    "metrics": {"Accuracy": 0.79, "F1_Weighted": 0.9},
                },
                "final_test_metrics": {"Accuracy": 0.79, "F1_Weighted": 0.9},
            },
            parameters={"n_estimators": 40, "credential": "not-public"},
        )
        db.commit()
        detail = model_registry_routes.get_registered_model(
            model.id, db, SimpleNamespace(id=model_registry_store.owner_id)
        )

    assert detail is not None
    assert detail.artifact_available is True
    assert detail.feature_schema == {"feature": "float64", "event_date": "object"}
    assert detail.feature_metadata["event_date"].logical_type == "date_like"
    assert detail.metrics["best_score"] == 0.93
    assert detail.metrics["results"][0]["F1_Weighted"] == 0.82
    assert detail.metrics["evaluation"]["metrics"]["F1_Weighted"] == 0.9
    assert detail.metrics["final_test_metrics"]["Accuracy"] == 0.79
    assert "loading_metadata" not in detail.metrics
    assert detail.training_configuration["task_type"] == "classification"
    assert "api_key" not in detail.training_configuration
    assert detail.training_configuration["feature_selection"] == {
        "method": "mutual_information", "top_k": 3,
    }
    assert detail.training_configuration["preprocessing_config"] == {"scaling": "standard"}
    assert detail.training_configuration["training_controls"] == {"cv_folds": 4}
    assert detail.hyperparameters == {"n_estimators": 40}
    assert detail.bundle_format_version is None
    assert not hasattr(detail, "artifact_uri")
    assert "private" not in repr(detail).lower()


def test_model_family_history_spans_runs_without_changing_persisted_versions(model_registry_store):
    with model_registry_store.factory() as db:
        first, _first_experiment, first_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            version=1,
            model_name="RandomForest",
            experiment_name="First training run",
            metrics={"best_score": 0.81, "metric": "F1_Weighted"},
        )
        second, _second_experiment, second_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            version=2,
            model_name="RandomForest",
            experiment_name="Second training run",
            metrics={"best_score": 0.94, "metric": "F1_Weighted"},
        )
        other_target, _other_experiment, _other_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            version=1,
            model_name="RandomForest",
            config={"task_type": "classification", "target": "other_label"},
        )
        first.lifecycle_status = "archived"
        db.commit()

        detail = model_registry_service.get_model_registry_detail(
            db, model_registry_store.owner_id, str(first.id)
        )
        assert next_model_version(
            db,
            session_id=model_registry_store.session_id,
            model_name="RandomForest",
            task_type="classification",
            target_column="label",
        ) == 3
        assert next_model_version(
            db,
            session_id=model_registry_store.session_id,
            model_name="RandomForest",
            task_type="classification",
            target_column="other_label",
        ) == 2

    assert detail is not None
    assert detail.lifecycle_status == "archived"
    assert detail.version_count == 2
    assert [version.id for version in detail.versions] == [str(second.id), str(first.id)]
    assert [version.run_id for version in detail.versions] == [
        str(second_run.id),
        str(first_run.id),
    ]
    assert [version.metrics["best_score"] for version in detail.versions] == [0.94, 0.81]
    assert str(other_target.id) not in {version.id for version in detail.versions}


def test_model_lifecycle_promotes_replaces_archives_and_restores_without_losing_history(
    model_registry_store,
):
    first_artifact = "sessions/first-model.pkl"
    second_artifact = "sessions/second-model.pkl"
    first_metrics = {"best_score": 0.81, "metric": "F1_Weighted"}
    second_metrics = {"best_score": 0.94, "metric": "F1_Weighted"}

    with model_registry_store.factory() as db:
        first, _first_experiment, _first_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            version=1,
            model_name="RandomForest",
            artifact_uri=first_artifact,
            metrics=first_metrics,
        )
        second, _second_experiment, _second_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            version=2,
            model_name="RandomForest",
            artifact_uri=second_artifact,
            metrics=second_metrics,
        )
        db.commit()

        promoted_first = model_registry_service.promote_model_version(
            db, model_registry_store.owner_id, str(first.id)
        )
        assert promoted_first is not None
        assert promoted_first.lifecycle_status == "production"
        assert db.get(ModelVersion, first.id).lifecycle_status == "production"

        promoted_second = model_registry_service.promote_model_version(
            db, model_registry_store.owner_id, str(second.id)
        )
        assert promoted_second is not None
        assert promoted_second.lifecycle_status == "production"
        assert db.get(ModelVersion, first.id).lifecycle_status == "candidate"
        assert db.get(ModelVersion, second.id).lifecycle_status == "production"

        archived = model_registry_service.archive_model_version(
            db, model_registry_store.owner_id, str(second.id)
        )
        assert archived is not None
        assert archived.lifecycle_status == "archived"
        assert db.get(ModelVersion, second.id).lifecycle_status == "archived"
        assert db.get(ModelVersion, second.id).artifact_uri == second_artifact
        assert db.get(ModelVersion, second.id).metrics_json == second_metrics

        with pytest.raises(
            model_registry_service.InvalidModelLifecycleTransition,
            match="restored before promotion",
        ):
            model_registry_service.promote_model_version(
                db, model_registry_store.owner_id, str(second.id)
            )

        restored = model_registry_service.restore_model_version(
            db, model_registry_store.owner_id, str(second.id)
        )
        assert restored is not None
        assert restored.lifecycle_status == "candidate"
        assert db.get(ModelVersion, second.id).lifecycle_status == "candidate"
        assert db.get(ModelVersion, first.id).lifecycle_status == "candidate"

        detail = model_registry_service.get_model_registry_detail(
            db, model_registry_store.owner_id, str(second.id)
        )

    assert detail is not None
    assert detail.version_count == 2
    assert {version.lifecycle_status for version in detail.versions} == {"candidate"}
    assert {version.metrics["best_score"] for version in detail.versions} == {0.81, 0.94}


def test_model_lifecycle_rejects_invalid_transitions_and_unauthorized_access(
    model_registry_store,
):
    with model_registry_store.factory() as db:
        model, _experiment, _run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
        )
        db.commit()

        archived = model_registry_service.archive_model_version(
            db, model_registry_store.owner_id, str(model.id)
        )
        assert archived is not None
        assert archived.lifecycle_status == "archived"

        with pytest.raises(
            model_registry_service.InvalidModelLifecycleTransition,
            match="already archived",
        ):
            model_registry_service.archive_model_version(
                db, model_registry_store.owner_id, str(model.id)
            )

        restored = model_registry_service.restore_model_version(
            db, model_registry_store.owner_id, str(model.id)
        )
        assert restored is not None
        assert restored.lifecycle_status == "candidate"

        with pytest.raises(
            model_registry_service.InvalidModelLifecycleTransition,
            match="Only archived",
        ):
            model_registry_service.restore_model_version(
                db, model_registry_store.owner_id, str(model.id)
            )

        with pytest.raises(HTTPException) as error:
            model_registry_routes.promote_registered_model(
                model.id,
                db,
                SimpleNamespace(id=model_registry_store.other_id),
            )
        assert error.value.status_code == 404


def test_active_only_registry_listing_excludes_archived_versions(model_registry_store):
    with model_registry_store.factory() as db:
        archived, _archived_experiment, _archived_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            model_name="ArchivedEstimator",
        )
        active, _active_experiment, _active_run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            model_name="ActiveEstimator",
        )
        archived.lifecycle_status = "archived"
        db.commit()

        all_versions = model_registry_service.list_model_registry(
            db, model_registry_store.owner_id, page_size=100
        )
        active_versions = model_registry_service.list_model_registry(
            db,
            model_registry_store.owner_id,
            page_size=100,
            active_only=True,
        )

    assert all_versions.total == 2
    assert active_versions.total == 1
    assert [item.id for item in active_versions.items] == [str(active.id)]


def test_concurrent_promotions_leave_one_promoted_version_in_a_postgresql_family():
    database_url = os.environ.get("MODEL_REGISTRY_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip(
            "Set MODEL_REGISTRY_TEST_DATABASE_URL to an explicitly dedicated PostgreSQL test database."
        )

    engine = create_engine(database_url, pool_pre_ping=True)
    if engine.dialect.name != "postgresql":
        engine.dispose()
        pytest.skip("The model lifecycle concurrency test requires PostgreSQL.")

    factory = sessionmaker(bind=engine, expire_on_commit=False)
    owner_id = None
    model_ids: list[str] = []
    try:
        Base.metadata.create_all(engine)
        with factory() as db:
            owner = User(
                email=f"model-registry-{uuid4()}@example.test",
                hashed_password="test",
            )
            db.add(owner)
            db.flush()
            owner_id = str(owner.id)
            dataset_session = DatasetSession(
                user_id=owner.id,
                name="Concurrent lifecycle data",
                source_type="upload",
                source_path="concurrency.csv",
            )
            db.add(dataset_session)
            db.flush()
            first, _first_experiment, _first_run = _add_registry_version(
                db,
                session_id=str(dataset_session.id),
                owner_id=owner_id,
                version=1,
                model_name="ConcurrentEstimator",
            )
            second, _second_experiment, _second_run = _add_registry_version(
                db,
                session_id=str(dataset_session.id),
                owner_id=owner_id,
                version=2,
                model_name="ConcurrentEstimator",
            )
            db.commit()
            model_ids = [str(first.id), str(second.id)]

        barrier = threading.Barrier(2)

        def promote(model_id: str):
            with factory() as db:
                barrier.wait(timeout=10)
                return model_registry_service.promote_model_version(
                    db, owner_id, model_id
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(promote, model_ids))

        assert all(outcome is not None for outcome in outcomes)
        with factory() as db:
            saved = [db.get(ModelVersion, model_id) for model_id in model_ids]
            assert sum(model.lifecycle_status == "production" for model in saved) == 1
            assert sum(model.lifecycle_status == "candidate" for model in saved) == 1
    finally:
        if owner_id is not None:
            with factory() as db:
                owner = db.get(User, owner_id)
                if owner is not None:
                    db.delete(owner)
                    db.commit()
        engine.dispose()


def test_model_artifact_download_is_owner_scoped_and_hides_storage_path(
    model_registry_store, monkeypatch, tmp_path
):
    storage_root = tmp_path / "storage"
    model_dir = storage_root / "sessions" / model_registry_store.session_id
    model_dir.mkdir(parents=True)
    artifact = model_dir / "model.pkl"
    artifact.write_bytes(b"synthetic model artifact")
    monkeypatch.setattr(model_registry_service.settings, "STORAGE_DIR", storage_root)

    with model_registry_store.factory() as db:
        model, _experiment, _run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            artifact_uri=str(artifact),
        )
        db.commit()

        response = model_registry_routes.download_registered_model_artifact(
            model.id, db, SimpleNamespace(id=model_registry_store.owner_id)
        )
        with pytest.raises(HTTPException) as exc_info:
            model_registry_routes.download_registered_model_artifact(
                model.id, db, SimpleNamespace(id=model_registry_store.other_id)
            )

    assert response.status_code == 200
    assert response.headers["content-disposition"].endswith(
        f'model_{model.id}.pkl"'
    )
    assert str(storage_root) not in response.headers["content-disposition"]
    assert exc_info.value.status_code == 404


def test_model_artifact_download_reports_missing_artifacts(model_registry_store, monkeypatch, tmp_path):
    monkeypatch.setattr(model_registry_service.settings, "STORAGE_DIR", tmp_path / "storage")
    with model_registry_store.factory() as db:
        model, _experiment, _run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            artifact_uri="missing.pkl",
        )
        db.commit()
        with pytest.raises(HTTPException) as exc_info:
            model_registry_routes.download_registered_model_artifact(
                model.id, db, SimpleNamespace(id=model_registry_store.owner_id)
            )
    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Model artifact is unavailable."


def test_model_registry_detail_hides_other_owners_and_deleted_parent_records(model_registry_store):
    with model_registry_store.factory() as db:
        model, experiment, _run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
        )
        db.commit()

        with pytest.raises(HTTPException) as exc_info:
            model_registry_routes.get_registered_model(
                model.id, db, SimpleNamespace(id=model_registry_store.other_id)
            )
        assert exc_info.value.status_code == 404
        assert exc_info.value.detail == "Model version not found."

        db.delete(experiment)
        db.commit()
        missing = model_registry_service.get_model_registry_detail(
            db, model_registry_store.owner_id, model.id
        )
    assert missing is None


def test_model_registry_handles_malformed_stored_metadata_without_crashing(model_registry_store):
    with model_registry_store.factory() as db:
        model, _experiment, _run = _add_registry_version(
            db,
            session_id=model_registry_store.session_id,
            owner_id=model_registry_store.owner_id,
            config=["malformed"],
            schema=["malformed"],
            metrics=["malformed"],
            parameters=["malformed"],
        )
        db.commit()
        detail = model_registry_service.get_model_registry_detail(
            db, model_registry_store.owner_id, model.id
        )
    assert detail is not None
    assert detail.task_type is None
    assert detail.target_column is None
    assert detail.feature_schema == {}
    assert detail.metrics == {}
    assert detail.training_configuration == {}
    assert detail.hyperparameters == {}
