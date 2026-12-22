"""Focused coverage for the independent targetless run lifecycle."""
from __future__ import annotations

import copy
import hashlib
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core import model_catalog
from app.db.base import Base
from app.db.models import AnalysisRun, Artifact, Session as UserSession, User
from app.db.models import Session as DatasetSession
from app.schemas.execution_configuration import (
    TargetlessExecutionOptions,
)
from app.services.execution_configuration import validate_targetless_execution_configuration


class DeterministicTargetlessEstimator:
    """Test-only fake; this class is never added to production catalog entries."""

    def fit(self, matrix):
        self.fitted_rows_ = int(matrix.shape[0])
        return self

    def fit_predict(self, matrix):
        self.fit(matrix)
        return np.arange(matrix.shape[0], dtype=np.int64) % 3


@pytest.fixture
def targetless_store():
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
        owner = User(email="targetless-owner@example.test", hashed_password="test")
        other = User(email="targetless-other@example.test", hashed_password="test")
        db.add_all([owner, other])
        db.flush()
        session = UserSession(
            user_id=owner.id,
            name="targetless test dataset",
            source_type="upload",
            source_path="targetless-test.csv",
        )
        other_session = UserSession(
            user_id=other.id,
            name="other targetless dataset",
            source_type="upload",
            source_path="other-targetless-test.csv",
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
        )
    try:
        yield store
    finally:
        engine.dispose()


@pytest.fixture
def fake_targetless_catalog(monkeypatch):
    """Install a resolver only for this test; never mutate ESTIMATOR_CATALOG."""
    from app.core import artifact_manifest

    original_resolver = model_catalog.get_estimator_spec
    base = model_catalog.list_estimators("classification")[0]
    spec = replace(
        base,
        id="clustering.test_only",
        display_name="Test Only Deterministic Clusterer",
        task_type="clustering",
        family="test_fixture",
        legacy_name="TestOnlyDeterministicClusterer",
        aliases=(),
        factory=DeterministicTargetlessEstimator,
        requires_scaling=False,
        supports_sparse_input=True,
        supports_dense_input=True,
        supports_missing_values=False,
        requires_nonnegative_input=False,
        requires_target=False,
        supported_methods=("fit_predict",),
        supports_probability=False,
        supports_multiclass=False,
        resource_class="low",
        is_fast=True,
        max_training_rows=None,
        max_dense_features=None,
        tuning_parameters=(),
        optional_dependency=None,
        sklearn_module=DeterministicTargetlessEstimator.__module__,
        estimator_class=DeterministicTargetlessEstimator.__name__,
        notebook_parameters=(),
        parameter_schemas=(),
    )

    def resolve(identifier: str, *, task_type: str | None = None):
        if identifier in {spec.id, spec.legacy_name}:
            if task_type is not None and task_type != spec.task_type:
                raise ValueError(f"Incompatible test task: {task_type}")
            return spec
        return original_resolver(identifier, task_type=task_type)

    monkeypatch.setattr(model_catalog, "get_estimator_spec", resolve)
    monkeypatch.setattr(artifact_manifest, "get_estimator_spec", resolve)
    assert all(item.id != spec.id for item in model_catalog.ESTIMATOR_CATALOG)
    return spec


def _frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "signal": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "aux": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "evaluation_label": ["a", "b", "a", "b", "a", "b"],
        }
    )
    frame.attrs["_source_row_ids"] = [100, 104, 108, 112, 116, 120]
    frame.attrs["_source_row_id_kind"] = "csv_row_position"
    frame.attrs["_source_row_scope"] = "loaded_sample"
    frame.attrs["loading_metadata"] = {
        "sampling_applied": True,
        "original_row_count": 24,
    }
    return frame


def _anomaly_frame() -> pd.DataFrame:
    rng = np.random.RandomState(17)
    normal_rows = rng.normal(0.0, 1.0, size=(18, 2))
    normal_rows[1] = normal_rows[0]  # duplicate observations remain separate rows
    rows = np.vstack([normal_rows, [[8.0, 9.0], [-8.0, 7.0]]])
    labels = ["normal"] * len(normal_rows) + ["anomaly", "anomaly"]
    frame = pd.DataFrame({
        "signal": rows[:, 0],
        "aux": rows[:, 1],
        "evaluation_label": labels,
    })
    frame.attrs["_source_row_ids"] = list(range(500, 500 + len(frame)))
    frame.attrs["_source_row_id_kind"] = "csv_row_position"
    frame.attrs["_source_row_scope"] = "full_source"
    frame.attrs["loading_metadata"] = {"sampling_applied": False}
    return frame


def _options(*, features: list[str] | None = None) -> TargetlessExecutionOptions:
    return TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="clustering",
        estimator_id="clustering.test_only",
        feature_columns=features or ["signal", "aux"],
        evaluation_target_column="evaluation_label",
    )


def _canonical(store, options=None):
    return validate_targetless_execution_configuration(
        str(store.session_id), options or _options(), _frame()
    )


def _api_start(store, monkeypatch, *, options=None, key="targetless-key"):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        runs.run_targetless_task,
        "apply_async",
        lambda **_kwargs: None,
    )
    payload = runs.TargetlessRunRequest(
        session_id=str(store.session_id),
        execution_configuration=options or _options(),
    )
    with store.factory() as db:
        accepted = runs.start_targetless_run(
            payload,
            db,
            SimpleNamespace(id=store.owner_id),
            idempotency_key=key,
        )
    return accepted


def _create_run(store, configuration):
    from app.services.execution_provenance import new_execution_provenance

    run_id = str(uuid.uuid4())
    provenance = new_execution_provenance(
        run_id=run_id,
        session_id=str(store.session_id),
        origin="targetless_manual",
        execution_provider_required=False,
        effective_configuration=configuration,
    )
    snapshot = provenance["effective_configurations"][0]
    from app.services.execution_provenance import canonical_configuration_digest

    root = {
        "execution_kind": "targetless",
        "execution_configuration": configuration.model_dump(mode="json"),
        "targetless_execution_identity": {
            "execution_id": snapshot["execution_id"],
            "configuration_digest": canonical_configuration_digest(configuration),
            "origin": "targetless_manual",
            "created_at": snapshot["validated_at"],
        },
        "execution_provenance": provenance,
    }
    with store.factory() as db:
        db.add(
            AnalysisRun(
                id=run_id,
                session_id=store.session_id,
                requested_by=store.owner_id,
                status="queued",
                task_id=run_id,
                config_json=root,
            )
        )
        db.commit()
    return run_id


def _install_fake_lease(monkeypatch):
    from app.tasks import targetless_tasks

    class FakeLease:
        def __init__(self, *_args):
            pass

        def acquire(self):
            return True

        def start_heartbeat(self):
            return None

        def renew_once(self):
            return True

        def close(self):
            return None

    monkeypatch.setattr(targetless_tasks, "RunExecutionLease", FakeLease)
    return targetless_tasks


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "supports_new_row_prediction"),
    [
        ("clustering.kmeans", {"n_clusters": 2}, True),
        ("clustering.minibatch_kmeans", {"n_clusters": 2, "batch_size": 16}, True),
        ("clustering.dbscan", {"eps": 0.75, "min_samples": 2}, False),
        ("clustering.agglomerative", {"n_clusters": 2}, False),
        ("clustering.birch", {"n_clusters": 2}, True),
    ],
)
def test_production_clusterers_use_targetless_api_worker_and_artifact_lifecycle(
    targetless_store, monkeypatch, tmp_path,
    estimator_id, parameters, supports_new_row_prediction,
):
    from app.api.routes import runs
    from app.api.routes import artifacts as artifact_routes
    from app.config.settings import settings
    from app.core import report_generator
    from app.services import core_execution_service

    dispatches = []
    frame = _frame()
    frame["evaluation_label"] = ["PRIVATE_TARGET_SENTINEL"] * len(frame)
    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(
        runs.run_targetless_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )
    payload = runs.TargetlessRunRequest(
        session_id=str(targetless_store.session_id),
        execution_configuration=TargetlessExecutionOptions(
            operation_kind="targetless",
            task_type="clustering",
            estimator_id=estimator_id,
            feature_columns=["signal", "aux"],
            evaluation_target_column="evaluation_label",
            estimator_parameters=parameters,
        ),
    )
    with targetless_store.factory() as db:
        accepted = runs.start_targetless_run(
            payload, db, SimpleNamespace(id=targetless_store.owner_id),
            idempotency_key=f"production-{estimator_id}",
        )
        run = db.get(AnalysisRun, accepted.run_id)

    assert dispatches == [{"args": [accepted.run_id], "task_id": accepted.run_id}]
    assert run.status == "queued"
    assert run.config_json["execution_kind"] == "targetless"
    assert run.config_json["execution_configuration"]["estimator_id"] == estimator_id
    assert run.config_json["execution_configuration"]["feature_columns"] == ["signal", "aux"]

    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: False)
    assert task_module.run_targetless_task.run(accepted.run_id) == {
        "status": "success",
        "run_id": accepted.run_id,
    }

    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, accepted.run_id)
        artifacts = artifact_routes.list_artifacts(
            str(targetless_store.session_id),
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        by_kind = {item.artifact_kind: item for item in artifacts}
        assert run.status == "succeeded"
        assert run.config_json["targetless_result"]["estimator_id"] == estimator_id
        summary = run.config_json["targetless_result"]["clustering_summary"]
        assert summary["cluster_count"] >= 0
        assert summary["metric_sample_rows"] <= 2_000
        assert set(by_kind) == {
            "fitted_model",
            "fitted_dataset_results",
            "clustering_report",
            "clustering_reproduction_notebook",
        }
        assert by_kind["fitted_model"].estimator_id == estimator_id
        assert ("predict" in by_kind["fitted_model"].supported_operations) is supports_new_row_prediction
        downloaded = artifact_routes.download_artifact_by_id(
            str(targetless_store.session_id),
            by_kind["fitted_dataset_results"].id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        result_bundle = joblib.load(downloaded.path)
        model_artifact = db.get(Artifact, by_kind["fitted_model"].id)
        model_bundle = joblib.load(model_artifact.file_path)

    labels = result_bundle["fitted_row_outputs"]["fit_predict"]
    assert result_bundle["source_row_mapping"] == [100, 104, 108, 112, 116, 120]
    assert len(labels) == len(result_bundle["source_row_mapping"])
    assert "evaluation_label" not in model_bundle["input_columns"]
    assert "PRIVATE_TARGET_SENTINEL" not in repr(result_bundle)
    assert result_bundle["clustering_evaluation"]["cluster_count"] == summary["cluster_count"]
    if estimator_id == "clustering.dbscan":
        assert "predict" not in by_kind["fitted_model"].supported_operations
        assert summary["noise_count"] >= 0
    if estimator_id in {"clustering.kmeans", "clustering.minibatch_kmeans"}:
        assert result_bundle["cluster_centers"].shape[0] == 2
    if estimator_id == "clustering.birch":
        assert result_bundle["subcluster_centers"].ndim == 2


def test_targetless_route_persists_canonical_identity_and_is_idempotent(
    targetless_store, fake_targetless_catalog, monkeypatch
):
    from app.api.routes import runs
    from app.services.execution_provenance import canonical_configuration_digest

    dispatches = []
    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        runs.run_targetless_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )
    payload = runs.TargetlessRunRequest(
        session_id=str(targetless_store.session_id),
        execution_configuration=_options(),
    )
    user = SimpleNamespace(id=targetless_store.owner_id)
    with targetless_store.factory() as db:
        accepted = runs.start_targetless_run(
            payload, db, user, idempotency_key="targetless-replay"
        )
    with targetless_store.factory() as db:
        replay = runs.start_targetless_run(
            payload, db, user, idempotency_key="targetless-replay"
        )
        run = db.get(AnalysisRun, accepted.run_id)

    assert replay.run_id == accepted.run_id
    assert dispatches == [{"args": [accepted.run_id], "task_id": accepted.run_id}]
    assert run.config_json["execution_kind"] == "targetless"
    stored = run.config_json["execution_configuration"]
    assert stored["operation_kind"] == "targetless"
    assert stored["feature_columns"] == ["signal", "aux"]
    assert stored["evaluation_target_column"] == "evaluation_label"
    identity = run.config_json["targetless_execution_identity"]
    assert identity["configuration_digest"] == canonical_configuration_digest(
        _canonical(targetless_store)
    )
    provenance = run.config_json["execution_provenance"]
    snapshot = provenance["effective_configurations"][0]
    assert provenance["origin"] == "targetless_manual"
    assert snapshot["configuration_digest"] == identity["configuration_digest"]
    assert snapshot["execution_id"] == identity["execution_id"]
    assert all(item.id != fake_targetless_catalog.id for item in model_catalog.ESTIMATOR_CATALOG)


def test_targetless_idempotency_rejects_changed_canonical_request(
    targetless_store, fake_targetless_catalog, monkeypatch
):
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(runs.run_targetless_task, "apply_async", lambda **_kwargs: None)
    user = SimpleNamespace(id=targetless_store.owner_id)
    with targetless_store.factory() as db:
        first = runs.start_targetless_run(
            runs.TargetlessRunRequest(
                session_id=str(targetless_store.session_id),
                execution_configuration=_options(features=["signal"]),
            ),
            db,
            user,
            idempotency_key="same-key",
        )
    with targetless_store.factory() as db, pytest.raises(HTTPException) as error:
        runs.start_targetless_run(
            runs.TargetlessRunRequest(
                session_id=str(targetless_store.session_id),
                execution_configuration=_options(features=["aux"]),
            ),
            db,
            user,
            idempotency_key="same-key",
        )
    assert error.value.status_code == 409
    with targetless_store.factory() as db:
        assert db.scalars(select(AnalysisRun)).all()[0].id == first.run_id


@pytest.mark.parametrize(
    ("use_other_owner", "archive_session", "expected_status"),
    [(True, False, 404), (False, True, 409)],
    ids=["foreign-owner", "archived-dataset"],
)
def test_targetless_api_enforces_owner_and_archive_guards(
    targetless_store,
    fake_targetless_catalog,
    monkeypatch,
    use_other_owner,
    archive_session,
    expected_status,
):
    from datetime import datetime, timezone
    from app.api.routes import runs

    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(
        runs,
        "load_dataset",
        lambda *_args: pytest.fail("Authorization must run before loading data."),
    )
    if archive_session:
        with targetless_store.factory() as db:
            session = db.get(DatasetSession, targetless_store.session_id)
            session.archived_at = datetime.now(timezone.utc)
            db.commit()
    payload = runs.TargetlessRunRequest(
        session_id=str(targetless_store.session_id),
        execution_configuration=_options(),
    )
    user_id = targetless_store.other_id if use_other_owner else targetless_store.owner_id
    with targetless_store.factory() as db, pytest.raises(HTTPException) as error:
        runs.start_targetless_run(payload, db, SimpleNamespace(id=user_id))
    assert error.value.status_code == expected_status


def test_worker_executes_feature_only_pipeline_and_persists_aligned_outputs(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.core import preprocessing, trainer
    from app.config.settings import settings
    from app.core import report_generator
    from app.services import core_execution_service

    run_id = _create_run(targetless_store, _canonical(targetless_store))
    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        preprocessing,
        "prepare_xy_for_training",
        lambda *_args, **_kwargs: pytest.fail("Targetless execution must not prepare y."),
    )
    monkeypatch.setattr(
        trainer,
        "train_and_evaluate",
        lambda *_args, **_kwargs: pytest.fail("Targetless execution must not use the supervised trainer."),
    )
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: False)

    result = task_module.run_targetless_task.run(run_id)

    assert result == {"status": "success", "run_id": run_id}
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        artifacts = db.scalars(select(Artifact)).all()
        assert run.status == "succeeded"
        summary = run.config_json["targetless_result"]
        assert summary["operation_kind"] == "targetless"
        assert summary["executed_operations"] == ["fit_predict"]
        assert summary["output_scope"] == "fitted_rows"
        assert summary["processed_row_count"] == 6
        assert "source_row_mapping" not in summary
        assert "fitted_row_outputs" not in summary
        assert {artifact.artifact_type for artifact in artifacts} == {
            "targetless_model",
            "targetless_result",
            "report",
            "notebook",
        }
        model_artifact = next(item for item in artifacts if item.artifact_type == "targetless_model")
        result_artifact = next(item for item in artifacts if item.artifact_type == "targetless_result")
        assert model_artifact.meta["operation_kind"] == "targetless"
        assert model_artifact.meta["result_artifact_id"] == str(result_artifact.id)
        assert result_artifact.meta["model_artifact_id"] == str(model_artifact.id)
        bundle = joblib.load(model_artifact.file_path)
        result_bundle = joblib.load(result_artifact.file_path)
        from app.api.routes import runs

        monkeypatch.setattr(runs, "reconcile_run_task_state", lambda *_args: run)
        detail = runs.get_run_status(
            run_id, db, SimpleNamespace(id=targetless_store.owner_id)
        )

    assert bundle["artifact_format_version"] == 1
    assert bundle["artifact_kind"] == "fitted_model"
    assert bundle["model_manifest"]["estimator_id"] == "clustering.test_only"
    assert bundle["targetless_metadata"]["input_columns"] == ["signal", "aux"]
    assert "evaluation_label" not in bundle["targetless_metadata"]["input_columns"]
    assert "source_row_mapping" not in bundle
    assert "fitted_row_outputs" not in bundle
    assert result_bundle["artifact_kind"] == "fitted_dataset_results"
    assert result_bundle["source_row_mapping"] == [100, 104, 108, 112, 116, 120]
    assert result_bundle["fitted_row_outputs"]["fit_predict"].tolist() == [0, 1, 2, 0, 1, 2]
    assert len(result_bundle["source_row_mapping"]) == len(
        result_bundle["fitted_row_outputs"]["fit_predict"]
    )
    assert detail.targetless_result is not None
    assert detail.targetless_result.artifact_id == summary["artifact_id"]
    assert summary["artifact_id"] == summary["model_artifact_id"]
    assert summary["artifact_id"] != summary["result_artifact_id"]
    assert detail.targetless_result.model_artifact_id == summary["model_artifact_id"]
    assert detail.targetless_result.result_artifact_id == summary["result_artifact_id"]
    assert detail.execution_provenance is not None
    assert detail.execution_provenance.origin == "targetless_manual"


def test_targetless_api_worker_and_artifact_retrieval_share_one_run(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    import json

    from app.api.routes import artifacts as artifact_routes
    from app.api.routes import runs
    from app.config.settings import settings
    from app.core import report_generator
    from app.services import core_execution_service
    from app.services.execution_provenance import canonical_configuration_digest

    dispatches = []
    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: _frame())
    monkeypatch.setattr(
        runs.run_targetless_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )
    payload = runs.TargetlessRunRequest(
        session_id=str(targetless_store.session_id),
        execution_configuration=_options(),
    )
    with targetless_store.factory() as db:
        accepted = runs.start_targetless_run(
            payload,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
            idempotency_key="full-targetless-lifecycle",
        )

    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", lambda *_args, **_kwargs: None)
    duplicated_frame = _frame()
    duplicated_frame.loc[1, ["signal", "aux"]] = duplicated_frame.loc[0, ["signal", "aux"]]
    duplicated_frame["evaluation_label"] = "PRIVATE_ROW_SENTINEL"
    fitted_matrices = []
    original_fit_predict = DeterministicTargetlessEstimator.fit_predict

    def capture_fitted_rows(estimator, matrix):
        fitted_matrices.append(np.asarray(matrix).copy())
        return original_fit_predict(estimator, matrix)

    monkeypatch.setattr(
        DeterministicTargetlessEstimator,
        "fit_predict",
        capture_fitted_rows,
    )
    monkeypatch.setattr(
        core_execution_service,
        "load_dataset",
        lambda *_args: duplicated_frame,
    )
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: False)
    task_result = task_module.run_targetless_task.run(accepted.run_id)

    assert dispatches == [{"args": [accepted.run_id], "task_id": accepted.run_id}]
    assert task_result == {"status": "success", "run_id": accepted.run_id}
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, accepted.run_id)
        assert run.status == "succeeded"
        assert run.config_json["execution_kind"] == "targetless"
        configuration = run.config_json["execution_configuration"]
        identity = run.config_json["targetless_execution_identity"]
        provenance = run.config_json["execution_provenance"]
        assert identity["configuration_digest"] == canonical_configuration_digest(
            _canonical(targetless_store)
        )
        assert provenance["origin"] == "targetless_manual"
        assert provenance["effective_configurations"][0]["configuration_digest"] == identity["configuration_digest"]
        summary = run.config_json["targetless_result"]
        assert summary["processed_row_count"] == 6
        assert summary["output_scope"] == "fitted_rows"
        assert "source_row_mapping" not in summary
        assert "fitted_row_outputs" not in summary
        monkeypatch.setattr(runs, "reconcile_run_task_state", lambda *_args: run)
        run_read = runs.get_run_status(
            accepted.run_id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        assert run_read.targetless_result is not None
        assert run_read.execution_provenance is not None
        assert run_read.execution_provenance.origin == "targetless_manual"

        listed = artifact_routes.list_artifacts(
            str(targetless_store.session_id),
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        targetless = [item for item in listed if item.artifact_kind is not None]
        assert {item.artifact_kind for item in targetless} == {
            "fitted_model",
            "fitted_dataset_results",
            "clustering_report",
            "clustering_reproduction_notebook",
        }
        assert all(item.run_id == accepted.run_id for item in targetless)
        model_record = next(item for item in targetless if item.artifact_kind == "fitted_model")
        result_record = next(item for item in targetless if item.artifact_kind == "fitted_dataset_results")
        report_record = next(item for item in targetless if item.artifact_kind == "clustering_report")
        notebook_record = next(item for item in targetless if item.artifact_kind == "clustering_reproduction_notebook")
        assert model_record.estimator_id == "clustering.test_only"
        assert model_record.dependency_compatibility == "verified"
        assert model_record.source_row_scope == "loaded_sample"
        assert model_record.source_row_count == 24
        mapping_hashes = {
            model_record.source_row_mapping_sha256,
            result_record.source_row_mapping_sha256,
            report_record.source_row_mapping_sha256,
            notebook_record.source_row_mapping_sha256,
        }
        assert len(mapping_hashes) == 1
        assert len(next(iter(mapping_hashes))) == 64
        assert report_record.feature_schema == {
            "signal": "float64",
            "aux": "float64",
        }
        assert notebook_record.dependency_compatibility == "verified"
        assert "fit_predict" in notebook_record.supported_operations
        assert notebook_record.output_scope == "fitted_rows"
        public_json = json.dumps([item.model_dump(mode="json") for item in targetless])
        assert "file_path" not in public_json
        assert '"source_row_mapping":' not in public_json
        assert "fitted_row_outputs" not in public_json
        assert "PRIVATE_ROW_SENTINEL" not in public_json
        assert report_record.run_id == accepted.run_id
        assert report_record.report_type == "clustering"
        assert "html" in report_record.formats
        assert notebook_record.run_id == accepted.run_id
        assert notebook_record.task_type == "clustering"

        # Session and run authorization precede filesystem path resolution.
        original_resolver = artifact_routes._stored_file_path
        monkeypatch.setattr(
            artifact_routes,
            "_stored_file_path",
            lambda *_args: pytest.fail("unauthorized download accessed the filesystem"),
        )
        with pytest.raises(HTTPException) as denied:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                result_record.id,
                db,
                SimpleNamespace(id=targetless_store.other_id),
            )
        assert denied.value.status_code == 404
        for deliverable in (report_record, notebook_record):
            with pytest.raises(HTTPException) as deliverable_denied:
                artifact_routes.download_artifact_by_id(
                    str(targetless_store.session_id),
                    deliverable.id,
                    db,
                    SimpleNamespace(id=targetless_store.other_id),
                    format="html" if deliverable.artifact_type == "report" else None,
                )
            assert deliverable_denied.value.status_code == 404
        monkeypatch.setattr(artifact_routes, "_stored_file_path", original_resolver)

        result_artifact = next(
            artifact for artifact in db.scalars(select(Artifact)).all()
            if str(artifact.id) == result_record.id
        )
        registered_path = result_artifact.file_path
        result_artifact.file_path = str(tmp_path.parent / "outside_targetless_results.joblib")
        db.commit()
        with pytest.raises(HTTPException) as outside_path:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                result_record.id,
                db,
                SimpleNamespace(id=targetless_store.owner_id),
            )
        assert outside_path.value.status_code == 404
        result_artifact.file_path = registered_path
        db.commit()

        response = artifact_routes.download_artifact_by_id(
            str(targetless_store.session_id),
            result_record.id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        result_bundle = joblib.load(response.path)
        assert response.filename == "fitted_dataset_results.joblib"
        assert result_bundle["model_artifact_id"] == result_record.related_artifact_id
        assert result_bundle["source_row_mapping"] == [100, 104, 108, 112, 116, 120]
        output = result_bundle["fitted_row_outputs"]["fit_predict"]
        assert output.tolist() == [0, 1, 2, 0, 1, 2]
        assert len(output) == len(result_bundle["source_row_mapping"])
        report_response = artifact_routes.download_artifact_by_id(
            str(targetless_store.session_id),
            report_record.id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
            format="html",
        )
        report_html = Path(report_response.path).read_text(encoding="utf-8")
        assert "clustering.test_only" in report_html
        assert "PRIVATE_ROW_SENTINEL" not in report_html
        assert "Accuracy" not in report_html
        notebook_response = artifact_routes.download_artifact_by_id(
            str(targetless_store.session_id),
            notebook_record.id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        notebook_payload = json.loads(Path(notebook_response.path).read_text(encoding="utf-8"))
        notebook_text = "\n".join(
            "".join(cell["source"])
            for cell in notebook_payload["cells"]
            if cell["cell_type"] == "code"
        )
        assert "EXPECTED_SOURCE_MAPPING_SHA256" in notebook_text
        assert "evaluation_label" in notebook_text  # configured exclusion column name only
        assert "PRIVATE_ROW_SENTINEL" not in notebook_text
        notebook_artifact = next(
            artifact for artifact in db.scalars(select(Artifact)).all()
            if str(artifact.id) == notebook_record.id
        )
        notebook_path = notebook_artifact.file_path
        notebook_artifact.file_path = str(tmp_path.parent / "outside_clustering.ipynb")
        db.commit()
        with pytest.raises(HTTPException) as notebook_outside_path:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                notebook_record.id,
                db,
                SimpleNamespace(id=targetless_store.owner_id),
            )
        assert notebook_outside_path.value.status_code == 404
        notebook_artifact.file_path = notebook_path
        db.commit()
        assert len(fitted_matrices) == 1
        assert fitted_matrices[0].shape == (6, 2)
        assert np.array_equal(fitted_matrices[0][0], fitted_matrices[0][1])

        model_artifact = next(
            artifact for artifact in db.scalars(select(Artifact)).all()
            if str(artifact.id) == model_record.id
        )
        fitted_model_bundle = joblib.load(model_artifact.file_path)
        assert "evaluation_label" not in fitted_model_bundle["input_columns"]
        assert "evaluation_label" not in configuration["feature_columns"]


def test_fit_only_targetless_artifact_keeps_source_mapping_in_result_file(
    targetless_store, monkeypatch, tmp_path
):
    from app.services import core_execution_service, targetless_execution_service, targetless_report_service

    frame = _frame()
    options = TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="anomaly_detection",
        estimator_id="anomaly_detection.local_outlier_factor",
        feature_columns=["signal", "aux"],
        estimator_parameters={"n_neighbors": 4, "contamination": 0.1, "novelty": True},
    )
    configuration = validate_targetless_execution_configuration(
        str(targetless_store.session_id), options, frame
    )
    run_id = _create_run(targetless_store, configuration)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(targetless_execution_service, "_artifact_directory", lambda *_args: tmp_path)
    monkeypatch.setattr(
        targetless_report_service, "register_anomaly_deliverables",
        lambda *_args, **_kwargs: {
            "report_artifact_id": None, "notebook_artifact_id": None, "warnings": [],
        },
    )
    with targetless_store.factory() as db:
        result = targetless_execution_service.execute_targetless_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: False,
        )
        result_artifact = db.get(Artifact, result["result_artifact_id"])
        model_artifact = db.get(Artifact, result["model_artifact_id"])
    bundle = joblib.load(result_artifact.file_path)

    assert result["executed_operations"] == ["fit"]
    assert result["output_scope"] is None
    assert model_artifact.meta["result_artifact_id"] == str(result_artifact.id)
    assert result_artifact.meta["targetless_metadata"]["output_scope"] is None
    assert bundle["fitted_row_outputs"] == {}
    assert bundle["source_row_mapping"] == [100, 104, 108, 112, 116, 120]
    anomaly = bundle["anomaly_outputs"]
    assert anomaly["novelty"] is True
    assert anomaly["model_label"] is anomaly["raw_score"] is anomaly["anomaly_score"] is None


def _registered_targetless_artifacts(
    store, fake_targetless_catalog, monkeypatch, tmp_path, *, legacy=False
):
    import hashlib

    from app.config.settings import settings
    from app.core.artifact_manifest import build_model_manifest

    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    run_id = _create_run(store, _canonical(store))
    estimator = fake_targetless_catalog.factory()
    manifest = build_model_manifest(fake_targetless_catalog, estimator, "clustering")
    directory = storage / "sessions" / str(store.session_id) / "artifacts"
    directory.mkdir(parents=True)
    model_path = directory / "fitted_model.joblib"
    result_path = directory / "fitted_results.joblib"
    model_bundle = {
        "artifact_format_version": 1,
        "artifact_kind": "fitted_model",
        "model_manifest": manifest,
        "pipeline": None,
        "estimator": estimator,
    }
    if legacy:
        model_bundle.pop("artifact_kind")
        model_bundle["fitted_row_outputs"] = {"fit_predict": np.array([0, 1])}
        model_bundle["source_row_mapping"] = [100, 104]
    joblib.dump(model_bundle, model_path)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    model_type = "model" if legacy else "targetless_model"
    model_meta = {
        "run_id": run_id,
        "operation_kind": "targetless",
        "model_kind": "targetless" if legacy else None,
        "artifact_format_version": 1,
        "task_type": "clustering",
        "estimator_id": fake_targetless_catalog.id,
        "supported_operations": ["fit_predict"],
        "model_manifest": manifest,
        "targetless_metadata": {
            "operation_kind": "targetless",
            "task_type": "clustering",
            "estimator_id": fake_targetless_catalog.id,
            "input_columns": ["signal", "aux"],
            "input_feature_schema": {"signal": "float64", "aux": "float64"},
            "output_scope": "fitted_rows",
            "source_row_scope": "loaded_sample",
            "source_row_id_kind": "csv_row_position",
            "source_row_count": 24,
        },
        "artifact_sha256": digest(model_path),
    }
    if not legacy:
        model_meta["result_artifact_id"] = "pending"
    with store.factory() as db:
        model = Artifact(
            session_id=str(store.session_id),
            artifact_type=model_type,
            file_path=str(model_path),
            meta=model_meta,
        )
        db.add(model)
        db.flush()
        if legacy:
            db.commit()
            return run_id, str(model.id), "", model_path, result_path
        result_bundle = {
            "artifact_format_version": 1,
            "artifact_kind": "fitted_dataset_results",
            "model_artifact_id": str(model.id),
            "model_manifest": manifest,
            "output_scope": "fitted_rows",
            "output_semantics": {"fit_predict": "fitted_row_cluster_assignment"},
            "source_row_mapping": [100, 104],
            "source_row_scope": "loaded_sample",
            "fitted_row_outputs": {"fit_predict": np.array([0, 1])},
        }
        joblib.dump(result_bundle, result_path)
        result = Artifact(
            session_id=str(store.session_id),
            artifact_type="targetless_result",
            file_path=str(result_path),
            meta={
                "run_id": run_id,
                "operation_kind": "targetless",
                "artifact_format_version": 1,
                "task_type": "clustering",
                "estimator_id": fake_targetless_catalog.id,
                "model_artifact_id": str(model.id),
                "supported_operations": ["fit_predict"],
                "model_manifest": manifest,
                "targetless_metadata": model_meta["targetless_metadata"],
                "artifact_sha256": digest(result_path),
            },
        )
        db.add(result)
        db.flush()
        updated = dict(model.meta)
        updated["result_artifact_id"] = str(result.id)
        model.meta = updated
        db.commit()
        return run_id, str(model.id), str(result.id), model_path, result_path


def test_targetless_artifact_listing_download_security_and_registry_separation(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.api.routes import artifacts as artifact_routes
    from app.services import targetless_artifacts
    from app.services.model_registry import list_model_registry

    original_path_resolver = artifact_routes._stored_file_path
    run_id, model_id, result_id, model_path, result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
    )
    original_load = joblib.load
    monkeypatch.setattr(
        joblib, "load", lambda *_args, **_kwargs: pytest.fail("listing must not deserialize artifacts")
    )
    with targetless_store.factory() as db:
        listing = artifact_routes.list_artifacts(
            str(targetless_store.session_id), db, SimpleNamespace(id=targetless_store.owner_id)
        )
        targetless = {item.id: item for item in listing if item.artifact_kind is not None}
        assert set(targetless) == {model_id, result_id}
        assert targetless[model_id].artifact_kind == "fitted_model"
        assert targetless[result_id].artifact_kind == "fitted_dataset_results"
        assert targetless[result_id].output_scope == "fitted_rows"
        assert targetless[model_id].source_row_count == 24
        assert targetless[model_id].dependency_compatibility == "verified"
        assert len(targetless[model_id].feature_schema) == 2
        page = list_model_registry(
            db, str(targetless_store.owner_id), session_id=str(targetless_store.session_id)
        )
        assert page.items == []

        # Owner validation precedes the filesystem resolver.
        monkeypatch.setattr(
            artifact_routes,
            "_stored_file_path",
            lambda *_args: pytest.fail("unauthorized retrieval must not access artifact paths"),
        )
        with pytest.raises(HTTPException) as denied:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                result_id,
                db,
                SimpleNamespace(id=targetless_store.other_id),
            )
        assert denied.value.status_code == 404
        result_row = db.get(Artifact, result_id)
        original_meta = dict(result_row.meta)
        invalid_run_meta = dict(original_meta)
        invalid_run_meta["run_id"] = str(uuid.uuid4())
        result_row.meta = invalid_run_meta
        db.commit()
        with pytest.raises(HTTPException) as unowned_run:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                result_id,
                db,
                SimpleNamespace(id=targetless_store.owner_id),
            )
        assert unowned_run.value.status_code == 404
        result_row.meta = original_meta
        db.commit()

        # Restore the real path resolver for the authorized result retrieval.
        monkeypatch.setattr(artifact_routes, "_stored_file_path", original_path_resolver)
        monkeypatch.setattr(joblib, "load", original_load)
        response = artifact_routes.download_artifact_by_id(
            str(targetless_store.session_id),
            result_id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        assert Path(response.path) == result_path.resolve()
        assert response.filename == "fitted_dataset_results.joblib"
        assert model_path.is_file() and result_path.is_file()
        monkeypatch.setattr(joblib, "load", original_load)
        loaded = targetless_artifacts.load_targetless_model_artifact(
            db,
            session_id=str(targetless_store.session_id),
            artifact_id=model_id,
            user_id=str(targetless_store.owner_id),
        )
        assert loaded["artifact_kind"] == "fitted_model"
        loaded_results = targetless_artifacts.load_targetless_result_artifact(
            db,
            session_id=str(targetless_store.session_id),
            artifact_id=result_id,
            user_id=str(targetless_store.owner_id),
        )
        assert loaded_results["source_row_mapping"] == [100, 104]

        # A registered checksum turns post-registration corruption into a 409.
        result_path.write_bytes(b"corrupted result file")
        with pytest.raises(HTTPException) as corrupted:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                result_id,
                db,
                SimpleNamespace(id=targetless_store.owner_id),
            )
        assert corrupted.value.status_code == 409
        assert corrupted.value.detail["code"] == "corrupted_artifact"

        missing_path = result_path.parent / "missing_results.joblib"
        missing_meta = dict(next(item for item in db.scalars(select(Artifact)).all() if str(item.id) == result_id).meta)
        missing_meta.pop("artifact_sha256", None)
        missing = Artifact(
            session_id=str(targetless_store.session_id),
            artifact_type="targetless_result",
            file_path=str(missing_path),
            meta=missing_meta,
        )
        db.add(missing)
        db.commit()
        visible_ids = {item.id for item in artifact_routes.list_artifacts(
            str(targetless_store.session_id), db, SimpleNamespace(id=targetless_store.owner_id)
        )}
        assert str(missing.id) not in visible_ids
        with pytest.raises(HTTPException) as missing_error:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                str(missing.id),
                db,
                SimpleNamespace(id=targetless_store.owner_id),
            )
        assert missing_error.value.status_code == 404


def test_targetless_manifest_mismatch_blocks_load_before_joblib_deserialization(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.services import targetless_artifacts

    _run_id, model_id, _result_id, _model_path, _result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
    )
    monkeypatch.setattr(
        targetless_artifacts,
        "dependency_version_mismatches",
        lambda *_args, **_kwargs: [{
            "dependency": "scikit_learn",
            "recorded_version": "old",
            "current_version": "new",
        }],
    )
    monkeypatch.setattr(
        joblib, "load", lambda *_args, **_kwargs: pytest.fail("incompatible artifact must be rejected pre-load")
    )
    with targetless_store.factory() as db, pytest.raises(targetless_artifacts.TargetlessArtifactError) as error:
        targetless_artifacts.load_targetless_model_artifact(
            db,
            session_id=str(targetless_store.session_id),
            artifact_id=model_id,
            user_id=str(targetless_store.owner_id),
        )
    assert error.value.code == "incompatible_artifact_dependencies"
    from app.api.routes import artifacts as artifact_routes

    with targetless_store.factory() as db, pytest.raises(HTTPException) as download_error:
        artifact_routes.download_artifact_by_id(
            str(targetless_store.session_id),
            model_id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
    assert download_error.value.status_code == 409
    assert download_error.value.detail["code"] == "incompatible_artifact_dependencies"
    assert download_error.value.detail["diagnostics"][0]["dependency"] == "scikit_learn"


def test_legacy_targetless_artifacts_are_retrievable_but_manifest_free_loading_is_unverified(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.api.routes import artifacts as artifact_routes
    from app.services import targetless_artifacts

    _run_id, legacy_id, _result_id, _model_path, _result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path, legacy=True
    )
    with targetless_store.factory() as db:
        legacy = next(item for item in db.scalars(select(Artifact)).all() if str(item.id) == legacy_id)
        known_legacy_bundle = targetless_artifacts.load_targetless_model_artifact(
            db,
            session_id=str(targetless_store.session_id),
            artifact_id=legacy_id,
            user_id=str(targetless_store.owner_id),
        )
        assert known_legacy_bundle["fitted_row_outputs"]["fit_predict"].tolist() == [0, 1]
        legacy.meta = {key: value for key, value in legacy.meta.items() if key != "model_manifest"}
        legacy.meta.pop("artifact_sha256", None)
        db.commit()
        listing = artifact_routes.list_artifacts(
            str(targetless_store.session_id), db, SimpleNamespace(id=targetless_store.owner_id)
        )
        item = next(item for item in listing if item.id == legacy_id)
        assert item.artifact_kind == "legacy_combined_targetless"
        assert item.dependency_compatibility == "unverified"
        response = artifact_routes.download_artifact_by_id(
            str(targetless_store.session_id),
            legacy_id,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
        assert Path(response.path) == _model_path.resolve()
        assert response.filename == "targetless_legacy.joblib"
        with pytest.raises(targetless_artifacts.TargetlessArtifactError) as error:
            targetless_artifacts.load_targetless_model_artifact(
                db,
                session_id=str(targetless_store.session_id),
                artifact_id=legacy_id,
                user_id=str(targetless_store.owner_id),
            )
        assert error.value.code == "unverified_legacy_artifact"


def test_malformed_targetless_manifest_returns_structured_compatibility_error_before_path_access(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.api.routes import artifacts as artifact_routes

    _run_id, model_id, _result_id, _model_path, _result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
    )
    with targetless_store.factory() as db:
        artifact = db.get(Artifact, model_id)
        malformed = dict(artifact.meta)
        malformed["model_manifest"] = None
        artifact.meta = malformed
        db.commit()
        monkeypatch.setattr(
            artifact_routes,
            "_stored_file_path",
            lambda *_args: pytest.fail("malformed manifests must fail before filesystem access"),
        )
        with pytest.raises(HTTPException) as error:
            artifact_routes.download_artifact_by_id(
                str(targetless_store.session_id),
                model_id,
                db,
                SimpleNamespace(id=targetless_store.owner_id),
            )
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "unsupported_artifact_manifest"


def test_worker_fails_closed_when_persisted_targetless_identity_was_changed(
    targetless_store, fake_targetless_catalog, monkeypatch
):
    from app.services import core_execution_service

    run_id = _create_run(targetless_store, _canonical(targetless_store))
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        changed = copy.deepcopy(run.config_json)
        changed["execution_configuration"]["feature_columns"] = ["signal"]
        run.config_json = changed
        db.commit()
    monkeypatch.setattr(
        core_execution_service,
        "load_dataset",
        lambda *_args: pytest.fail("Identity must be checked before data loading."),
    )
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: False)

    result = task_module.run_targetless_task.run(run_id)

    assert result["status"] == "failed"
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert run.status == "failed"
        assert run.error_code == "targetless_execution_failed"


def test_worker_revalidates_selected_features_against_the_live_dataset(
    targetless_store, fake_targetless_catalog, monkeypatch
):
    from app.services import core_execution_service

    run_id = _create_run(targetless_store, _canonical(targetless_store))
    live_frame = _frame().drop(columns=["aux"])
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: live_frame)
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: False)

    result = task_module.run_targetless_task.run(run_id)

    assert result["status"] == "failed"
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert run.status == "failed"
        assert db.scalars(select(Artifact)).all() == []


def test_queued_targetless_dispatch_retry_uses_dedicated_task(
    targetless_store, fake_targetless_catalog, monkeypatch
):
    from app.api.routes import runs

    accepted = _api_start(targetless_store, monkeypatch, key="retry-targetless")
    monkeypatch.setattr(
        runs,
        "inspect_execution_lease",
        lambda *_args: SimpleNamespace(state="missing"),
    )
    dispatches = []
    monkeypatch.setattr(
        runs.run_targetless_task,
        "apply_async",
        lambda **kwargs: dispatches.append(kwargs),
    )
    with targetless_store.factory() as db:
        retried = runs.retry_queued_run_dispatch(
            accepted.run_id, db, SimpleNamespace(id=targetless_store.owner_id)
        )

    assert retried["status"] == "queued"
    assert retried["dispatch_retry"] == 1
    assert dispatches == [{"args": [accepted.run_id], "task_id": accepted.run_id}]


def test_worker_cancellation_stops_before_core_execution(
    targetless_store, fake_targetless_catalog, monkeypatch
):
    from app.services import core_execution_service

    run_id = _create_run(targetless_store, _canonical(targetless_store))
    monkeypatch.setattr(
        core_execution_service,
        "load_dataset",
        lambda *_args: pytest.fail("Cancelled run must stop before dataset load."),
    )
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: True)

    result = task_module.run_targetless_task.run(run_id)

    assert result["status"] == "cancelled"
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert run.status == "cancelled"
        assert db.scalars(select(Artifact)).all() == []


def test_execution_deadline_is_checked_between_loading_and_preparation(
    targetless_store, fake_targetless_catalog, monkeypatch
):
    from app.services import core_execution_service, targetless_execution_service

    configuration = _canonical(targetless_store)
    _create_run(targetless_store, configuration)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: _frame())
    readings = iter([0.0, 0.0, 1801.0])
    with targetless_store.factory() as db, pytest.raises(
        targetless_execution_service.TargetlessExecutionDeadlineExceeded
    ):
        targetless_execution_service.execute_targetless_configuration(
            configuration,
            db,
            run_id=db.scalars(select(AnalysisRun.id)).first(),
            user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: False,
            monotonic=lambda: next(readings),
        )


@pytest.mark.parametrize("stop_reason", ["cancelled", "deadline"])
def test_clustering_run_checks_cancellation_and_deadline_after_fit_before_artifacts(
    targetless_store, monkeypatch, tmp_path, stop_reason
):
    from sklearn.cluster import KMeans

    from app.services import core_execution_service, targetless_execution_service
    from app.services.core_execution_service import OperationCancelled

    frame = _frame()
    configuration = validate_targetless_execution_configuration(
        str(targetless_store.session_id),
        TargetlessExecutionOptions(
            operation_kind="targetless",
            task_type="clustering",
            estimator_id="clustering.kmeans",
            feature_columns=["signal", "aux"],
            estimator_parameters={"n_clusters": 2},
        ),
        frame,
    )
    run_id = _create_run(targetless_store, configuration)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(
        targetless_execution_service,
        "_artifact_directory",
        lambda *_args: pytest.fail("Stopped clustering runs must not serialize artifacts."),
    )
    state = {"cancelled": False, "clock": 0.0}
    original_fit_predict = KMeans.fit_predict

    def finish_then_stop(estimator, matrix):
        output = original_fit_predict(estimator, matrix)
        if stop_reason == "cancelled":
            state["cancelled"] = True
        else:
            state["clock"] = 1_801.0
        return output

    monkeypatch.setattr(KMeans, "fit_predict", finish_then_stop)
    exception = (
        OperationCancelled
        if stop_reason == "cancelled"
        else targetless_execution_service.TargetlessExecutionDeadlineExceeded
    )
    with targetless_store.factory() as db, pytest.raises(exception):
        targetless_execution_service.execute_targetless_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: state["cancelled"],
            monotonic=lambda: state["clock"],
        )
    with targetless_store.factory() as db:
        assert db.scalars(select(Artifact)).all() == []


def _replace_with_catalog_clusterer(store, artifact_id, model_path, estimator_id):
    """Persist a catalog-backed artifact for assignment capability route tests."""
    import hashlib

    from sklearn.preprocessing import StandardScaler

    from app.core.artifact_manifest import build_model_manifest

    spec = model_catalog.get_estimator_spec(estimator_id, task_type="clustering")
    estimator = spec.factory()
    pipeline = None
    if "predict" in spec.supported_methods:
        estimator.set_params(n_clusters=2, random_state=7)
        pipeline = StandardScaler()
        training_frame = _frame()[["signal", "aux"]]
        estimator.fit(pipeline.fit_transform(training_frame))
    manifest = build_model_manifest(spec, estimator, "clustering")
    targetless_metadata = {
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": estimator_id,
        "input_columns": ["signal", "aux"],
        "input_feature_schema": {"signal": "float64", "aux": "float64"},
        "output_scope": "fitted_rows",
        "source_row_scope": "loaded_sample",
        "source_row_id_kind": "csv_row_position",
        "source_row_count": 6,
    }
    joblib.dump({
        "artifact_format_version": 1,
        "artifact_kind": "fitted_model",
        "model_manifest": manifest,
        "task_type": "clustering",
        "estimator_id": estimator_id,
        "targetless_metadata": targetless_metadata,
        "input_columns": ["signal", "aux"],
        "processed_feature_names": ["signal", "aux"],
        "pipeline": pipeline,
        "estimator": estimator,
    }, model_path)
    with store.factory() as db:
        artifact = db.get(Artifact, artifact_id)
        metadata = dict(artifact.meta)
        metadata.update({
            "task_type": "clustering",
            "estimator_id": estimator_id,
            "supported_operations": list(dict.fromkeys(manifest["training_operations"] + manifest["inference_operations"])),
            "model_manifest": manifest,
            "targetless_metadata": targetless_metadata,
            "artifact_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        })
        artifact.meta = metadata
        db.commit()
    return spec, manifest


def test_fitted_rows_are_owner_scoped_paginated_and_source_aligned(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.api.routes import artifacts as artifact_routes
    from app.services import targetless_artifacts

    _run_id, _model_id, result_id, _model_path, _result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
    )
    user = SimpleNamespace(id=targetless_store.owner_id)
    with targetless_store.factory() as db:
        page = artifact_routes.list_targetless_fitted_rows(
            str(targetless_store.session_id), result_id, db, user, offset=1, limit=1
        )
        assert page.output_scope == "fitted_rows"
        assert page.source_row_scope == "loaded_sample"
        assert page.total == 2
        assert [(row.row_index, row.source_row_id, row.cluster_id) for row in page.items] == [(1, 104, 1)]

        monkeypatch.setattr(
            targetless_artifacts,
            "load_targetless_result_artifact",
            lambda *_args, **_kwargs: pytest.fail("foreign session must be rejected before artifact loading"),
        )
        with pytest.raises(HTTPException) as denied:
            artifact_routes.list_targetless_fitted_rows(
                str(targetless_store.session_id), result_id, db,
                SimpleNamespace(id=targetless_store.other_id), offset=0, limit=100,
            )
        assert denied.value.status_code == 404


def test_cluster_assignment_uses_fitted_pipeline_for_supported_catalog_model(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.api.routes import artifacts as artifact_routes

    _run_id, model_id, _result_id, model_path, _result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
    )
    _replace_with_catalog_clusterer(
        targetless_store, model_id, model_path, "clustering.kmeans"
    )
    payload = artifact_routes.TargetlessClusterAssignmentRequest(records=[
        {"signal": 1.5, "aux": 11.5},
        {"signal": 4.5, "aux": 14.5},
    ])
    with targetless_store.factory() as db:
        response = artifact_routes.assign_targetless_clusters(
            str(targetless_store.session_id), model_id, payload, db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
    assert response.estimator_id == "clustering.kmeans"
    assert len(response.records) == 2
    assert [record["row_index"] for record in response.records] == [0, 1]
    assert all(isinstance(record["cluster_id"], int) for record in response.records)


@pytest.mark.parametrize("estimator_id", ["clustering.dbscan", "clustering.agglomerative"])
def test_fitted_row_only_clusterers_reject_new_row_assignment_before_deserialization(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path, estimator_id
):
    from app.api.routes import artifacts as artifact_routes
    from app.services import targetless_artifacts

    _run_id, model_id, _result_id, model_path, _result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
    )
    _replace_with_catalog_clusterer(targetless_store, model_id, model_path, estimator_id)
    monkeypatch.setattr(
        targetless_artifacts,
        "load_targetless_model_artifact",
        lambda *_args, **_kwargs: pytest.fail("unsupported operation must be rejected before joblib loading"),
    )
    payload = artifact_routes.TargetlessClusterAssignmentRequest(records=[{"signal": 1.5, "aux": 11.5}])
    with targetless_store.factory() as db, pytest.raises(HTTPException) as error:
        artifact_routes.assign_targetless_clusters(
            str(targetless_store.session_id), model_id, payload, db,
            SimpleNamespace(id=targetless_store.owner_id),
        )
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "unsupported_artifact_operation"


def test_clustering_visualization_is_bounded_and_keeps_source_row_alignment(
    targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
):
    from app.api.routes import visualizations as visualization_routes

    run_id, _model_id, result_id, _model_path, _result_path = _registered_targetless_artifacts(
        targetless_store, fake_targetless_catalog, monkeypatch, tmp_path
    )
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        config = dict(run.config_json)
        config["targetless_result"] = {
            "task_type": "clustering",
            "estimator_id": fake_targetless_catalog.id,
            "result_artifact_id": result_id,
            "clustering_summary": {"cluster_count": 2, "noise_count": 0},
        }
        run.config_json = config
        db.commit()

    monkeypatch.setattr(visualization_routes, "load_dataset", lambda *_args: _frame())
    with targetless_store.factory() as db:
        response = visualization_routes.get_clustering_visualization(
            str(targetless_store.session_id), db,
            SimpleNamespace(id=targetless_store.owner_id),
            run_id=run_id, x="signal", y="aux", limit=100,
        )
    assert response.row_count == 2
    assert response.sample_count == 2
    assert response.source_row_scope == "loaded_sample"
    assert [(point["row_index"], point["source_row_id"], point["cluster_id"]) for point in response.data] == [
        (0, 100, 0), (1, 104, 1),
    ]
    assert "not a dimensionality reduction projection" in response.limitations[0]


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "novelty"),
    [
        ("anomaly_detection.isolation_forest", {"n_estimators": 25, "contamination": 0.1, "random_state": 11}, None),
        ("anomaly_detection.local_outlier_factor", {"n_neighbors": 4, "contamination": 0.1, "novelty": False}, False),
        ("anomaly_detection.local_outlier_factor", {"n_neighbors": 4, "contamination": 0.1, "novelty": True}, True),
        ("anomaly_detection.one_class_svm", {"nu": 0.1, "cache_size": 32.0}, None),
        ("anomaly_detection.elliptic_envelope", {"contamination": 0.1}, None),
    ],
)
def test_anomaly_models_use_targetless_worker_artifacts_and_scoring_contract(
    targetless_store, monkeypatch, tmp_path, estimator_id, parameters, novelty
):
    from app.api.routes import artifacts as artifact_routes
    from app.api.routes import runs
    from app.api.routes import visualizations as visualization_routes
    from app.config.settings import settings
    from app.core import report_generator
    from app.schemas.anomaly_detection import AnomalyScoreRequest
    from app.schemas.execution_configuration import TargetlessExecutionOptions
    from app.services import core_execution_service
    from app.services.anomaly_evaluation import orient_anomaly_scores
    from app.services.execution_configuration import validate_targetless_execution_configuration
    from app.services.targetless_artifacts import load_targetless_result_artifact

    frame = _anomaly_frame()
    options = TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="anomaly_detection",
        estimator_id=estimator_id,
        feature_columns=["signal", "aux"],
        evaluation_target_column="evaluation_label",
        evaluation_anomaly_label_value="anomaly",
        estimator_parameters=parameters,
    )
    configuration = validate_targetless_execution_configuration(
        str(targetless_store.session_id), options, frame
    )
    run_id = _create_run(targetless_store, configuration)
    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: False)

    assert task_module.run_targetless_task.run(run_id) == {"status": "success", "run_id": run_id}

    user = SimpleNamespace(id=targetless_store.owner_id)
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert run.status == "succeeded"
        summary = run.config_json["targetless_result"]
        assert summary["task_type"] == "anomaly_detection"
        assert summary["processed_row_count"] == len(frame)
        assert summary["anomaly_summary"]["processed_rows"] == len(frame)
        assert summary["anomaly_summary"]["external_evaluation"]["status"] == (
            "skipped" if novelty is True else "completed"
        )
        assert "evaluation_label" not in configuration.feature_columns
        assert "evaluation_label" not in summary

        artifacts = db.scalars(select(Artifact)).all()
        assert {item.artifact_type for item in artifacts} == {
            "notebook",
            "report",
            "targetless_model",
            "targetless_result",
        }
        model_artifact = next(item for item in artifacts if item.artifact_type == "targetless_model")
        result_artifact = next(item for item in artifacts if item.artifact_type == "targetless_result")
        assert model_artifact.meta["model_manifest"]["manifest_schema_version"] == 2
        assert model_artifact.meta["artifact_format_version"] == 1
        assert model_artifact.meta["targetless_metadata"]["input_columns"] == ["signal", "aux"]
        assert model_artifact.meta["targetless_metadata"]["anomaly_output_contract"]["estimator_parameters"] == parameters | {
            key: value for key, value in configuration.estimator_parameters.items() if key not in parameters
        }
        assert result_artifact.meta["targetless_metadata"]["output_scope"] == (
            None if novelty is True else "fitted_rows"
        )

        result_bundle = load_targetless_result_artifact(
            db,
            session_id=str(targetless_store.session_id),
            artifact_id=str(result_artifact.id),
            user_id=str(targetless_store.owner_id),
        )
        assert result_bundle["source_row_mapping"] == list(range(500, 500 + len(frame)))
        anomaly = result_bundle["anomaly_outputs"]
        assert anomaly["novelty"] is novelty
        assert anomaly["threshold"]["available"] is True
        assert anomaly["threshold"]["threshold_method"] == "fitted_offset"
        assert bool(summary["anomaly_summary"]["anomaly_score_quantiles"]) is not novelty
        if novelty is True:
            assert anomaly["model_label"] is anomaly["raw_score"] is anomaly["anomaly_score"] is None
            with pytest.raises(HTTPException) as page_error:
                artifact_routes.list_targetless_anomaly_results(
                    str(targetless_store.session_id), str(result_artifact.id), db, user
                )
            assert page_error.value.status_code == 409
        else:
            assert len(anomaly["model_label"]) == len(frame)
            assert len(anomaly["raw_score"]) == len(frame)
            assert set(np.unique(anomaly["model_label"])) <= {-1, 1}
            expected_direction = model_artifact.meta["model_manifest"]["anomaly_output_contract"]["raw_score_direction"]
            np.testing.assert_allclose(
                anomaly["anomaly_score"],
                orient_anomaly_scores(anomaly["raw_score"], expected_direction),
            )
            page = artifact_routes.list_targetless_anomaly_results(
                str(targetless_store.session_id), str(result_artifact.id), db, user,
                offset=2, limit=3,
            )
            assert page.total == len(frame)
            assert [item.source_row_id for item in page.items] == [502, 503, 504]
            assert page.items[0].normalized_label in {"inlier", "anomaly"}

        monkeypatch.setattr(visualization_routes, "load_dataset", lambda *_args: frame)
        visualization = visualization_routes.get_anomaly_visualization(
            str(targetless_store.session_id),
            db,
            user,
            run_id=run_id,
            x="signal",
            y="aux",
            limit=100,
        )
        assert visualization.row_count == len(frame)
        assert visualization.features == ["signal", "aux"]
        if novelty is True:
            assert visualization.fitted_row_outputs_available is False
            assert visualization.sample_count == 0
        else:
            assert visualization.fitted_row_outputs_available is True
            assert visualization.data[0].source_row_id == 500
            assert visualization.data[0].anomaly_score is not None

        listed = artifact_routes.list_artifacts(
            str(targetless_store.session_id), db, user
        )
        model_projection = next(item for item in listed if item.id == str(model_artifact.id))
        assert model_projection.anomaly_output_contract is not None
        assert model_projection.anomaly_summary["processed_rows"] == len(frame)

        method = "score_samples"
        record = frame.loc[0, ["signal", "aux"]].to_dict()
        if estimator_id == "anomaly_detection.local_outlier_factor" and novelty is False:
            with pytest.raises(HTTPException) as score_error:
                artifact_routes.score_targetless_anomalies(
                    str(targetless_store.session_id),
                    str(model_artifact.id),
                    AnomalyScoreRequest(records=[record]),
                    db,
                    user,
                )
            assert score_error.value.status_code == 409
        else:
            scored = artifact_routes.score_targetless_anomalies(
                str(targetless_store.session_id),
                str(model_artifact.id),
                AnomalyScoreRequest(records=[record], score_method=method),
                db,
                user,
            )
            assert scored.result_scope == "new_rows"
            assert len(scored.records) == 1
            assert scored.records[0].raw_score_method == method
            assert scored.records[0].normalized_label in {"inlier", "anomaly"}
            assert scored.records[0].anomaly_score == pytest.approx(
                orient_anomaly_scores(
                    np.asarray([scored.records[0].raw_score]),
                    scored.records[0].raw_score_direction,
                )[0]
            )
            if estimator_id == "anomaly_detection.isolation_forest":
                decision_scored = artifact_routes.score_targetless_anomalies(
                    str(targetless_store.session_id),
                    str(model_artifact.id),
                    AnomalyScoreRequest(records=[record], score_method="decision_function"),
                    db,
                    user,
                )
                assert decision_scored.records[0].raw_score_method == "decision_function"
                assert decision_scored.records[0].raw_score_direction == "lower_is_more_anomalous"
                assert decision_scored.threshold["threshold_method"] == "decision_boundary"

        monkeypatch.setattr(runs, "reconcile_run_task_state", lambda *_args: run)
        run_read = runs.get_run_status(
            run_id, db, SimpleNamespace(id=targetless_store.owner_id)
        )
        assert run_read.targetless_result is not None
        assert run_read.targetless_result.anomaly_summary["processed_rows"] == len(frame)
        if estimator_id == "anomaly_detection.isolation_forest":
            from app.services.targetless_artifacts import TargetlessArtifactError

            malformed = joblib.load(result_artifact.file_path)
            malformed["anomaly_outputs"]["anomaly_score"][0] += 5.0
            joblib.dump(malformed, result_artifact.file_path)
            metadata = dict(result_artifact.meta)
            metadata["artifact_sha256"] = hashlib.sha256(
                Path(result_artifact.file_path).read_bytes()
            ).hexdigest()
            result_artifact.meta = metadata
            db.flush()
            with pytest.raises(TargetlessArtifactError, match="Stored anomaly labels or scores"):
                load_targetless_result_artifact(
                    db,
                    session_id=str(targetless_store.session_id),
                    artifact_id=str(result_artifact.id),
                    user_id=str(targetless_store.owner_id),
                )


def test_agent_anomaly_tool_reuses_the_targetless_service_and_records_agent_run(
    targetless_store, monkeypatch
):
    from app.agents.pipeline_agent import executor

    frame = _anomaly_frame()
    run_id = str(uuid.uuid4())
    with targetless_store.factory() as db:
        db.add(AnalysisRun(
            id=run_id,
            session_id=targetless_store.session_id,
            requested_by=targetless_store.owner_id,
            status="running",
            task_id=run_id,
            config_json={"execution_kind": "agent"},
        ))
        db.commit()

    calls = []
    monkeypatch.setattr(executor.core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(executor, "_check_run_cancellation", lambda *_args: None)
    monkeypatch.setattr(executor, "is_cancellation_requested", lambda *_args: False)
    monkeypatch.setattr(executor, "emit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(executor, "record_effective_configuration", lambda *_args, **_kwargs: "agent-execution")
    monkeypatch.setattr(
        executor,
        "execute_targetless_configuration",
        lambda configuration, *_args, **_kwargs: calls.append(configuration) or {
            "estimator_id": configuration.estimator_id,
            "estimator_name": "Isolation Forest",
            "processed_row_count": len(frame),
            "input_feature_count": len(configuration.feature_columns),
            "anomaly_summary": {"processed_rows": len(frame)},
            "warnings": [],
            "result_artifact_id": "result-id",
            "model_artifact_id": "model-id",
        },
    )

    with targetless_store.factory() as db:
        outcome = executor.execute_tool(
            str(targetless_store.session_id),
            "run_anomaly_detection",
            {
                "estimator_id": "anomaly_detection.isolation_forest",
                "feature_columns": ["signal", "aux"],
                "evaluation_target_column": "evaluation_label",
                "anomaly_label_value": "anomaly",
            },
            db,
            run_id=run_id,
            user_id=str(targetless_store.owner_id),
        )
        persisted = db.get(AnalysisRun, run_id)

    assert outcome["ok"] is True
    assert outcome["task_type"] == "anomaly_detection"
    assert calls[0].task_type == "anomaly_detection"
    assert calls[0].feature_columns == ["signal", "aux"]
    assert calls[0].evaluation_anomaly_label_value == "anomaly"
    assert persisted.config_json["agent_targetless_execution"]["task_type"] == "anomaly_detection"
    assert persisted.config_json["targetless_result"]["anomaly_summary"]["processed_rows"] == len(frame)


@pytest.mark.parametrize("stop_reason", ["cancelled", "deadline"])
def test_anomaly_fit_checks_cancellation_and_deadline_before_scoring_or_persistence(
    targetless_store, monkeypatch, tmp_path, stop_reason
):
    from sklearn.ensemble import IsolationForest

    from app.config.settings import settings
    from app.services import core_execution_service, targetless_execution_service
    from app.services.core_execution_service import OperationCancelled
    from app.schemas.execution_configuration import TargetlessExecutionOptions

    frame = _anomaly_frame()
    configuration = validate_targetless_execution_configuration(
        str(targetless_store.session_id),
        TargetlessExecutionOptions(
            operation_kind="targetless",
            task_type="anomaly_detection",
            estimator_id="anomaly_detection.isolation_forest",
            feature_columns=["signal", "aux"],
            estimator_parameters={"n_estimators": 10, "random_state": 4},
        ),
        frame,
    )
    run_id = _create_run(targetless_store, configuration)
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(
        targetless_execution_service,
        "_artifact_directory",
        lambda *_args: pytest.fail("Stopped anomaly runs must not serialize artifacts."),
    )
    state = {"cancelled": False, "clock": 0.0}
    original_fit_predict = IsolationForest.fit_predict

    def finish_then_stop(estimator, matrix):
        result = original_fit_predict(estimator, matrix)
        if stop_reason == "cancelled":
            state["cancelled"] = True
        else:
            state["clock"] = 1_801.0
        return result

    monkeypatch.setattr(IsolationForest, "fit_predict", finish_then_stop)
    expected_error = (
        OperationCancelled
        if stop_reason == "cancelled"
        else targetless_execution_service.TargetlessExecutionDeadlineExceeded
    )
    with targetless_store.factory() as db, pytest.raises(expected_error):
        targetless_execution_service.execute_targetless_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: state["cancelled"],
            monotonic=lambda: state["clock"],
        )
    with targetless_store.factory() as db:
        assert db.scalars(select(Artifact)).all() == []


def _dimensionality_reduction_frame(rows: int = 24) -> pd.DataFrame:
    rng = np.random.RandomState(41)
    frame = pd.DataFrame({
        "signal": rng.normal(size=rows),
        "aux": rng.normal(size=rows),
        "third": rng.uniform(-2.0, 3.0, size=rows),
        "evaluation_label": ["unused"] * rows,
    })
    frame.attrs["_source_row_ids"] = list(range(2_000, 2_000 + rows))
    frame.attrs["_source_row_id_kind"] = "csv_row_position"
    frame.attrs["_source_row_scope"] = "full_source"
    frame.attrs["loading_metadata"] = {"sampling_applied": False}
    return frame


def _dimensionality_reduction_configuration(
    store,
    estimator_id: str,
    estimator_parameters: dict,
    *,
    frame: pd.DataFrame | None = None,
    preprocessing: dict | None = None,
):
    options = TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="dimensionality_reduction",
        estimator_id=estimator_id,
        feature_columns=["signal", "aux", "third"],
        evaluation_target_column="evaluation_label",
        estimator_parameters=estimator_parameters,
        preprocessing=preprocessing,
    )
    return validate_targetless_execution_configuration(
        str(store.session_id),
        options,
        frame if frame is not None else _dimensionality_reduction_frame(),
    )


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "preprocessing"),
    [
        ("dimensionality_reduction.pca", {"n_components": 1, "svd_solver": "arpack"}, None),
        ("dimensionality_reduction.incremental_pca", {"n_components": 1, "batch_size": 7}, None),
        ("dimensionality_reduction.truncated_svd", {"n_components": 1, "random_state": 3}, None),
        ("dimensionality_reduction.kernel_pca", {"n_components": 1, "eigen_solver": "auto"}, None),
        ("dimensionality_reduction.nmf", {"n_components": 1, "random_state": 3}, {"nonnegative_transform": "minmax"}),
        ("dimensionality_reduction.fast_ica", {"n_components": 1, "random_state": 3, "max_iter": 500}, None),
    ],
)
def test_dimensionality_reduction_persists_v3_model_and_mmap_results(
    targetless_store, monkeypatch, tmp_path, estimator_id, parameters, preprocessing
):
    from app.schemas.execution_configuration import TargetlessExecutionResultRead
    from app.config.settings import settings
    from app.services import core_execution_service, targetless_execution_service
    from app.services.targetless_artifacts import load_dimensionality_reduction_result_artifact

    frame = _dimensionality_reduction_frame()
    configuration = _dimensionality_reduction_configuration(
        targetless_store, estimator_id, parameters, frame=frame, preprocessing=preprocessing
    )
    run_id = _create_run(targetless_store, configuration)
    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    from app.core import report_generator
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda _html, path, **_kwargs: path.write_bytes(b"%PDF-test"),
    )
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    with targetless_store.factory() as db:
        result = targetless_execution_service.execute_targetless_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: False,
        )
        artifacts = db.scalars(select(Artifact)).all()
        assert {artifact.artifact_type for artifact in artifacts} == {
            "targetless_model", "targetless_result", "report", "notebook"
        }
        loaded = load_dimensionality_reduction_result_artifact(
            db,
            session_id=str(targetless_store.session_id),
            artifact_id=result["result_artifact_id"],
            user_id=str(targetless_store.owner_id),
        )
        assert loaded["manifest"]["manifest_schema_version"] == 3
        assert loaded["matrix"].shape == (len(frame), 1)
        assert loaded["source_row_mapping"] == list(range(2_000, 2_000 + len(frame)))
        if estimator_id == "dimensionality_reduction.pca":
            from app.api.routes import artifacts as artifact_routes
            from app.schemas.dimensionality_reduction import (
                DimensionalityReductionInverseRequest,
                DimensionalityReductionTransformRequest,
            )

            user = SimpleNamespace(id=targetless_store.owner_id)
            summary_response = artifact_routes.get_dimensionality_reduction_summary(
                str(targetless_store.session_id), result["result_artifact_id"], db, user
            )
            preview = artifact_routes.get_dimensionality_reduction_preview(
                str(targetless_store.session_id), result["result_artifact_id"], db, user,
                offset=1, limit=2, component_offset=0, component_limit=1,
            )
            manifest_response = artifact_routes.get_dimensionality_reduction_manifest(
                str(targetless_store.session_id), result["model_artifact_id"], db, user
            )
            transformed = artifact_routes.transform_dimensionality_reduction_records(
                str(targetless_store.session_id), result["model_artifact_id"],
                DimensionalityReductionTransformRequest(records=[{
                    "signal": 0.2, "aux": -0.1, "third": 1.7,
                }]), db, user,
            )
            reconstructed = artifact_routes.inverse_transform_dimensionality_reduction_records(
                str(targetless_store.session_id), result["model_artifact_id"],
                DimensionalityReductionInverseRequest(records=transformed.records), db, user,
            )
            assert summary_response.component_count == 1
            assert preview.items[0].source_row_id == 2_001
            assert preview.component_names == ["PC1"]
            assert manifest_response.capabilities["transform"] is True
            assert transformed.operation == "transform"
            assert set(transformed.records[0]) == {"PC1"}
            assert reconstructed.output_space == "prepared_feature_space"
            assert len(reconstructed.records[0]) == len(manifest_response.prepared_feature_names)
            with pytest.raises(HTTPException) as denied:
                artifact_routes.get_dimensionality_reduction_preview(
                    str(targetless_store.session_id), result["result_artifact_id"], db,
                    SimpleNamespace(id=targetless_store.other_id),
                )
            assert denied.value.status_code == 404

    parsed = TargetlessExecutionResultRead.model_validate(result)
    summary = parsed.dimensionality_reduction_summary
    assert parsed.task_type == "dimensionality_reduction"
    assert parsed.output_scope == "fitted_rows"
    assert parsed.processed_row_count == len(frame)
    assert parsed.output_feature_count == 1
    assert parsed.artifact_id == parsed.model_artifact_id
    assert parsed.model_artifact_id
    assert parsed.result_artifact_id
    assert summary is not None and summary.output_shape == [len(frame), 1]
    assert summary.source_row_mapping_sha256
    expected_name = {
        "dimensionality_reduction.pca": "PC1",
        "dimensionality_reduction.incremental_pca": "PC1",
        "dimensionality_reduction.truncated_svd": "SVD1",
        "dimensionality_reduction.kernel_pca": "KPC1",
        "dimensionality_reduction.nmf": "NMF1",
        "dimensionality_reduction.fast_ica": "IC1",
    }[estimator_id]
    assert summary.output_feature_names_preview == [expected_name]
    assert parsed.execution_metadata["manifest_schema_version"] == 3
    assert "model_artifact_sha256" in parsed.execution_metadata


def test_dimensionality_reduction_celery_run_registers_artifacts_and_typed_summary(
    targetless_store, monkeypatch, tmp_path
):
    from app.api.routes import runs
    from app.config.settings import settings
    from app.services import core_execution_service

    frame = _dimensionality_reduction_frame()
    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    from app.core import report_generator
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda _html, path, **_kwargs: path.write_bytes(b"%PDF-test"),
    )
    monkeypatch.setattr(runs, "lock_active_user", lambda *_args: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(runs.run_targetless_task, "apply_async", lambda **_kwargs: None)
    payload = runs.TargetlessRunRequest(
        session_id=str(targetless_store.session_id),
        execution_configuration=TargetlessExecutionOptions(
            operation_kind="targetless",
            task_type="dimensionality_reduction",
            estimator_id="dimensionality_reduction.pca",
            feature_columns=["signal", "aux", "third"],
            estimator_parameters={"n_components": 1, "svd_solver": "arpack"},
        ),
    )
    with targetless_store.factory() as db:
        accepted = runs.start_targetless_run(
            payload,
            db,
            SimpleNamespace(id=targetless_store.owner_id),
            idempotency_key="phase-44b-dr-worker",
        )
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    task_module = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task_module, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task_module, "is_cancellation_requested", lambda *_args: False)
    assert task_module.run_targetless_task.run(accepted.run_id) == {
        "status": "success",
        "run_id": accepted.run_id,
    }

    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, accepted.run_id)
        public = runs.get_run_status(
            accepted.run_id, db, SimpleNamespace(id=targetless_store.owner_id)
        )
        assert run.status == "succeeded"
        assert public.targetless_result is not None
        assert public.targetless_result.task_type == "dimensionality_reduction"
        assert public.targetless_result.artifact_id
        assert public.targetless_result.result_artifact_id
        assert run.user_response_json["limitations"] == []
        assert "transformed_values" not in run.config_json["targetless_result"]
        assert "source_row_mapping" not in run.config_json["targetless_result"]
        assert {artifact.artifact_type for artifact in db.scalars(select(Artifact)).all()} == {
            "targetless_model", "targetless_result", "report", "notebook"
        }
        deliverables = [artifact for artifact in db.scalars(select(Artifact)).all()
                        if artifact.artifact_type in {"report", "notebook"}]
        assert all(artifact.meta["run_id"] == accepted.run_id for artifact in deliverables)
        assert {artifact.meta["artifact_kind"] for artifact in deliverables} == {
            "dimensionality_reduction_report", "dimensionality_reduction_reproduction_notebook"
        }


@pytest.mark.parametrize("failed", ["report", "notebook"])
def test_dimensionality_reduction_deliverable_failure_keeps_result(targetless_store, monkeypatch, tmp_path, failed):
    from app.config.settings import settings
    from app.core import code_generator, report_generator
    from app.services import core_execution_service, targetless_execution_service

    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda _html, path, **_kwargs: path.write_bytes(b"%PDF-test"),
    )
    def fail(*_args, **_kwargs):
        raise RuntimeError("simulated generation failure")
    if failed == "report":
        monkeypatch.setattr(report_generator, "generate_dimensionality_reduction_report", fail)
    else:
        monkeypatch.setattr(code_generator, "generate_dimensionality_reduction_notebook", fail)
    frame = _dimensionality_reduction_frame()
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    configuration = _dimensionality_reduction_configuration(
        targetless_store, "dimensionality_reduction.pca", {"n_components": 2}, frame=frame,
    )
    run_id = _create_run(targetless_store, configuration)
    with targetless_store.factory() as db:
        result = targetless_execution_service.execute_targetless_configuration(
            configuration, db, run_id=run_id, user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: False,
        )
        types = {artifact.artifact_type for artifact in db.scalars(select(Artifact)).all()}
        assert {"targetless_model", "targetless_result"}.issubset(types)
        assert ("notebook" if failed == "report" else "report") in types
        assert failed not in types
        assert any(f"{failed} generation failed" in warning for warning in result["warnings"])


def test_dimensionality_reduction_visualization_uses_fitted_coordinates(targetless_store, monkeypatch, tmp_path):
    from app.api.routes import visualizations
    from app.config.settings import settings
    from app.services import core_execution_service, targetless_execution_service, targetless_report_service
    from app.services.targetless_artifacts import load_dimensionality_reduction_result_artifact

    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(targetless_report_service, "register_dimensionality_reduction_deliverables",
                        lambda *_args, **_kwargs: {
                            "report_artifact_id": None, "notebook_artifact_id": None, "warnings": [],
                        })
    frame = _dimensionality_reduction_frame(rows=24)
    configuration = _dimensionality_reduction_configuration(
        targetless_store, "dimensionality_reduction.pca", {"n_components": 2}, frame=frame,
    )
    run_id = _create_run(targetless_store, configuration)
    with targetless_store.factory() as db:
        result = targetless_execution_service.execute_targetless_configuration(
            configuration, db, run_id=run_id, user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: False,
        )
        run = db.get(AnalysisRun, run_id)
        run.config_json = {**run.config_json, "targetless_result": result}
        db.commit()
        response = visualizations.get_dimensionality_reduction_visualization(
            str(targetless_store.session_id), db, SimpleNamespace(id=targetless_store.owner_id),
            run_id=run_id, x=1, y=0, limit=5,
        )
        loaded = load_dimensionality_reduction_result_artifact(
            db, session_id=str(targetless_store.session_id),
            artifact_id=result["result_artifact_id"], user_id=str(targetless_store.owner_id),
        )
        assert response.component_names == ["PC1", "PC2"]
        assert response.sample_count == 5 and response.row_count == len(frame)
        assert response.diagnostics["ratio_total"] > 0
        for point in response.data:
            index = point["row_index"]
            assert point["source_row_id"] == loaded["source_row_mapping"][index]
            assert point["x"] == pytest.approx(loaded["matrix"][index, 1])
            assert point["y"] == pytest.approx(loaded["matrix"][index, 0])


def test_kernel_pca_resource_preflight_rejects_before_estimator_construction(
    targetless_store, monkeypatch
):
    from dataclasses import replace

    from scipy.sparse import csr_matrix

    from app.core import model_catalog
    from app.services import core_execution_service, targetless_execution_service
    from app.services.targetless_execution_service import TargetlessExecutionError

    frame = _dimensionality_reduction_frame(rows=5_000)
    frame["third"] = np.resize(np.array(["alpha", "beta", "gamma"]), len(frame))
    original = model_catalog.get_estimator_spec(
        "dimensionality_reduction.kernel_pca", task_type="dimensionality_reduction"
    )
    constructions = []

    def factory():
        constructions.append(True)
        return original.factory()

    spec = replace(original, factory=factory)
    resolver = model_catalog.get_estimator_spec

    def resolve(identifier, *, task_type=None):
        if identifier == spec.id:
            return spec
        return resolver(identifier, task_type=task_type)

    monkeypatch.setattr(model_catalog, "get_estimator_spec", resolve)
    monkeypatch.setattr(
        csr_matrix,
        "toarray",
        lambda *_args, **_kwargs: pytest.fail(
            "Kernel PCA sparse features must remain sparse through resource preflight."
        ),
    )
    configuration = _dimensionality_reduction_configuration(
        targetless_store,
        spec.id,
        {"n_components": 1, "eigen_solver": "arpack"},
        frame=frame,
    )
    run_id = _create_run(targetless_store, configuration)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    with targetless_store.factory() as db, pytest.raises(
        TargetlessExecutionError, match="Kernel PCA may require"
    ):
        targetless_execution_service.execute_targetless_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: False,
        )
    assert constructions == []


def test_incremental_pca_batches_preserve_row_order(
    targetless_store,
):
    from app.services.dimensionality_reduction_execution import (
        _incremental_batches,
        execute_dimensionality_reduction,
    )
    from app.services.targetless_preparation import TargetlessFeaturePreparationResult

    rows = 12
    matrix = np.random.RandomState(23).normal(size=(rows, 3))
    configuration = _dimensionality_reduction_configuration(
        targetless_store,
        "dimensionality_reduction.incremental_pca",
        {"n_components": 2, "batch_size": 7},
        frame=_dimensionality_reduction_frame(rows=rows),
    )
    prepared = TargetlessFeaturePreparationResult(
        resolved_input_columns=("signal", "aux", "third"),
        output_feature_names=("signal", "aux", "third"),
        matrix=matrix,
        fitted_pipeline=None,
        input_row_count=rows,
        output_row_count=rows,
        input_feature_count=3,
        output_feature_count=3,
        representation="dense",
        source_row_scope="full_source",
        original_source_row_count=rows,
        source_row_id_kind="test_row",
        source_row_mapping=tuple(range(rows)),
        dropped_features=(),
        warnings=(),
        resource_usage={
            "output_memory_bytes": int(matrix.nbytes),
            "actual_working_set_estimate_bytes": int(matrix.nbytes),
        },
    )
    assert _incremental_batches(rows, 7, 2) == ((0, 6), (6, 12))
    spec = model_catalog.get_estimator_spec(
        "dimensionality_reduction.incremental_pca", task_type="dimensionality_reduction"
    )

    def make_estimator():
        estimator = spec.factory()
        estimator.set_params(**configuration.estimator_parameters)
        return estimator

    outcome = execute_dimensionality_reduction(
        spec,
        prepared,
        configuration,
        prepare_estimator=make_estimator,
        checkpoint=lambda _stage: None,
    )
    assert outcome.transformed_values.shape == (rows, 2)
    assert np.allclose(outcome.transformed_values, outcome.estimator.transform(matrix))


@pytest.mark.parametrize("stop_reason", ["cancelled", "deadline"])
def test_dimensionality_reduction_checks_stop_conditions_before_result_finalization(
    targetless_store, monkeypatch, stop_reason
):
    from sklearn.decomposition import PCA

    from app.services import core_execution_service, targetless_execution_service
    from app.services.core_execution_service import OperationCancelled
    from app.services.targetless_execution_service import TargetlessExecutionDeadlineExceeded

    frame = _dimensionality_reduction_frame()
    configuration = _dimensionality_reduction_configuration(
        targetless_store,
        "dimensionality_reduction.pca",
        {"n_components": 1, "svd_solver": "arpack"},
        frame=frame,
    )
    run_id = _create_run(targetless_store, configuration)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(
        targetless_execution_service,
        "_artifact_directory",
        lambda *_args: pytest.fail("Stopped DR runs must not create artifact directories."),
    )
    state = {"cancelled": False, "clock": 0.0}
    original_fit_transform = PCA.fit_transform

    def fit_then_stop(estimator, matrix):
        result = original_fit_transform(estimator, matrix)
        if stop_reason == "cancelled":
            state["cancelled"] = True
        else:
            state["clock"] = 1_801.0
        return result

    monkeypatch.setattr(PCA, "fit_transform", fit_then_stop)
    expected_error = (
        OperationCancelled
        if stop_reason == "cancelled"
        else TargetlessExecutionDeadlineExceeded
    )
    with targetless_store.factory() as db, pytest.raises(expected_error):
        targetless_execution_service.execute_targetless_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=str(targetless_store.owner_id),
            cancellation_requested=lambda: state["cancelled"],
            monotonic=lambda: state["clock"],
        )
    with targetless_store.factory() as db:
        assert db.scalars(select(Artifact)).all() == []


def test_fast_ica_sparse_input_is_converted_only_after_resource_preflight(
    targetless_store, monkeypatch
):
    from scipy import sparse

    from app.services import dimensionality_reduction_execution as dr_execution
    from app.services.targetless_preparation import TargetlessFeaturePreparationResult

    rows = 24
    dense = np.random.RandomState(31).normal(size=(rows, 3))
    state = {"preflight_complete": False, "conversions": 0}

    class ConversionObservedCSR(sparse.csr_matrix):
        def toarray(self, *args, **kwargs):
            assert state["preflight_complete"]
            state["conversions"] += 1
            return super().toarray(*args, **kwargs)

    matrix = ConversionObservedCSR(dense)
    configuration = _dimensionality_reduction_configuration(
        targetless_store,
        "dimensionality_reduction.fast_ica",
        {"n_components": 1, "random_state": 3, "max_iter": 500},
    )
    prepared = TargetlessFeaturePreparationResult(
        resolved_input_columns=("signal", "aux", "third"),
        output_feature_names=("signal", "aux", "third"),
        matrix=matrix,
        fitted_pipeline=None,
        input_row_count=rows,
        output_row_count=rows,
        input_feature_count=3,
        output_feature_count=3,
        representation="sparse",
        source_row_scope="full_source",
        original_source_row_count=rows,
        source_row_id_kind="test_row",
        source_row_mapping=tuple(range(rows)),
        dropped_features=(),
        warnings=(),
        resource_usage={
            "output_memory_bytes": int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
            "actual_working_set_estimate_bytes": int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
        },
    )
    spec = model_catalog.get_estimator_spec(
        "dimensionality_reduction.fast_ica", task_type="dimensionality_reduction"
    )
    original_estimate = dr_execution.estimate_dimensionality_reduction_resources

    def estimate(*args, **kwargs):
        result = original_estimate(*args, **kwargs)
        state["preflight_complete"] = True
        return result

    monkeypatch.setattr(dr_execution, "estimate_dimensionality_reduction_resources", estimate)

    def make_estimator():
        assert state["preflight_complete"]
        estimator = spec.factory()
        estimator.set_params(**configuration.estimator_parameters)
        return estimator

    outcome = dr_execution.execute_dimensionality_reduction(
        spec,
        prepared,
        configuration,
        prepare_estimator=make_estimator,
        checkpoint=lambda _stage: None,
    )
    assert outcome.transformed_values.shape == (rows, 1)
    assert state["preflight_complete"] is True
    assert state["conversions"] == 1


def test_fast_ica_targetless_preparation_can_defer_sparse_densification(targetless_store):
    from scipy import sparse

    from app.services.targetless_preparation import prepare_targetless_features

    frame = _dimensionality_reduction_frame()
    frame["third"] = np.resize(np.array(["alpha", "beta", "gamma"]), len(frame))
    configuration = _dimensionality_reduction_configuration(
        targetless_store,
        "dimensionality_reduction.fast_ica",
        {"n_components": 1, "random_state": 3, "max_iter": 500},
        frame=frame,
    )

    prepared = prepare_targetless_features(
        frame, configuration, defer_dense_conversion=True
    )

    assert sparse.issparse(prepared.matrix)
    assert prepared.representation == "sparse"


def test_dimensionality_reduction_resource_estimate_detects_integer_overflow():
    from app.services.dimensionality_reduction_execution import (
        MAX_ESTIMATE_BYTES,
        DimensionalityReductionExecutionError,
        _checked_product,
    )

    with pytest.raises(DimensionalityReductionExecutionError, match="safe integer range"):
        _checked_product("test matrix", MAX_ESTIMATE_BYTES, 2)


def test_nmf_rejects_negative_prepared_values_before_estimator_construction(
    targetless_store,
):
    from app.services.dimensionality_reduction_execution import (
        DimensionalityReductionExecutionError,
        execute_dimensionality_reduction,
    )
    from app.services.targetless_preparation import TargetlessFeaturePreparationResult

    matrix = np.array([
        [-0.1, 0.2, 0.3],
        [0.2, 0.3, 0.4],
        [0.3, 0.4, 0.5],
        [0.4, 0.5, 0.6],
    ])
    configuration = _dimensionality_reduction_configuration(
        targetless_store,
        "dimensionality_reduction.nmf",
        {"n_components": 1},
        frame=_dimensionality_reduction_frame(rows=4),
        preprocessing={"nonnegative_transform": "minmax"},
    )
    prepared = TargetlessFeaturePreparationResult(
        resolved_input_columns=("signal", "aux", "third"),
        output_feature_names=("signal", "aux", "third"),
        matrix=matrix,
        fitted_pipeline=None,
        input_row_count=4,
        output_row_count=4,
        input_feature_count=3,
        output_feature_count=3,
        representation="dense",
        source_row_scope="full_source",
        original_source_row_count=4,
        source_row_id_kind="test_row",
        source_row_mapping=tuple(range(4)),
        dropped_features=(),
        warnings=(),
        resource_usage={
            "output_memory_bytes": int(matrix.nbytes),
            "actual_working_set_estimate_bytes": int(matrix.nbytes),
        },
    )
    spec = model_catalog.get_estimator_spec(
        "dimensionality_reduction.nmf", task_type="dimensionality_reduction"
    )

    with pytest.raises(DimensionalityReductionExecutionError, match="nonnegative"):
        execute_dimensionality_reduction(
            spec,
            prepared,
            configuration,
            prepare_estimator=lambda: pytest.fail(
                "NMF must reject negative values before estimator construction."
            ),
            checkpoint=lambda _stage: None,
        )


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "rows", "features", "preprocessing"),
    [
        (
            "dimensionality_reduction.fast_ica",
            {"n_components": 1, "random_state": 3},
            300,
            500,
            None,
        ),
        (
            "dimensionality_reduction.pca",
            {"n_components": 1, "svd_solver": "covariance_eigh"},
            1_000,
            200,
            None,
        ),
    ],
)
def test_dense_conversion_and_pca_workspace_budget_reject_before_estimator_creation(
    targetless_store,
    monkeypatch,
    estimator_id,
    parameters,
    rows,
    features,
    preprocessing,
):
    from scipy import sparse

    from app.schemas.execution_configuration import TargetlessResourceLimits
    from app.services.dimensionality_reduction_execution import (
        DimensionalityReductionExecutionError,
        execute_dimensionality_reduction,
    )
    from app.services.targetless_preparation import TargetlessFeaturePreparationResult

    matrix = sparse.eye(rows, features, format="csr", dtype=np.float64)
    configuration = _dimensionality_reduction_configuration(
        targetless_store,
        estimator_id,
        parameters,
        frame=_dimensionality_reduction_frame(rows=max(rows, 4)),
        preprocessing=preprocessing,
    )
    configuration = configuration.model_copy(update={
        "resource_limits": TargetlessResourceLimits.model_validate({
            **configuration.resource_limits.model_dump(),
            "max_memory_mb": 1,
        })
    })
    sparse_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
    prepared = TargetlessFeaturePreparationResult(
        resolved_input_columns=("signal", "aux", "third"),
        output_feature_names=tuple(f"feature_{index}" for index in range(features)),
        matrix=matrix,
        fitted_pipeline=None,
        input_row_count=rows,
        output_row_count=rows,
        input_feature_count=3,
        output_feature_count=features,
        representation="sparse",
        source_row_scope="full_source",
        original_source_row_count=rows,
        source_row_id_kind="test_row",
        source_row_mapping=tuple(range(rows)),
        dropped_features=(),
        warnings=(),
        resource_usage={
            "output_memory_bytes": sparse_bytes,
            "actual_working_set_estimate_bytes": sparse_bytes,
        },
    )
    spec = model_catalog.get_estimator_spec(estimator_id, task_type="dimensionality_reduction")
    constructed = []

    def make_estimator():
        constructed.append(True)
        return spec.factory()

    with pytest.raises(DimensionalityReductionExecutionError, match="exceed|above"):
        execute_dimensionality_reduction(
            spec,
            prepared,
            configuration,
            prepare_estimator=make_estimator,
            checkpoint=lambda _stage: None,
        )
    assert constructed == []
