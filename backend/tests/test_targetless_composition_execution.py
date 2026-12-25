"""Focused composite execution, publication and lifecycle tests."""

from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from app.db.base import Base
from app.db.models import AnalysisRun, Artifact, Session as DatasetSession, User
from app.schemas.targetless_composition import TargetlessCompositionConfiguration
from app.services.execution_configuration import _targetless_resource_limits


@pytest.fixture
def targetless_store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        user = User(email="composition@example.test", hashed_password="test")
        db.add(user)
        db.flush()
        session = DatasetSession(
            user_id=user.id,
            name="composition",
            source_type="upload",
            source_path="test.csv",
        )
        db.add(session)
        db.commit()
        store = SimpleNamespace(
            factory=factory, owner_id=user.id, session_id=session.id
        )
    yield store
    engine.dispose()


def _install_fake_lease(monkeypatch):
    from app.tasks import targetless_tasks

    class Lease:
        def __init__(self, *_):
            pass

        def acquire(self):
            return True

        def start_heartbeat(self):
            pass

        def renew_once(self):
            return True

        def close(self):
            pass

    monkeypatch.setattr(targetless_tasks, "RunExecutionLease", Lease)
    return targetless_tasks


@pytest.fixture
def frame():
    rng = np.random.default_rng(11)
    values = np.vstack([rng.normal(0, 0.2, (8, 3)), rng.normal(8, 0.2, (8, 3))])
    data = pd.DataFrame(values, columns=["a", "b", "c"])
    data.attrs["_source_row_ids"] = list(range(100, 132, 2))
    data.attrs["_source_row_id_kind"] = "source_row_position"
    data.attrs["_source_row_scope"] = "loaded_sample"
    data.attrs["loading_metadata"] = {
        "sampling_applied": True,
        "original_row_count": 40,
    }
    return data


def configuration(store):
    return TargetlessCompositionConfiguration.model_validate(
        {
            "operation_kind": "targetless_composition",
            "session_id": str(store.session_id),
            "feature_columns": ["a", "b", "c"],
            "resource_limits": _targetless_resource_limits().model_dump(),
            "stages": [
                {
                    "stage": "dimensionality_reduction",
                    "estimator_id": "dimensionality_reduction.pca",
                    "output_component_count": 2,
                    "estimator_parameters": {"svd_solver": "full"},
                },
                {
                    "stage": "clustering",
                    "estimator_id": "clustering.kmeans",
                    "estimator_parameters": {"n_clusters": 2, "random_state": 17},
                },
            ],
        }
    )


@pytest.fixture
def queued(targetless_store, frame, monkeypatch, tmp_path):
    from app.api.routes import runs
    from app.config.settings import settings
    from app.services import core_execution_service

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(runs, "lock_active_user", lambda *_: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_: frame)
    dispatches = []
    monkeypatch.setattr(
        runs.run_targetless_task, "apply_async", lambda **kw: dispatches.append(kw)
    )
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_: frame)
    task = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task, "is_cancellation_requested", lambda *_: False)
    payload = runs.TargetlessRunRequest(
        session_id=str(targetless_store.session_id),
        execution_configuration=configuration(targetless_store),
    )
    user = SimpleNamespace(id=targetless_store.owner_id)
    with targetless_store.factory() as db:
        accepted = runs.start_targetless_run(
            payload, db, user, idempotency_key="composition-test"
        )
    with targetless_store.factory() as db:
        replay = runs.start_targetless_run(
            payload, db, user, idempotency_key="composition-test"
        )
    assert replay.run_id == accepted.run_id
    assert dispatches == [{"args": [accepted.run_id], "task_id": accepted.run_id}]
    return accepted.run_id, task


def test_composition_single_load_handoff_and_publication(
    targetless_store, queued, frame, monkeypatch
):
    from app.services import (
        core_execution_service,
        targetless_composition_execution as composition,
    )
    from app.services.targetless_artifacts import (
        load_dimensionality_reduction_result_artifact,
        load_targetless_result_artifact,
    )

    run_id, task = queued
    calls, matrices = [], []
    original_prepare = composition.prepare_targetless_features
    original_dr = composition.execute_dimensionality_reduction
    original_fit = KMeans.fit_predict

    def load(*_):
        calls.append("load")
        return frame

    def prepare(*args, **kwargs):
        calls.append("prepare")
        return original_prepare(*args, **kwargs)

    def dr(*args, **kwargs):
        calls.append("dr")
        outcome = original_dr(*args, **kwargs)
        matrices.append(outcome.transformed_values)
        return outcome

    def fit(estimator, matrix, *args, **kwargs):
        calls.append("cluster")
        assert matrix is matrices[0]
        assert estimator.get_params()["random_state"] == 17
        return original_fit(estimator, matrix, *args, **kwargs)

    monkeypatch.setattr(core_execution_service, "load_dataset", load)
    monkeypatch.setattr(composition, "prepare_targetless_features", prepare)
    monkeypatch.setattr(composition, "execute_dimensionality_reduction", dr)
    monkeypatch.setattr(KMeans, "fit_predict", fit)
    with threadpool_limits(limits=1):
        assert task.run_targetless_task.run(run_id)["status"] == "success"
    assert calls == ["load", "prepare", "dr", "cluster"]
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert run.status == "succeeded"
        provenance = run.config_json["composition_provenance"]
        assert provenance["status"] == "completed"
        assert [stage["status"] for stage in provenance["stages"]] == [
            "completed",
            "completed",
        ]
        assert provenance["component_schema"]["names_preview"] == ["PC1", "PC2"]
        assert provenance["resources"]["peak_estimate_bytes"] > 0
        dr_refs, cluster_refs = [stage["artifacts"] for stage in provenance["stages"]]
        args = {
            "session_id": str(targetless_store.session_id),
            "user_id": str(targetless_store.owner_id),
        }
        dr_result = load_dimensionality_reduction_result_artifact(
            db, artifact_id=dr_refs["result_artifact_id"], **args
        )
        cluster_result = load_targetless_result_artifact(
            db, artifact_id=cluster_refs["result_artifact_id"], **args
        )
        np.testing.assert_allclose(dr_result["matrix"], matrices[0])
        assert cluster_result["source_row_mapping"] == list(range(100, 132, 2))
        cluster_model = db.get(Artifact, cluster_refs["model_artifact_id"])
        assert (
            cluster_model.meta["targetless_metadata"]["composition"][
                "input_model_artifact_id"
            ]
            == dr_refs["model_artifact_id"]
        )
        assert len(cluster_result["fitted_row_outputs"]["fit_predict"]) == len(frame)
        artifacts = db.scalars(select(Artifact)).all()
        # 2 stage models + 2 stage results + composition report + notebook (P6).
        assert len(artifacts) == 6 and all(
            a.meta["run_id"] == run_id for a in artifacts
        )
        assert sorted(a.artifact_type for a in artifacts) == [
            "notebook", "report", "targetless_model", "targetless_model",
            "targetless_result", "targetless_result",
        ]


@pytest.mark.parametrize(
    "failure", ["dr", "mapping", "cluster", "evaluation", "publication", "budget"]
)
def test_failures_do_not_publish_partial_stages(
    targetless_store, queued, monkeypatch, tmp_path, failure
):
    from app.services import (
        targetless_composition_execution as composition,
        clustering_core,
    )
    from app.services import targetless_composition_persistence as persistence

    run_id, task = queued

    def fail(*_args, **_kwargs):
        raise ValueError("deliberate failure")

    if failure == "dr":
        monkeypatch.setattr(composition, "execute_dimensionality_reduction", fail)
    elif failure == "mapping":
        original = composition.execute_dimensionality_reduction

        def wrong_mapping(*args, **kwargs):
            return replace(
                original(*args, **kwargs), source_row_mapping_sha256="0" * 64
            )

        monkeypatch.setattr(
            composition, "execute_dimensionality_reduction", wrong_mapping
        )
    elif failure == "cluster":
        monkeypatch.setattr(composition, "fit_clustering", fail)
    elif failure == "evaluation":
        monkeypatch.setattr(clustering_core, "evaluate_clustering", fail)
    elif failure == "publication":
        monkeypatch.setattr(persistence, "persist_clustering_stage", fail)
    else:
        monkeypatch.setattr(composition, "_resource_plan", fail)
        monkeypatch.setattr(
            composition,
            "execute_dimensionality_reduction",
            lambda *_a, **_k: pytest.fail("fit started"),
        )
    with threadpool_limits(limits=1):
        assert task.run_targetless_task.run(run_id)["status"] == "failed"
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert run.status == "failed"
        snapshot = run.config_json["composition_provenance"]
        assert snapshot["status"] == "failed"
        assert [s["status"] for s in snapshot["stages"]] == (
            ["failed", "skipped"]
            if failure in {"dr", "mapping", "budget"}
            else ["completed", "failed"]
        )
        assert not db.scalars(select(Artifact)).all()
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_cancel_between_stages(targetless_store, queued, monkeypatch):
    from app.services import targetless_composition_execution as composition

    run_id, task = queued
    original = composition._save

    def save(db, run, snapshot):
        original(db, run, snapshot)
        if snapshot.stages[0].status == "completed":
            monkeypatch.setattr(
                composition,
                "fit_clustering",
                lambda *_a, **_k: pytest.fail("cluster started"),
            )
            monkeypatch.setattr(task, "is_cancellation_requested", lambda *_: True)

    monkeypatch.setattr(composition, "_save", save)
    with threadpool_limits(limits=1):
        task.run_targetless_task.run(run_id)
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert run.status == "cancelled"
        assert [
            s["status"] for s in run.config_json["composition_provenance"]["stages"]
        ] == ["completed", "cancelled"]
        assert not db.scalars(select(Artifact)).all()


def test_cancel_before_execution_records_skipped_stage(
    targetless_store, queued, monkeypatch
):
    run_id, task = queued
    monkeypatch.setattr(task, "is_cancellation_requested", lambda *_: True)
    assert task.run_targetless_task.run(run_id)["status"] == "cancelled"
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        assert [
            s["status"] for s in run.config_json["composition_provenance"]["stages"]
        ] == ["cancelled", "skipped"]
        assert not db.scalars(select(Artifact)).all()


@pytest.mark.parametrize("scope", ["full_source", "loaded_sample", "provided_frame"])
def test_shared_row_scopes(targetless_store, queued, frame, scope):
    run_id, task = queued
    frame.attrs.clear()
    if scope != "provided_frame":
        frame.attrs["_source_row_ids"] = list(range(100, 132, 2))
        frame.attrs["_source_row_id_kind"] = "source_row_position"
        frame.attrs["_source_row_scope"] = scope
    expected = (
        list(range(len(frame)))
        if scope == "provided_frame"
        else list(range(100, 132, 2))
    )
    with threadpool_limits(limits=1):
        assert task.run_targetless_task.run(run_id)["status"] == "success"
    from app.services.targetless_artifacts import load_targetless_result_artifact

    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, run_id)
        snapshot = run.config_json["composition_provenance"]
        assert snapshot["row_alignment"]["scope"] == scope
        result_id = snapshot["stages"][1]["artifacts"]["result_artifact_id"]
        result = load_targetless_result_artifact(
            db,
            session_id=str(targetless_store.session_id),
            user_id=str(targetless_store.owner_id),
            artifact_id=result_id,
        )
        assert result["source_row_mapping"] == expected
        assert len(result["fitted_row_outputs"]["fit_predict"]) == len(expected)


def test_resource_plan_uses_component_width_and_rejects_tight_budget(
    targetless_store, frame, monkeypatch
):
    from app.core import model_catalog
    from app.services import targetless_composition_execution as composition
    from app.services.clustering_core import ClusteringFitConfiguration

    config = configuration(targetless_store)
    dr_config, parameters = composition.resolve_composition(
        config, str(targetless_store.session_id), frame
    )
    prepared = composition.prepare_targetless_features(
        frame, dr_config, defer_dense_conversion=True
    )
    spec = model_catalog.get_estimator_spec(dr_config.estimator_id)
    cluster = ClusteringFitConfiguration(
        "clustering.kmeans", parameters, config.resource_limits
    )
    seen = []
    original = composition.estimate_clustering_resources

    def observe(*args, **kwargs):
        seen.append(kwargs["features"])
        return original(*args, **kwargs)

    monkeypatch.setattr(composition, "estimate_clustering_resources", observe)
    plan = composition._resource_plan(prepared, spec, dr_config, cluster)
    assert (
        seen == [2]
        and plan.peak_estimate_bytes
        <= config.resource_limits.max_memory_mb * 1024 * 1024
    )
    tight = dr_config.model_copy(
        update={
            "resource_limits": dr_config.resource_limits.model_copy(
                update={"max_memory_mb": 1}
            )
        }
    )
    with pytest.raises(ValueError, match="budget|estimate|memory"):
        composition._resource_plan(
            prepared,
            spec,
            tight,
            replace(cluster, resource_limits=tight.resource_limits),
        )


def test_kernel_pca_workspace_is_included(targetless_store, frame):
    from app.core import model_catalog
    from app.services import targetless_composition_execution as composition
    from app.services.clustering_core import ClusteringFitConfiguration

    data = configuration(targetless_store).model_dump()
    data["stages"][0].update(
        estimator_id="dimensionality_reduction.kernel_pca", estimator_parameters={}
    )
    config = TargetlessCompositionConfiguration.model_validate(data)
    dr, parameters = composition.resolve_composition(
        config, str(targetless_store.session_id), frame
    )
    prepared = composition.prepare_targetless_features(
        frame, dr, defer_dense_conversion=True
    )
    spec = model_catalog.get_estimator_spec(dr.estimator_id)
    cluster = ClusteringFitConfiguration(
        "clustering.kmeans", parameters, config.resource_limits
    )
    plan = composition._resource_plan(prepared, spec, dr, cluster)
    assert plan.dr_workspace_estimate_bytes >= len(frame) ** 2 * 8
    assert plan.peak_estimate_bytes == max(
        plan.preparation_peak_bytes,
        plan.dr_peak_bytes,
        plan.clustering_peak_bytes,
        plan.persistence_peak_bytes,
    )


def test_deadline_is_shared_across_stages(targetless_store, queued, monkeypatch):
    from app.services import (
        targetless_composition_execution as composition,
        targetless_execution_service as service,
    )

    run_id, _ = queued
    clock = [0.0]
    original = composition.execute_dimensionality_reduction

    def advance_after_dr(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] = 100_000.0
        return result

    monkeypatch.setattr(
        composition, "execute_dimensionality_reduction", advance_after_dr
    )
    monkeypatch.setattr(
        composition, "fit_clustering", lambda *_a, **_k: pytest.fail("cluster started")
    )
    with targetless_store.factory() as db, threadpool_limits(limits=1):
        with pytest.raises(service.TargetlessExecutionDeadlineExceeded):
            service.execute_targetless_configuration(
                configuration(targetless_store),
                db,
                run_id=run_id,
                user_id=str(targetless_store.owner_id),
                cancellation_requested=lambda: False,
                monotonic=lambda: clock[0],
            )
        run = db.get(AnalysisRun, run_id)
        assert [
            s["status"] for s in run.config_json["composition_provenance"]["stages"]
        ] == ["completed", "failed"]
        assert not db.scalars(select(Artifact)).all()
