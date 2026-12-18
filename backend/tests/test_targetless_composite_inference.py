"""Focused tests for completed composition inference."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from tests import test_targetless_composition_execution as composition_tests
from app.db.models import AnalysisRun
from app.services.targetless_composite_inference import (
    CompositeInferenceError,
    load_composition,
    predict_composition,
)

frame = composition_tests.frame
queued = composition_tests.queued
targetless_store = composition_tests.targetless_store


@pytest.fixture
def completed(targetless_store, queued):
    run_id, task = queued
    with threadpool_limits(limits=1):
        assert task.run_targetless_task.run(run_id)["status"] == "success"
    return run_id


def test_resolves_and_predicts_without_refitting(
    targetless_store, completed, frame, monkeypatch
):
    with targetless_store.factory() as db:
        model = load_composition(
            db,
            session_id=str(targetless_store.session_id),
            run_id=completed,
            user_id=str(targetless_store.owner_id),
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected fitting")

    for item in (model.pipeline, model.dr, model.clustering):
        monkeypatch.setattr(item, "fit", forbidden)
        if hasattr(item, "fit_transform"):
            monkeypatch.setattr(item, "fit_transform", forbidden)
        for name in ("fit_predict", "partial_fit"):
            if hasattr(item, name):
                monkeypatch.setattr(item, name, forbidden)
    records = frame.iloc[::-1].to_dict("records") * 5
    with threadpool_limits(limits=1):
        result = predict_composition(model, records)
        prepared = model.pipeline.transform(
            pd.DataFrame(records, columns=model.description.input_columns)
        )
        expected = model.dr.transform(prepared)
        labels = model.clustering.predict(expected)
    np.testing.assert_allclose(result.coordinates, expected)
    np.testing.assert_array_equal(result.cluster_assignments, labels)
    assert result.row_indices == list(range(len(records)))
    assert result.chunked and result.component_names == ["PC1", "PC2"]


@pytest.mark.parametrize(
    "change", ["incomplete", "missing", "association", "parameters"]
)
def test_inconsistent_runs_rejected(targetless_store, completed, change):
    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, completed)
        config = dict(run.config_json)
        if change == "incomplete":
            run.status = "failed"
        elif change == "missing":
            config["composition_provenance"]["stages"][0]["artifacts"][
                "model_artifact_id"
            ] = "missing"
        elif change == "association":
            config["composition_provenance"]["run_id"] = "other"
        else:
            config["composition_provenance"]["stages"][1]["approved_parameters"][
                "n_clusters"
            ] = 3
        run.config_json = config
        db.commit()
        with pytest.raises(CompositeInferenceError):
            load_composition(
                db,
                session_id=str(targetless_store.session_id),
                run_id=completed,
                user_id=str(targetless_store.owner_id),
            )


def test_input_and_resource_errors(targetless_store, completed):
    with targetless_store.factory() as db:
        model = load_composition(
            db,
            session_id=str(targetless_store.session_id),
            run_id=completed,
            user_id=str(targetless_store.owner_id),
        )
    with pytest.raises(CompositeInferenceError, match="exactly"):
        predict_composition(model, [{"a": 1}])
    with pytest.raises(CompositeInferenceError, match="numeric"):
        predict_composition(model, [{"a": "bad", "b": 2, "c": 3}])
    from dataclasses import replace

    with pytest.raises(CompositeInferenceError) as error:
        predict_composition(replace(model, memory_bytes=10), [{"a": 1, "b": 2, "c": 3}])
    assert error.value.status == 413
    with pytest.raises(CompositeInferenceError):
        predict_composition(replace(model, max_rows=1), [{"a": 1, "b": 2, "c": 3}] * 2)


def test_workspace_preflight_precedes_transform(
    targetless_store, completed, monkeypatch
):
    from dataclasses import replace

    with targetless_store.factory() as db:
        model = load_composition(
            db,
            session_id=str(targetless_store.session_id),
            run_id=completed,
            user_id=str(targetless_store.owner_id),
        )
    monkeypatch.setattr(
        model.pipeline, "transform", lambda _: pytest.fail("unexpected transform")
    )
    with pytest.raises(CompositeInferenceError) as error:
        predict_composition(
            replace(model, memory_bytes=500), [{"a": 1, "b": 2, "c": 3}]
        )
    assert error.value.code == "inference_resource_limit"
    description = model.description.model_copy(
        update={"dr_estimator_id": "dimensionality_reduction.kernel_pca"}
    )
    with pytest.raises(CompositeInferenceError) as error:
        predict_composition(
            replace(
                model, description=description, dr_contract={"input_shape": [2**64, 3]}
            ),
            [{"a": 1, "b": 2, "c": 3}],
        )
    assert error.value.status == 413


def test_unsupported_prediction_is_typed():
    from app.services.targetless_composite_inference import LoadedComposition

    model = LoadedComposition(
        SimpleNamespace(prediction_available=False), None, None, None, {}, 1000, 10
    )
    with pytest.raises(CompositeInferenceError) as error:
        predict_composition(model, [{}])
    assert error.value.code == "unsupported_clustering_prediction"


def test_dependency_mismatch_is_reported(targetless_store, completed):
    from copy import deepcopy
    from app.db.models import Artifact

    with targetless_store.factory() as db:
        run = db.get(AnalysisRun, completed)
        artifact_id = run.config_json["composition_provenance"]["stages"][0][
            "artifacts"
        ]["model_artifact_id"]
        artifact = db.get(Artifact, artifact_id)
        meta = deepcopy(artifact.meta)
        key = next(iter(meta["model_manifest"]["dependency_versions"]))
        meta["model_manifest"]["dependency_versions"][key] = "0.0.0"
        artifact.meta = meta
        db.commit()
        with pytest.raises(CompositeInferenceError) as error:
            load_composition(
                db,
                session_id=str(targetless_store.session_id),
                run_id=completed,
                user_id=str(targetless_store.owner_id),
            )
        assert error.value.code == "incompatible_artifact_dependencies"


def test_invalid_transform_and_assignment_outputs(
    targetless_store, completed, frame, monkeypatch
):
    with targetless_store.factory() as db:
        model = load_composition(
            db,
            session_id=str(targetless_store.session_id),
            run_id=completed,
            user_id=str(targetless_store.owner_id),
        )
    records = frame.to_dict("records")
    with monkeypatch.context() as patch:
        patch.setattr(model.dr, "transform", lambda x: np.full((x.shape[0], 2), np.nan))
        with pytest.raises(CompositeInferenceError) as error:
            predict_composition(model, records)
        assert error.value.code == "dr_transform_failed"
    monkeypatch.setattr(model.clustering, "predict", lambda x: np.zeros(1, dtype=int))
    with pytest.raises(CompositeInferenceError) as error:
        predict_composition(model, records)
    assert error.value.code == "clustering_prediction_failed"


def test_api_response_and_input_errors(targetless_store, completed, frame):
    from app.api.routes.artifacts import get_composite_model, predict_composite_model
    from app.schemas.targetless_composite_inference import CompositeInferenceRequest
    from fastapi import HTTPException

    user = SimpleNamespace(id=targetless_store.owner_id)
    session = str(targetless_store.session_id)
    with targetless_store.factory() as db, threadpool_limits(limits=1):
        description = get_composite_model(session, completed, db, user)
        assert description.prediction_available
        result = predict_composite_model(
            session,
            completed,
            CompositeInferenceRequest(records=frame.to_dict("records")),
            db,
            user,
        )
        assert result.row_count == len(frame)
        assert len(result.coordinates) == len(result.cluster_assignments) == len(frame)
        with pytest.raises(HTTPException) as error:
            predict_composite_model(
                session,
                completed,
                CompositeInferenceRequest(records=[{"a": 1}]),
                db,
                user,
            )
        assert error.value.detail["code"] == "invalid_feature_schema"


@pytest.mark.parametrize(
    "dr,cluster,supported",
    [
        ("pca", "kmeans", True),
        ("incremental_pca", "minibatch_kmeans", True),
        ("truncated_svd", "birch", True),
        ("kernel_pca", "kmeans", True),
        ("nmf", "kmeans", True),
        ("fast_ica", "kmeans", True),
        ("pca", "dbscan", False),
        ("pca", "agglomerative", False),
        ("pca_mixed", "kmeans", True),
    ],
)
def test_catalog_stage_combinations(
    targetless_store, frame, monkeypatch, tmp_path, dr, cluster, supported
):
    from app.api.routes import runs
    from app.config.settings import settings
    from app.schemas.targetless_composition import TargetlessCompositionConfiguration
    from app.services import core_execution_service
    from tests.test_targetless_composition_execution import (
        configuration,
        _install_fake_lease,
    )

    if dr == "pca_mixed":
        dr = "pca"
        frame = frame.copy()
        frame["b"] = ["red", "blue"] * (len(frame) // 2)
        frame["c"] = pd.date_range("2024-01-01", periods=len(frame)).astype(str)
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(runs, "lock_active_user", lambda *_: None)
    monkeypatch.setattr(runs, "load_dataset", lambda *_: frame)
    monkeypatch.setattr(runs.run_targetless_task, "apply_async", lambda **_: None)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_: frame)
    task = _install_fake_lease(monkeypatch)
    monkeypatch.setattr(task, "SessionLocal", targetless_store.factory)
    monkeypatch.setattr(task, "is_cancellation_requested", lambda *_: False)
    config = configuration(targetless_store).model_dump(mode="json")
    config["stages"][0].update(
        estimator_id="dimensionality_reduction." + dr, estimator_parameters={}
    )
    config["stages"][1].update(
        estimator_id="clustering." + cluster, estimator_parameters={}
    )
    if cluster in {"kmeans", "minibatch_kmeans", "agglomerative"}:
        config["stages"][1]["estimator_parameters"] = {"n_clusters": 2}
    if dr == "nmf":
        config["preprocessing"] = {"nonnegative_transform": "minmax"}
    payload = runs.TargetlessRunRequest(
        session_id=str(targetless_store.session_id),
        execution_configuration=TargetlessCompositionConfiguration.model_validate(
            config
        ),
    )
    user = SimpleNamespace(id=targetless_store.owner_id)
    with targetless_store.factory() as db, threadpool_limits(limits=1):
        accepted = runs.start_targetless_run(payload, db, user, idempotency_key=None)
        assert task.run_targetless_task.run(accepted.run_id)["status"] == "success"
        model = load_composition(
            db,
            session_id=str(targetless_store.session_id),
            run_id=accepted.run_id,
            user_id=str(targetless_store.owner_id),
        )
        assert model.description.prediction_available is supported
        records = frame.to_dict("records")
        if supported:
            if isinstance(records[0]["b"], str):
                records[0]["b"] = "new category"
                records[1]["a"] = None
                invalid = [dict(records[0], c="not a date")]
                with pytest.raises(CompositeInferenceError, match="preprocessing"):
                    predict_composition(model, invalid)
            result = predict_composition(model, records)
            assert np.isfinite(result.coordinates).all()
            assert len(result.cluster_assignments) == len(frame)
            if dr == "nmf":
                large_records = records * 5
                large_result = predict_composition(model, large_records)
                assert not large_result.chunked
                expected = model.dr.transform(
                    model.pipeline.transform(
                        pd.DataFrame(
                            large_records, columns=model.description.input_columns
                        )
                    )
                )
                np.testing.assert_allclose(large_result.coordinates, expected)
                monkeypatch.setattr(
                    model.pipeline,
                    "transform",
                    lambda x: (
                        -np.ones(
                            (len(x), len(model.description.prepared_feature_names))
                        )
                    ),
                )
                with pytest.raises(CompositeInferenceError) as error:
                    predict_composition(model, records)
                assert error.value.code == "nmf_nonnegative_required"
        else:
            with pytest.raises(CompositeInferenceError) as error:
                predict_composition(model, records)
            assert error.value.code == "unsupported_clustering_prediction"
