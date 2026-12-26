"""Focused compatibility tests for the version-one artifact manifest."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from app.config.settings import settings
from app.core.artifact_manifest import (
    ArtifactManifestError,
    build_dimensionality_reduction_manifest,
    build_model_manifest,
    validate_model_manifest,
)
from app.core.model_catalog import get_estimator_spec, list_estimators, operation_capabilities
from app.services import inference_service, model_registry


class _TargetlessPipeline:
    def fit_predict(self, _features):
        raise AssertionError("fit_predict must not run during prediction")


def test_catalog_capability_groups_separate_fit_predict_from_new_row_operations():
    spec = get_estimator_spec("classification.logistic_regression")

    capabilities = operation_capabilities(spec)

    assert capabilities["training_operations"] == ["fit"]
    assert capabilities["inference_operations"] == ["predict", "predict_proba"]
    assert capabilities["new_row_operations"] == ["predict", "predict_proba"]
    assert capabilities["fitted_dataset_outputs"] == []
    assert capabilities["output_semantics"] == {
        "predict": "class_label",
        "predict_proba": "class_probability",
    }


def test_capability_groups_keep_fit_predict_outputs_separate_from_new_rows():
    spec = get_estimator_spec("classification.logistic_regression")
    future_shape = replace(
        spec,
        task_type="clustering",
        supported_methods=("fit", "fit_predict", "transform", "score_samples"),
        supports_probability=False,
    )

    capabilities = operation_capabilities(future_shape)

    assert capabilities["training_operations"] == ["fit", "fit_predict"]
    assert capabilities["inference_operations"] == ["transform", "score_samples"]
    assert capabilities["new_row_operations"] == ["transform", "score_samples"]
    assert capabilities["fitted_dataset_outputs"] == ["fit_predict"]
    assert "fit_predict" not in capabilities["new_row_operations"]
    assert capabilities["output_semantics"]["fit_predict"] == "fitted_row_cluster_assignment"
    assert capabilities["new_row_inference"] is False


def test_current_catalog_manifests_keep_v1_and_use_v2_for_anomaly_entries():
    for spec in list_estimators():
        if spec.task_type == "dimensionality_reduction":
            estimator = spec.factory()
            manifest = _build_dr_manifest(spec, estimator)
        else:
            manifest = build_model_manifest(spec, spec.factory(), spec.task_type)
        assert manifest["estimator_id"] == spec.id
        assert manifest["task_type"] == spec.task_type
        assert manifest["manifest_schema_version"] == (
            3 if spec.task_type == "dimensionality_reduction"
            else 2 if spec.task_type == "anomaly_detection"
            else 1
        )
        if spec.task_type != "dimensionality_reduction":
            capabilities = operation_capabilities(spec)
            assert manifest["new_row_inference"] is capabilities["new_row_inference"]


def _build_dr_manifest(spec, estimator, *, inverse: bool | None = None):
    from app.core.model_catalog import effective_estimator_parameters

    parameters = effective_estimator_parameters(spec)
    if inverse is not None and spec.id == "dimensionality_reduction.kernel_pca":
        parameters["fit_inverse_transform"] = inverse
        estimator.set_params(fit_inverse_transform=inverse)
    return build_dimensionality_reduction_manifest(
        spec,
        estimator,
        estimator_parameters=parameters,
        run_id="run-id",
        session_id="session-id",
        owner_id="owner-id",
        input_shape=[8, 4],
        input_columns=["first", "second"],
        input_feature_schema={"first": "float64", "second": "float64"},
        prepared_feature_names=["first__value", "second__value", "third__value", "fourth__value"],
        output_shape=[8, 2],
        output_feature_names=["PC1", "PC2"],
        preprocessing={"fitted": True, "pipeline_steps": ["preprocessor"]},
        estimator_statistics={},
    )


def test_dimensionality_reduction_manifest_v3_records_ordered_dimensions_and_state():
    spec = get_estimator_spec("dimensionality_reduction.pca")

    manifest = _build_dr_manifest(spec, spec.factory())

    contract = manifest["dimensionality_reduction"]
    assert manifest["manifest_schema_version"] == 3
    assert contract["run_id"] == "run-id"
    assert contract["session_id"] == "session-id"
    assert contract["owner_id"] == "owner-id"
    assert contract["input_columns"] == ["first", "second"]
    assert contract["prepared_feature_names"] == [
        "first__value", "second__value", "third__value", "fourth__value"
    ]
    assert contract["output_feature_names"] == ["PC1", "PC2"]
    assert manifest["fitted_dataset_outputs"] == ["fit_transform"]
    assert manifest["output_semantics"]["fit_transform"] == "transformed_features"
    assert contract["capabilities"] == {
        "fit_transform": True, "transform": True, "inverse_transform": True
    }
    assert manifest["probability_available"] is False
    assert manifest["new_row_inference"] is False
    assert validate_model_manifest(manifest) == manifest


@pytest.mark.parametrize("inverse", [False, True])
def test_kernel_pca_manifest_v3_gates_inverse_transform_by_fit_mode(inverse):
    spec = get_estimator_spec("dimensionality_reduction.kernel_pca")

    manifest = _build_dr_manifest(spec, spec.factory(), inverse=inverse)

    assert manifest["dimensionality_reduction"]["capabilities"]["inverse_transform"] is inverse
    assert ("inverse_transform" in manifest["inference_operations"]) is inverse
    assert ("inverse_transform" in manifest["output_semantics"]) is inverse


def test_dimensionality_reduction_manifest_v3_rejects_inconsistent_shapes_and_task():
    import copy

    spec = get_estimator_spec("dimensionality_reduction.pca")
    manifest = _build_dr_manifest(spec, spec.factory())
    wrong_shape = copy.deepcopy(manifest)
    wrong_shape["dimensionality_reduction"]["output_shape"][0] = 7
    wrong_task = copy.deepcopy(manifest)
    wrong_task["task_type"] = "clustering"

    with pytest.raises(ArtifactManifestError):
        validate_model_manifest(wrong_shape)
    with pytest.raises(ArtifactManifestError):
        validate_model_manifest(wrong_task)


def test_dimensionality_reduction_cannot_claim_a_v1_manifest():
    spec = get_estimator_spec("dimensionality_reduction.pca")
    manifest = _build_dr_manifest(spec, spec.factory())
    legacy_shaped = {
        key: value
        for key, value in manifest.items()
        if key != "dimensionality_reduction"
    }
    legacy_shaped["manifest_schema_version"] = 1

    with pytest.raises(ArtifactManifestError, match="version 3"):
        validate_model_manifest(legacy_shaped)


def test_new_manifest_is_versioned_and_records_estimator_and_dependencies():
    spec = get_estimator_spec("classification.logistic_regression")
    estimator = spec.factory()

    manifest = build_model_manifest(spec, estimator, "classification")

    assert manifest["manifest_schema_version"] == 1
    assert manifest["estimator_id"] == "classification.logistic_regression"
    assert manifest["legacy_model_name"] == "LogisticRegression"
    assert manifest["estimator"]["module"].startswith("sklearn.linear_model")
    assert manifest["estimator"]["class"] == "LogisticRegression"
    assert manifest["probability_available"] is True
    assert {"python", "scikit_learn", "numpy", "scipy", "joblib"} <= set(
        manifest["dependency_versions"]
    )
    assert validate_model_manifest(manifest) == manifest


def test_manifest_rejects_unknown_operations_and_wrong_schema_version():
    manifest = {
        "manifest_schema_version": 1,
        "estimator_id": "classification.logistic_regression",
        "legacy_model_name": "LogisticRegression",
        "task_type": "classification",
        "estimator": {"module": "sklearn.linear_model", "class": "LogisticRegression"},
        "training_operations": ["fit"],
        "inference_operations": ["predict", "train_on_everything"],
        "new_row_operations": ["predict"],
        "fitted_dataset_outputs": [],
        "output_semantics": {"predict": "class_label"},
        "probability_available": False,
        "new_row_inference": True,
        "dependency_versions": {},
    }

    with pytest.raises(ArtifactManifestError):
        validate_model_manifest(manifest)


def test_unknown_task_is_preserved_in_registry_configuration():
    task_type, target, config = model_registry._safe_config(
        {"task_type": "clustering", "target": "segment"}
    )

    assert task_type == "clustering"
    assert target == "segment"
    assert config["task_type"] == "clustering"


def test_registry_projects_persisted_manifest_without_artifact_deserialization():
    spec = get_estimator_spec("classification.logistic_regression")
    manifest = build_model_manifest(spec, spec.factory(), "classification")
    model = SimpleNamespace(
        model_name="LogisticRegression",
        metrics_json={
            "artifact_metadata": {
                "artifact_format_version": 1,
                "model_manifest": manifest,
            }
        },
    )

    projected = model_registry._artifact_metadata_fields(model, "classification")

    assert projected["artifact_format_version"] == 1
    assert projected["manifest_schema_version"] == 1
    assert projected["estimator_id"] == "classification.logistic_regression"
    assert projected["legacy_model_name"] == "LogisticRegression"
    assert projected["new_row_inference"] is operation_capabilities(spec)["new_row_inference"]
    assert "predict_proba" in projected["supported_operations"]["new_row_operations"]


def test_registry_infers_known_legacy_capabilities_without_claiming_manifest_version():
    model = SimpleNamespace(model_name="LogisticRegression", metrics_json={})

    projected = model_registry._artifact_metadata_fields(model, "classification")

    assert projected["artifact_format_version"] is None
    assert projected["manifest_schema_version"] is None
    assert projected["estimator_id"] == "classification.logistic_regression"
    assert projected["new_row_inference"] is True
    assert projected["dependency_compatibility"] == "unverified"


def test_registry_keeps_known_format_one_artifact_without_manifest_unverified():
    model = SimpleNamespace(
        model_name="Ridge",
        metrics_json={"artifact_metadata": {"artifact_format_version": 1}},
    )

    projected = model_registry._artifact_metadata_fields(model, "regression")

    assert projected["artifact_format_version"] == 1
    assert projected["estimator_id"] == "regression.ridge"
    assert projected["new_row_inference"] is True
    assert projected["dependency_compatibility"] == "unverified"


def test_registry_marks_dependency_mismatch_incompatible_without_deserialization(monkeypatch):
    spec = get_estimator_spec("classification.logistic_regression")
    manifest = build_model_manifest(spec, spec.factory(), "classification")
    manifest["dependency_versions"] = {
        **manifest["dependency_versions"],
        "scikit_learn": "unsupported-test-version",
    }
    monkeypatch.setattr(
        model_registry,
        "dependency_version_snapshot",
        lambda: {
            **manifest["dependency_versions"],
            "scikit_learn": "current-test-version",
        },
    )
    model = SimpleNamespace(
        model_name="LogisticRegression",
        metrics_json={
            "artifact_metadata": {
                "artifact_format_version": 1,
                "model_manifest": manifest,
            }
        },
    )

    projected = model_registry._artifact_metadata_fields(model, "classification")

    assert projected["dependency_compatibility"] == "incompatible"
    assert projected["estimator_id"] == "classification.logistic_regression"


@pytest.mark.parametrize(
    ("task_type", "legacy_name", "estimator_id"),
    [
        ("classification", "LogisticRegression", "classification.logistic_regression"),
        ("classification", "DecisionTree", "classification.decision_tree"),
        ("classification", "RandomForest", "classification.random_forest"),
        ("classification", "HistGradientBoosting", "classification.hist_gradient_boosting"),
        ("classification", "GradientBoosting", "classification.gradient_boosting"),
        ("regression", "LinearRegression", "regression.linear_regression"),
        ("regression", "Ridge", "regression.ridge"),
        ("regression", "DecisionTree", "regression.decision_tree"),
        ("regression", "RandomForest", "regression.random_forest"),
        ("regression", "HistGradientBoosting", "regression.hist_gradient_boosting"),
        ("regression", "GradientBoosting", "regression.gradient_boosting"),
    ],
)
def test_pre_expansion_legacy_names_resolve_to_the_original_task_specific_ids(
    task_type, legacy_name, estimator_id
):
    projected = model_registry._artifact_metadata_fields(
        SimpleNamespace(model_name=legacy_name, metrics_json={}), task_type
    )

    assert projected["estimator_id"] == estimator_id
    assert projected["legacy_model_name"] == legacy_name
    assert projected["new_row_inference"] is True
    assert projected["dependency_compatibility"] == "unverified"


@pytest.mark.parametrize("spec", list_estimators(), ids=lambda spec: spec.id)
def test_registry_resolves_every_catalog_legacy_name_without_claiming_verification(spec):
    projected = model_registry._artifact_metadata_fields(
        SimpleNamespace(model_name=spec.legacy_name, metrics_json={}), spec.task_type
    )

    assert projected["estimator_id"] == spec.id
    assert projected["new_row_inference"] is operation_capabilities(spec)["new_row_inference"]
    assert projected["dependency_compatibility"] == "unverified"


def test_registry_does_not_offer_manifest_capabilities_for_unknown_artifact_format():
    spec = get_estimator_spec("classification.logistic_regression")
    manifest = build_model_manifest(spec, spec.factory(), "classification")
    model = SimpleNamespace(
        model_name="LogisticRegression",
        metrics_json={
            "artifact_metadata": {
                "artifact_format_version": 2,
                "model_manifest": manifest,
            }
        },
    )

    projected = model_registry._artifact_metadata_fields(model, "classification")

    assert projected["artifact_format_version"] == 2
    assert projected["manifest_schema_version"] is None
    assert projected["new_row_inference"] is False
    assert projected["supported_operations"]["new_row_operations"] == []


def test_prediction_rejects_a_known_targetless_artifact_before_calling_predict(
    monkeypatch, tmp_path
):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "cluster.pkl"
    artifact_path.parent.mkdir()

    bundle = {
        "artifact_format_version": 1,
        "pipeline": _TargetlessPipeline(),
        "target_encoder": None,
        "task_type": "clustering",
        "input_columns": ["feature"],
    }
    joblib.dump(bundle, artifact_path)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    model_version = SimpleNamespace(
        id="model-version-cluster",
        artifact_uri=str(artifact_path),
        schema_json={"feature": "float64"},
        model_name="UnknownClusterer",
        metrics_json={},
    )
    monkeypatch.setattr(inference_service, "get_model_version", lambda *_: model_version)

    with pytest.raises(inference_service.UnsupportedModelOperation):
        inference_service.run_inference(
            object(), "model-version-cluster", [{"feature": 1.0}]
        )


def test_known_legacy_regression_catalog_alias_remains_predictable(monkeypatch, tmp_path):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "ridge.pkl"
    artifact_path.parent.mkdir()
    features = pd.DataFrame({"feature": [0.0, 1.0, 2.0, 3.0]})
    estimator = get_estimator_spec("regression.ridge").factory().fit(
        features, [0.0, 1.0, 2.0, 3.0]
    )
    expected_prediction = float(
        estimator.predict(pd.DataFrame({"feature": [4.0]}))[0]
    )
    joblib.dump(Pipeline([("model", estimator)]), artifact_path)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    monkeypatch.setattr(
        inference_service,
        "get_model_version",
        lambda *_: SimpleNamespace(
            id="model-version-ridge",
            artifact_uri=str(artifact_path),
            schema_json={"feature": "float64"},
            model_name="Ridge",
            metrics_json={"artifact_metadata": {"artifact_format_version": 1}},
        ),
    )

    response = inference_service.run_inference(
        object(), "model-version-ridge", [{"feature": 4.0}]
    )

    assert response.predictions == pytest.approx([expected_prediction])


def test_unknown_artifact_format_is_a_compatibility_error(monkeypatch, tmp_path):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "future.pkl"
    artifact_path.parent.mkdir()
    joblib.dump({"artifact_format_version": 73}, artifact_path)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    monkeypatch.setattr(
        inference_service,
        "get_model_version",
        lambda *_: SimpleNamespace(
            id="model-version-future",
            artifact_uri=str(artifact_path),
            schema_json={"feature": "float64"},
            model_name="FutureModel",
            metrics_json={},
        ),
    )

    with pytest.raises(inference_service.ModelArtifactCompatibilityError):
        inference_service.run_inference(
            object(), "model-version-future", [{"feature": 1.0}]
        )


def test_exact_dependency_match_allows_v1_deserialization(
    monkeypatch, tmp_path
):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "legacy.pkl"
    artifact_path.parent.mkdir()
    features = pd.DataFrame({"feature": [0.0, 1.0, 2.0, 3.0]})
    spec = get_estimator_spec("classification.logistic_regression")
    estimator = spec.factory().fit(features, [0, 1, 0, 1])
    manifest = build_model_manifest(spec, estimator, "classification")
    current_versions = dict(manifest["dependency_versions"])
    monkeypatch.setattr(
        inference_service,
        "dependency_version_snapshot",
        lambda: current_versions,
    )
    load = Mock(wraps=joblib.load)
    monkeypatch.setattr(inference_service.joblib, "load", load)
    joblib.dump(
        {
            "artifact_format_version": 1,
            "pipeline": Pipeline([("model", estimator)]),
            "target_encoder": None,
            "task_type": "classification",
            "input_columns": ["feature"],
            "model_manifest": manifest,
        },
        artifact_path,
    )
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    monkeypatch.setattr(
        inference_service,
        "get_model_version",
        lambda *_: SimpleNamespace(
            id="model-version-legacy",
            artifact_uri=str(artifact_path),
            schema_json={"feature": "float64"},
            model_name="LogisticRegression",
            metrics_json={
                "artifact_metadata": {
                    "artifact_format_version": 1,
                    "model_manifest": manifest,
                }
            },
        ),
    )

    response = inference_service.run_inference(
        object(), "model-version-legacy", [{"feature": 5.0}]
    )

    assert len(response.predictions) == 1
    load.assert_called_once()


@pytest.mark.parametrize(
    "dependency",
    ["scikit_learn", "python", "numpy", "scipy", "joblib"],
)
def test_dependency_mismatch_is_rejected_before_joblib_load(
    monkeypatch, tmp_path, dependency
):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "legacy.pkl"
    artifact_path.parent.mkdir()
    artifact_path.write_bytes(b"present but not deserialized")
    spec = get_estimator_spec("classification.logistic_regression")
    manifest = build_model_manifest(spec, spec.factory(), "classification")
    current_versions = dict(manifest["dependency_versions"])
    recorded_versions = dict(current_versions)
    recorded_versions[dependency] = "unsupported-test-version"
    manifest["dependency_versions"] = recorded_versions
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    monkeypatch.setattr(
        inference_service,
        "dependency_version_snapshot",
        lambda: current_versions,
    )
    load = Mock()
    monkeypatch.setattr(inference_service.joblib, "load", load)
    monkeypatch.setattr(
        inference_service,
        "get_model_version",
        lambda *_: SimpleNamespace(
            id="model-version-legacy",
            artifact_uri=str(artifact_path),
            schema_json={"feature": "float64"},
            model_name="LogisticRegression",
            metrics_json={
                "artifact_metadata": {
                    "artifact_format_version": 1,
                    "model_manifest": manifest,
                }
            },
        ),
    )

    with pytest.raises(inference_service.ModelArtifactCompatibilityError) as exc_info:
        inference_service.run_inference(
            object(), "model-version-legacy", [{"feature": 5.0}]
        )

    assert exc_info.value.code == "dependency_mismatch"
    assert exc_info.value.detail["code"] == "dependency_mismatch"
    assert exc_info.value.detail["diagnostics"]["mismatches"] == [
        {
            "dependency": dependency,
            "recorded_version": "unsupported-test-version",
            "current_version": current_versions[dependency],
        }
    ]
    load.assert_not_called()


def test_malformed_persisted_manifest_fails_before_joblib_load(monkeypatch, tmp_path):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "malformed.pkl"
    artifact_path.parent.mkdir()
    artifact_path.write_bytes(b"present but not deserialized")
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    load = Mock()
    monkeypatch.setattr(inference_service.joblib, "load", load)
    monkeypatch.setattr(
        inference_service,
        "get_model_version",
        lambda *_: SimpleNamespace(
            id="model-version-malformed",
            artifact_uri=str(artifact_path),
            schema_json={"feature": "float64"},
            model_name="LogisticRegression",
            metrics_json={
                "artifact_metadata": {
                    "artifact_format_version": 1,
                    "model_manifest": {"manifest_schema_version": 1},
                }
            },
        ),
    )

    with pytest.raises(inference_service.ModelArtifactCompatibilityError) as exc_info:
        inference_service.run_inference(
            object(), "model-version-malformed", [{"feature": 5.0}]
        )

    assert exc_info.value.code == "invalid_artifact_manifest"
    load.assert_not_called()


def test_explanation_checks_dependency_manifest_before_joblib_load(monkeypatch, tmp_path):
    spec = get_estimator_spec("classification.logistic_regression")
    manifest = build_model_manifest(spec, spec.factory(), "classification")
    current_versions = dict(manifest["dependency_versions"])
    manifest["dependency_versions"]["scikit_learn"] = "unsupported-test-version"
    model_version = SimpleNamespace(
        id="model-version-explain",
        artifact_uri=str(tmp_path / "must-not-load.pkl"),
        schema_json={"feature": "float64"},
        model_name="LogisticRegression",
        metrics_json={
            "artifact_metadata": {
                "artifact_format_version": 1,
                "model_manifest": manifest,
            }
        },
    )
    monkeypatch.setattr(inference_service, "get_model_version", lambda *_: model_version)
    monkeypatch.setattr(
        inference_service, "dependency_version_snapshot", lambda: current_versions
    )
    load = Mock()
    monkeypatch.setattr(inference_service.joblib, "load", load)

    with pytest.raises(inference_service.ModelArtifactCompatibilityError) as exc_info:
        inference_service.explain_prediction(
            object(), model_version.id, {"feature": 1.0}, 0
        )

    assert exc_info.value.code == "dependency_mismatch"
    load.assert_not_called()


def test_unknown_legacy_artifact_returns_actionable_compatibility_error(
    monkeypatch, tmp_path
):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "custom.pkl"
    artifact_path.parent.mkdir()
    artifact_path.write_bytes(b"legacy artifact")

    class UnidentifiedPipeline:
        def predict(self, features):
            raise AssertionError("unverified legacy model must not be executed")

    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    load = Mock(return_value=UnidentifiedPipeline())
    monkeypatch.setattr(inference_service.joblib, "load", load)
    monkeypatch.setattr(
        inference_service,
        "get_model_version",
        lambda *_: SimpleNamespace(
            id="model-version-custom",
            artifact_uri=str(artifact_path),
            schema_json={"feature": "float64"},
            model_name="CustomEstimator",
            metrics_json={},
        ),
    )

    with pytest.raises(inference_service.ModelArtifactCompatibilityError) as exc_info:
        inference_service.run_inference(
            object(), "model-version-custom", [{"feature": 5.0}]
        )

    assert exc_info.value.code == "legacy_artifact_unverified"
    assert "restore its task and model name metadata" in exc_info.value.detail["message"].casefold()
    assert "retrain" in exc_info.value.detail["message"]
    load.assert_called_once()


def test_unknown_legacy_explanation_returns_actionable_compatibility_error(
    monkeypatch, tmp_path
):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    artifact_path = storage_root / "models" / "unknown.pkl"
    artifact_path.parent.mkdir()
    artifact_path.write_bytes(b"legacy artifact")

    class UnidentifiedPipeline:
        def predict(self, _features):
            raise AssertionError("unknown legacy model must not be executed")

    model_version = SimpleNamespace(
        id="model-version-unknown-explanation",
        artifact_uri=str(artifact_path),
        schema_json={"feature": "float64"},
        model_name="UnknownEstimator",
        metrics_json={},
    )
    monkeypatch.setattr(settings, "STORAGE_DIR", storage_root)
    monkeypatch.setattr(inference_service, "get_model_version", lambda *_: model_version)
    load = Mock(return_value=UnidentifiedPipeline())
    monkeypatch.setattr(inference_service.joblib, "load", load)

    with pytest.raises(inference_service.ModelArtifactCompatibilityError) as exc_info:
        inference_service.explain_prediction(
            object(), model_version.id, {"feature": 1.0}, 0
        )

    assert exc_info.value.code == "legacy_artifact_unverified"
    assert "retrain" in exc_info.value.detail["message"]
    load.assert_called_once()


@pytest.mark.parametrize(
    ("error", "expected_detail", "expected_code"),
    [
        (
            inference_service.UnsupportedModelOperation(
                "This model artifact does not support new-row prediction."
            ),
            "This model artifact does not support new-row prediction.",
            "unsupported_model_operation",
        ),
        (
            inference_service.ModelArtifactCompatibilityError(
                "This model artifact format is not supported by this application version."
            ),
            "This model artifact format is not supported by this application version.",
            "artifact_compatibility_error",
        ),
        (
            inference_service.ModelArtifactCompatibilityError(
                "The recorded dependencies do not match this environment.",
                code="dependency_mismatch",
                diagnostics={"policy": "exact_versions"},
            ),
            "The recorded dependencies do not match this environment.",
            "dependency_mismatch",
        ),
    ],
)
def test_prediction_route_returns_clear_conflict_for_artifact_capability_errors(
    monkeypatch, error, expected_detail, expected_code
):
    from fastapi import HTTPException

    from app.api.routes import predict as predict_routes

    monkeypatch.setattr(predict_routes, "_owned_model_version_or_404", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        inference_service,
        "run_inference",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(error),
    )

    with pytest.raises(HTTPException) as exc_info:
        predict_routes._predict_records(
            "model-version-1",
            [{"feature": 1.0}],
            object(),
            SimpleNamespace(id="owner-1"),
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["message"] == expected_detail
    assert exc_info.value.detail["code"] == expected_code


def test_explanation_route_returns_structured_dependency_conflict(monkeypatch):
    from fastapi import HTTPException

    from app.api.routes import predict as predict_routes

    error = inference_service.ModelArtifactCompatibilityError(
        "Restore the recorded dependency versions or retrain.",
        code="dependency_mismatch",
        diagnostics={"policy": "exact_versions"},
    )
    monkeypatch.setattr(
        predict_routes,
        "_owned_model_version_or_404",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        inference_service,
        "explain_prediction",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(error),
    )

    with pytest.raises(HTTPException) as exc_info:
        predict_routes.explain_single_prediction(
            "model-version-1",
            SimpleNamespace(record={"feature": 1.0}, prediction=0),
            object(),
            SimpleNamespace(id="owner-1"),
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == error.detail
