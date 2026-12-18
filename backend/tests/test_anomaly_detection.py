"""Focused engine contracts for targetless anomaly detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from app.core import model_catalog
from app.core.artifact_manifest import build_model_manifest, validate_model_manifest
from app.services.anomaly_evaluation import (
    evaluate_external_anomaly_labels,
    orient_anomaly_scores,
)
from app.services.model_catalog import list_model_catalog
from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.services.execution_configuration import validate_targetless_execution_configuration


EXPECTED_ANOMALY_IDS = {
    "anomaly_detection.isolation_forest",
    "anomaly_detection.local_outlier_factor",
    "anomaly_detection.one_class_svm",
    "anomaly_detection.elliptic_envelope",
}


def test_anomaly_catalog_exposes_four_lazy_estimators_and_typed_semantics(monkeypatch):
    def unexpected_import(_module):
        raise AssertionError("Listing the catalog must not import estimator modules.")

    monkeypatch.setattr(model_catalog, "import_module", unexpected_import)
    entries = model_catalog.list_estimators("anomaly_detection")

    assert {entry.id for entry in entries} == EXPECTED_ANOMALY_IDS
    assert len(list_model_catalog("anomaly_detection")) == 4
    for entry in entries:
        assert entry.task_type == "anomaly_detection"
        assert entry.requires_target is False
        assert entry.factory
        assert entry.parameter_schemas
        assert entry.raw_score_methods
        assert entry.raw_score_direction in {
            "lower_is_more_anomalous",
            "higher_is_more_normal",
        }
        assert set(dict(entry.raw_score_directions)) == set(entry.raw_score_methods)
        assert dict(entry.output_label_semantics) == {"inlier": 1, "anomaly": -1}
        assert entry.threshold_semantics


def test_lof_capabilities_are_selected_by_novelty_mode():
    spec = model_catalog.get_estimator_spec(
        "anomaly_detection.local_outlier_factor", task_type="anomaly_detection"
    )

    fitted = model_catalog.operation_capabilities(spec, {"novelty": False})
    novelty = model_catalog.operation_capabilities(spec, {"novelty": True})

    assert fitted["fitted_dataset_outputs"] == ["fit_predict"]
    assert fitted["new_row_operations"] == []
    assert novelty["fitted_dataset_outputs"] == []
    assert novelty["new_row_operations"] == ["predict", "decision_function", "score_samples"]
    assert "predict_proba" not in spec.supported_methods


@pytest.mark.parametrize(
    ("estimator_id", "expected_directions"),
    [
        ("anomaly_detection.isolation_forest", {"score_samples": "lower_is_more_anomalous", "decision_function": "lower_is_more_anomalous"}),
        ("anomaly_detection.local_outlier_factor", {"negative_outlier_factor_": "lower_is_more_anomalous", "score_samples": "lower_is_more_anomalous", "decision_function": "lower_is_more_anomalous"}),
        ("anomaly_detection.one_class_svm", {"score_samples": "higher_is_more_normal", "decision_function": "lower_is_more_anomalous"}),
        ("anomaly_detection.elliptic_envelope", {"score_samples": "higher_is_more_normal", "decision_function": "lower_is_more_anomalous"}),
    ],
)
def test_each_anomaly_score_method_declares_installed_sklearn_direction(
    estimator_id, expected_directions
):
    spec = model_catalog.get_estimator_spec(estimator_id, task_type="anomaly_detection")

    assert dict(spec.raw_score_directions) == expected_directions


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "expected_error"),
    [
        ("anomaly_detection.isolation_forest", {"max_samples": 1.5}, "integer or a fraction"),
        ("anomaly_detection.isolation_forest", {"max_features": 1.2}, "integer or a fraction"),
        ("anomaly_detection.one_class_svm", {"nu": 1.1}, "at most 1"),
        ("anomaly_detection.local_outlier_factor", {"n_neighbors": 4, "algorithm": "kd_tree", "metric": "cosine"}, "cosine distance"),
        ("anomaly_detection.local_outlier_factor", {"n_neighbors": 12}, "smaller than the fitted row count"),
    ],
)
def test_anomaly_configuration_rejects_invalid_parameter_combinations(
    estimator_id, parameters, expected_error
):
    frame = pd.DataFrame({"x": np.arange(12.0), "evaluation": ["n", "a"] * 6})
    options = TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="anomaly_detection",
        estimator_id=estimator_id,
        feature_columns=["x"],
        evaluation_target_column="evaluation",
        estimator_parameters=parameters,
    )

    with pytest.raises(ValueError, match=expected_error):
        validate_targetless_execution_configuration("session-anomaly", options, frame)


def test_anomaly_configuration_excludes_evaluation_label_and_requires_explicit_mapping():
    frame = pd.DataFrame({"x": np.arange(12.0), "evaluation": ["normal", "fraud"] * 6})
    options = TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="anomaly_detection",
        estimator_id="anomaly_detection.isolation_forest",
        evaluation_target_column="evaluation",
        evaluation_anomaly_label_value="fraud",
    )

    canonical = validate_targetless_execution_configuration("session-anomaly", options, frame)

    assert canonical.feature_columns == ["x"]
    assert canonical.evaluation_anomaly_label_value == "fraud"
    assert "evaluation" not in canonical.feature_columns


@pytest.mark.parametrize(
    ("estimator_id", "supports_sparse"),
    [
        ("anomaly_detection.isolation_forest", True),
        ("anomaly_detection.local_outlier_factor", True),
        ("anomaly_detection.one_class_svm", True),
        ("anomaly_detection.elliptic_envelope", False),
    ],
)
def test_installed_estimators_fit_detect_and_score_with_declared_matrix_support(
    estimator_id, supports_sparse
):
    spec = model_catalog.get_estimator_spec(
        estimator_id, task_type="anomaly_detection"
    )
    estimator = spec.factory()
    dense = np.asarray(
        [[index / 10, (index % 5) / 5] for index in range(40)]
        + [[20.0, -20.0]],
        dtype=np.float64,
    )
    matrix = sparse.csr_matrix(dense) if supports_sparse else dense

    labels = estimator.fit_predict(matrix)
    if estimator_id == "anomaly_detection.local_outlier_factor":
        scores = estimator.negative_outlier_factor_
        assert not callable(getattr(estimator, "score_samples", None))
        assert not callable(getattr(estimator, "decision_function", None))
    else:
        scores = estimator.score_samples(matrix)
        decisions = estimator.decision_function(matrix)
        assert np.isfinite(decisions).all()

    assert labels.shape == scores.shape == (len(dense),)
    assert set(np.unique(labels)) <= {-1, 1}
    assert np.isfinite(scores).all()
    assert not callable(getattr(estimator, "predict_proba", None))


def test_lof_novelty_modes_follow_the_installed_api_contract():
    spec = model_catalog.get_estimator_spec(
        "anomaly_detection.local_outlier_factor", task_type="anomaly_detection"
    )
    dense = np.asarray([[index / 10, (index % 4) / 4] for index in range(31)])

    outlier_detector = spec.factory()
    fitted_labels = outlier_detector.fit_predict(dense)
    assert fitted_labels.shape == (len(dense),)
    assert hasattr(outlier_detector, "negative_outlier_factor_")
    with pytest.raises(AttributeError):
        outlier_detector.score_samples(dense)

    novelty_detector = spec.factory()
    novelty_detector.set_params(novelty=True)
    novelty_detector.fit(dense[:-2])
    assert novelty_detector.predict(dense[-2:]).shape == (2,)
    assert novelty_detector.decision_function(dense[-2:]).shape == (2,)
    assert novelty_detector.score_samples(dense[-2:]).shape == (2,)
    with pytest.raises(AttributeError):
        novelty_detector.fit_predict(dense[:-2])


@pytest.mark.parametrize(
    ("direction", "raw", "expected"),
    [
        ("lower_is_more_anomalous", [-4.0, -1.0, 2.0], [4.0, 1.0, -2.0]),
        ("higher_is_more_normal", [-4.0, -1.0, 2.0], [4.0, 1.0, -2.0]),
        ("higher_is_more_anomalous", [-4.0, -1.0, 2.0], [-4.0, -1.0, 2.0]),
    ],
)
def test_oriented_score_preserves_raw_values_and_has_one_anomaly_direction(
    direction, raw, expected
):
    result = orient_anomaly_scores(np.asarray(raw), direction)

    np.testing.assert_array_equal(result, expected)


def test_external_evaluation_requires_explicit_anomaly_value_and_uses_oriented_scores():
    labels = pd.Series(["normal", "fraud", "normal", "fraud", None])
    predicted = np.asarray([1, -1, -1, -1, 1])
    anomaly_scores = np.asarray([0.1, 0.9, 0.8, 0.7, 0.2])

    result = evaluate_external_anomaly_labels(
        labels,
        predicted,
        anomaly_scores,
        anomaly_label_value="fraud",
    )

    assert result["evaluation_scope"] == "fitted_rows"
    assert result["evaluated_rows"] == 4
    assert result["excluded_rows"] == 1
    assert result["anomaly_label_value"] == "fraud"
    assert result["metrics"]["precision"] == pytest.approx(2 / 3)
    assert result["metrics"]["recall"] == pytest.approx(1.0)
    assert result["metrics"]["average_precision"] > 0.0


def test_anomaly_manifest_v2_tracks_score_contract_and_lof_novelty_mode():
    spec = model_catalog.get_estimator_spec(
        "anomaly_detection.local_outlier_factor", task_type="anomaly_detection"
    )
    estimator = spec.factory()
    estimator.set_params(novelty=True)
    manifest = build_model_manifest(spec, estimator, "anomaly_detection")
    validated = validate_model_manifest(manifest)

    assert validated["manifest_schema_version"] == 2
    assert validated["fitted_dataset_outputs"] == []
    assert validated["new_row_operations"] == ["predict", "decision_function", "score_samples"]
    assert validated["anomaly_output_contract"]["novelty"] is True
    assert validated["anomaly_output_contract"]["raw_score_direction"] == "lower_is_more_anomalous"

    outlier_spec = model_catalog.get_estimator_spec(
        "anomaly_detection.local_outlier_factor", task_type="anomaly_detection"
    )
    outlier_manifest = build_model_manifest(
        outlier_spec, outlier_spec.factory(), "anomaly_detection"
    )
    outlier_contract = validate_model_manifest(outlier_manifest)["anomaly_output_contract"]
    assert outlier_contract["novelty"] is False
    assert outlier_contract["primary_raw_score_method"] == "negative_outlier_factor_"
    assert outlier_manifest["new_row_operations"] == []
    assert outlier_manifest["fitted_dataset_outputs"] == ["fit_predict"]
