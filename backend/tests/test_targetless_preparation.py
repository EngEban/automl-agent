"""Focused tests for label-free targetless feature preparation."""
from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from app.config.settings import settings
from app.core import data_loader, model_catalog, preprocessing
from app.core.feature_selection import FeatureSelectionError, TargetlessFeatureSelector
from app.core.model_catalog import EstimatorParameterSpec
from app.schemas.execution_configuration import (
    TargetlessFeatureSelectionConfig,
    TargetlessExecutionConfiguration,
)
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.targetless_preparation import (
    FeaturePreparationError,
    TargetlessFeaturePreparationResult,
    prepare_targetless_features,
)

_BASE_ESTIMATOR_SPEC = model_catalog.get_estimator_spec(
    "classification.decision_tree"
)


def _install_test_estimator(monkeypatch, **updates):
    spec = replace(
        _BASE_ESTIMATOR_SPEC,
        id="clustering.preparation_test",
        task_type="clustering",
        requires_target=False,
        supported_methods=("fit", "fit_predict"),
        parameter_schemas=(EstimatorParameterSpec("n_clusters", "integer"),),
        **updates,
    )

    def resolve(identifier: str, *, task_type: str | None = None):
        if identifier != spec.id:
            raise ValueError(f"Unsupported model candidate: {identifier}.")
        if task_type is not None and task_type != spec.task_type:
            raise ValueError(f"Model candidate '{identifier}' is incompatible with {task_type}.")
        return spec

    monkeypatch.setattr(model_catalog, "get_estimator_spec", resolve)
    return spec


def _configuration(frame: pd.DataFrame, **overrides) -> TargetlessExecutionConfiguration:
    options = {
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": "clustering.preparation_test",
        **overrides,
    }
    return validate_targetless_execution_configuration("session-prep", options, frame)


def _matrix_values(matrix) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def test_numeric_only_preparation_is_feature_only_dense_and_does_not_drop_duplicate_rows(
    monkeypatch,
):
    _install_test_estimator(monkeypatch)
    frame = pd.DataFrame(
        {
            "signal": [1.0, 1.0, 2.0, 2.0],
            "constant": [7, 7, 7, 7],
            "duplicate_signal": [1.0, 1.0, 2.0, 2.0],
            "eval_label": ["left", "left", "right", "right"],
        }
    )
    frame.attrs["_source_row_ids"] = [12, 14, 21, 25]
    frame.attrs["_source_row_id_kind"] = "source_row_position"
    frame.attrs["_source_row_scope"] = "loaded_sample"
    frame.attrs["loading_metadata"] = {
        "original_row_count": 100,
        "loaded_row_count": 4,
        "sampling_applied": True,
    }
    config = _configuration(
        frame,
        feature_columns=["signal", "constant", "duplicate_signal"],
        evaluation_target_column="eval_label",
    )

    monkeypatch.setattr(
        preprocessing,
        "prepare_xy_for_training",
        lambda *_args, **_kwargs: pytest.fail("Targetless prep must not create X/y."),
    )
    result = prepare_targetless_features(frame, config)

    assert isinstance(result, TargetlessFeaturePreparationResult)
    assert result.resolved_input_columns == ("signal", "constant", "duplicate_signal")
    assert result.input_row_count == result.output_row_count == 4
    assert result.source_row_mapping == (12, 14, 21, 25)
    assert result.source_row_scope == "loaded_sample"
    assert result.representation == "dense"
    assert "eval_label" not in " ".join(result.output_feature_names)
    assert {item["name"] for item in result.dropped_features} == {
        "constant",
        "duplicate_signal",
    }
    assert any("not necessarily the full source" in warning for warning in result.warnings)
    # Rows 0/1 and 2/3 are duplicate observations, and all four remain aligned.
    assert _matrix_values(result.matrix).shape[0] == 4


def test_mixed_missing_and_date_features_are_imputed_and_expanded_without_the_eval_label(
    monkeypatch,
):
    _install_test_estimator(monkeypatch)
    frame = pd.DataFrame(
        {
            "amount": [2.0, np.nan, 6.0, 8.0],
            "category": ["red", None, "blue", "red"],
            "event_date": [
                "2024-01-01",
                "2024-01-02",
                "2024-02-10",
                "2024-03-12",
            ],
            "evaluation": ["x", "y", "z", "w"],
        }
    )
    config = _configuration(frame, evaluation_target_column="evaluation")
    fitted_columns = []
    original_fit_transform = preprocessing.IntelligentPreprocessor.fit_transform

    def capture_fit_columns(self, X, y=None, **fit_params):
        fitted_columns.extend(X.columns.tolist())
        assert y is None
        return original_fit_transform(self, X, y, **fit_params)

    monkeypatch.setattr(
        preprocessing.IntelligentPreprocessor,
        "fit_transform",
        capture_fit_columns,
    )
    result = prepare_targetless_features(frame, config)
    values = _matrix_values(result.matrix)

    assert result.input_row_count == result.output_row_count == 4
    assert np.isfinite(values).all()
    assert any("__automl_date" in name and "year" in name for name in result.output_feature_names)
    assert not any("evaluation" in name for name in result.output_feature_names)
    assert fitted_columns == ["amount", "category", "event_date"]
    assert result.output_feature_count == len(result.output_feature_names)


def test_categorical_matrix_is_sparse_and_dense_only_estimator_gets_bounded_dense_output(
    monkeypatch,
):
    sparse_spec = _install_test_estimator(monkeypatch)
    frame = pd.DataFrame({"category": ["a", "b", "a", "c"]})
    sparse_result = prepare_targetless_features(frame, _configuration(frame))
    assert sparse.issparse(sparse_result.matrix)
    assert sparse_result.representation == "sparse"

    _install_test_estimator(
        monkeypatch,
        supports_sparse_input=False,
        supports_dense_input=True,
    )
    dense_result = prepare_targetless_features(frame, _configuration(frame))
    assert isinstance(dense_result.matrix, np.ndarray)
    assert dense_result.representation == "dense"
    assert dense_result.output_row_count == 4
    assert sparse_spec.supports_sparse_input


def test_sparse_only_estimator_receives_sparse_numeric_output(monkeypatch):
    _install_test_estimator(
        monkeypatch,
        supports_sparse_input=True,
        supports_dense_input=False,
    )
    frame = pd.DataFrame({"measurement": [1.0, 2.0, 4.0]})
    result = prepare_targetless_features(frame, _configuration(frame))

    assert sparse.issparse(result.matrix)
    assert result.representation == "sparse"


def test_scaling_follows_catalog_requirements_and_nonnegative_constraints(monkeypatch):
    _install_test_estimator(monkeypatch, requires_scaling=True)
    frame = pd.DataFrame({"measurement": [1.0, 2.0, 3.0]})
    scaled = prepare_targetless_features(frame, _configuration(frame))
    assert _matrix_values(scaled.matrix).mean() == pytest.approx(0.0)
    with pytest.raises(FeaturePreparationError, match="requires scaling"):
        prepare_targetless_features(
            frame,
            _configuration(frame, preprocessing={"scaling": "none"}),
        )

    _install_test_estimator(monkeypatch, requires_nonnegative_input=True)
    signed = pd.DataFrame({"measurement": [-3.0, 0.0, 7.0]})
    nonnegative = prepare_targetless_features(signed, _configuration(signed))
    assert _matrix_values(nonnegative.matrix).min() == pytest.approx(0.0)
    assert _matrix_values(nonnegative.matrix).max() == pytest.approx(1.0)


def test_high_cardinality_is_capped_and_reported(monkeypatch):
    _install_test_estimator(monkeypatch)
    frame = pd.DataFrame({"category": [f"level-{index}" for index in range(100)]})
    config = _configuration(
        frame,
        preprocessing={"max_categories": 5, "rare_threshold": 0.01},
    )
    result = prepare_targetless_features(frame, config)

    assert result.output_feature_count <= 5
    assert any("High-cardinality" in warning for warning in result.warnings)
    assert result.resource_usage["estimated_sparse_output_bytes"] > 0


def test_dense_expansion_is_rejected_before_fit_when_it_exceeds_server_memory(monkeypatch):
    _install_test_estimator(
        monkeypatch,
        supports_sparse_input=False,
        supports_dense_input=True,
    )
    monkeypatch.setattr(settings, "TARGETLESS_MAX_MEMORY_MB", 1)
    frame = pd.DataFrame({"category": [f"level-{index}" for index in range(1_000)]})
    config = _configuration(
        frame,
        preprocessing={"max_categories": 500, "rare_threshold": 0.001},
    )
    with pytest.raises(FeaturePreparationError, match="Estimated dense preprocessing output"):
        prepare_targetless_features(frame, config)


def test_sparse_expansion_estimate_is_checked_against_server_memory(monkeypatch):
    _install_test_estimator(monkeypatch)
    monkeypatch.setattr(settings, "TARGETLESS_MAX_MEMORY_MB", 2)
    frame = pd.DataFrame({"flag": np.tile([True, False], 45_000)})
    config = _configuration(frame)

    with pytest.raises(FeaturePreparationError, match="Estimated sparse preprocessing output"):
        prepare_targetless_features(frame, config)


def test_actual_prepared_matrix_is_checked_against_server_memory(monkeypatch):
    _install_test_estimator(monkeypatch)
    monkeypatch.setattr(settings, "TARGETLESS_MAX_MEMORY_MB", 1)
    frame = pd.DataFrame({"signal": np.arange(1_000, dtype=float)})
    config = _configuration(frame)
    original_fit_transform = preprocessing.IntelligentPreprocessor.fit_transform
    original_names = preprocessing.IntelligentPreprocessor.get_feature_names_out

    def expanded_fit_transform(self, X, y=None, **fit_params):
        matrix = original_fit_transform(self, X, y, **fit_params)
        return np.tile(np.asarray(matrix), (1, 200))

    def expanded_names(self, input_features=None):
        return np.tile(original_names(self, input_features), 200)

    monkeypatch.setattr(
        preprocessing.IntelligentPreprocessor,
        "fit_transform",
        expanded_fit_transform,
    )
    monkeypatch.setattr(
        preprocessing.IntelligentPreprocessor,
        "get_feature_names_out",
        expanded_names,
    )

    with pytest.raises(FeaturePreparationError, match="Prepared matrix uses"):
        prepare_targetless_features(frame, config)


def test_variance_and_correlation_selection_are_label_free_and_optional(monkeypatch):
    _install_test_estimator(monkeypatch)
    values = np.asarray(
        [[1.0, 1.1, 0.0], [2.0, 2.1, 1.0], [3.0, 3.2, 0.0], [4.0, 4.1, 1.0]]
    )
    variance = TargetlessFeatureSelector("variance_filter", threshold=0.2).fit(values)
    assert variance.get_support(indices=True).tolist() == [0, 1, 2]
    correlation = TargetlessFeatureSelector(
        "correlation_filter", threshold=0.95
    ).fit(values)
    # CR19: scale-free normalized-variance ranking keeps column 0.
    assert correlation.get_support(indices=True).tolist() == [0, 2]
    with pytest.raises(FeatureSelectionError, match="does not accept target values"):
        TargetlessFeatureSelector("variance_filter", threshold=0.0).fit(
            values, y=np.asarray([0, 1, 0, 1])
        )

    frame = pd.DataFrame({"x": values[:, 0], "y": values[:, 1], "z": values[:, 2]})
    config = _configuration(
        frame,
        feature_selection=TargetlessFeatureSelectionConfig(
            method="correlation_filter", threshold=0.95
        ),
    )
    result = prepare_targetless_features(frame, config)
    assert result.output_feature_count == 2
    assert any("correlation" in item["reason"].lower() for item in result.dropped_features)


def test_fitted_pipeline_serializes_and_preserves_transform_output(tmp_path, monkeypatch):
    _install_test_estimator(monkeypatch)
    frame = pd.DataFrame(
        {"amount": [1.0, 2.0, 3.0], "kind": ["a", "b", "a"]}
    )
    result = prepare_targetless_features(frame, _configuration(frame))
    path = tmp_path / "targetless-preprocessor.joblib"
    joblib.dump(result.fitted_pipeline, path)
    restored = joblib.load(path)
    transformed = restored.transform(frame.loc[:, list(result.resolved_input_columns)])

    assert transformed.shape == result.matrix.shape
    assert np.allclose(_matrix_values(transformed), _matrix_values(result.matrix))


def test_preparation_does_not_mutate_data_or_change_row_order(monkeypatch):
    _install_test_estimator(monkeypatch)
    frame = pd.DataFrame({"row_order": [9, 2, 7, 1], "signal": [1.0, 2.0, 3.0, 4.0]})
    frame.attrs["_source_row_ids"] = [90, 20, 70, 10]
    frame.attrs["_source_row_id_kind"] = "source_row_position"
    original = frame.copy(deep=True)
    result = prepare_targetless_features(frame, _configuration(frame))

    assert frame.equals(original)
    assert result.source_row_mapping == (90, 20, 70, 10)
    assert _matrix_values(result.matrix)[:, 0].tolist() == [9.0, 2.0, 7.0, 1.0]


def test_loader_sample_scope_and_source_positions_survive_feature_preparation(
    monkeypatch,
):
    _install_test_estimator(monkeypatch)
    monkeypatch.setattr(settings, "MAX_ROWS_SAMPLE", 4)
    monkeypatch.setattr(settings, "TARGETLESS_MAX_ROWS", 100)
    monkeypatch.setattr(settings, "CSV_CHUNK_SIZE", 3)
    frame = data_loader.load_from_bytes(
        (
            "source_id,value\n"
            + "".join(f"{index},{index * 2}\n" for index in range(20))
        ).encode("utf-8"),
        "sample.csv",
    )
    config = _configuration(frame, feature_columns=["value"])
    result = prepare_targetless_features(frame, config)

    assert result.source_row_scope == "loaded_sample"
    assert result.source_row_id_kind == "source_row_position"
    assert result.original_source_row_count == 20
    assert result.source_row_mapping == tuple(frame.attrs["_source_row_ids"])
    assert len(set(result.source_row_mapping)) == 4
    assert result.input_row_count == result.output_row_count == 4
    assert any("4 of 20 source rows" in warning for warning in result.warnings)

