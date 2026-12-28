from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from app.core import eda as eda_core
from app.core import model_selector as model_selector_core
from app.core.preprocessing import normalize_preprocessing_config
from app.schemas.preprocessing import PreprocessingConfig
from app.workflows.tabular_workflow import TabularWorkflow


def test_prepare_training_data_separates_target_and_records_cleaning_operations():
    frame = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, 2.0, 3.0, 4.0],
            "category": ["a", "b", "b", "c", "d"],
            "target": ["yes", "no", "no", None, "yes"],
        }
    )

    result = TabularWorkflow().prepare_training_data(frame, "target")

    assert result.X.columns.tolist() == ["numeric", "category"]
    assert result.y.tolist() == ["yes", "no", "yes"]
    assert result.X.index.tolist() == [0, 1, 2]
    assert result.y.index.tolist() == [0, 1, 2]
    assert result.target_operations[0] == {"type": "drop_missing_target", "count": 1}
    # CR11: duplicate removal records the population change explicitly.
    dedup = result.target_operations[1]
    assert dedup["type"] == "drop_duplicates" and dedup["count"] == 1
    assert dedup["rows_before"] == 4 and dedup["rows_after"] == 3
    assert "deduplicated population" in dedup["warning"]


def test_prepare_training_data_normalizes_configuration_and_builds_blueprint():
    config = {
        "numeric_imputation": "constant",
        "numeric_fill_value": -1.0,
        "categorical_imputation": "constant",
        "categorical_fill_value": "missing",
        "scaling": "none",
        "max_categories": 12,
    }
    frame = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, 3.0],
            "category": ["a", "b", "a"],
            "target": [0, 1, 0],
        }
    )

    result = TabularWorkflow().prepare_training_data(frame, "target", config)

    assert result.preprocessing_config == config
    assert result.preprocessor.feature_columns == ["numeric", "category"]
    assert result.preprocessor.numeric_imputation == "constant"
    assert result.preprocessor.numeric_fill_value == -1.0
    assert result.preprocessor.categorical_imputation == "constant"
    assert result.preprocessor.categorical_fill_value == "missing"
    assert result.preprocessor.scaling == "none"
    assert result.preprocessing_operations[0]["type"] == "preprocessing_blueprint"
    assert result.preprocessing_operations[0]["columns"] == ["numeric", "category"]
    with pytest.raises(NotFittedError):
        check_is_fitted(result.preprocessor)


def test_partial_configuration_keeps_only_overrides_and_uses_core_defaults():
    frame = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, 3.0],
            "category": ["a", "b", "a"],
            "target": [0, 1, 0],
        }
    )

    result = TabularWorkflow().prepare_training_data(
        frame,
        "target",
        {"numeric_imputation": "mean"},
    )
    blueprint = result.preprocessor
    blueprint_operation = result.preprocessing_operations[0]

    assert result.preprocessing_config == {"numeric_imputation": "mean"}
    assert blueprint.numeric_imputation == "mean"
    assert blueprint.numeric_fill_value == 0.0
    assert blueprint.numeric_missing_indicator is False
    assert blueprint.categorical_imputation == "most_frequent"
    assert blueprint.categorical_fill_value == "__MISSING__"
    assert blueprint.categorical_missing_indicator is False
    assert blueprint.scaling == "automatic"
    assert blueprint.categorical_unknown_handling == "infrequent_if_exist"
    assert blueprint.max_categories == 50
    assert blueprint.rare_threshold == 0.05
    assert blueprint_operation["numeric_imputation"] == "mean"
    assert blueprint_operation["categorical_imputation"] == "most_frequent"
    assert blueprint_operation["scaling"] == "automatic"
    assert blueprint_operation["categorical_unknown_handling"] == "infrequent_if_exist"
    assert blueprint_operation["max_categories"] == 50
    assert blueprint_operation["rare_threshold"] == 0.05


def test_preprocessing_configuration_normalization_is_idempotent():
    config = {"scaling": "standard", "numeric_imputation": "mean"}

    normalized = normalize_preprocessing_config(config)

    assert normalized == config
    assert normalize_preprocessing_config(normalized) == normalized


def test_prepare_training_data_accepts_preprocessing_config_model():
    frame = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, 3.0],
            "category": ["a", "b", "a"],
            "target": [0, 1, 0],
        }
    )
    config = PreprocessingConfig(scaling="none", numeric_imputation="mean")

    result = TabularWorkflow().prepare_training_data(frame, "target", config)

    assert result.preprocessing_config == {
        "numeric_imputation": "mean",
        "scaling": "none",
    }
    assert result.preprocessor.numeric_imputation == "mean"
    assert result.preprocessor.scaling == "none"


def test_missing_values_and_numeric_categorical_types_remain_for_training():
    frame = pd.DataFrame(
        {
            "numeric": [1.0, np.nan, 3.0],
            "category": ["a", None, "b"],
            "target": [0, 1, 0],
        }
    )

    result = TabularWorkflow().prepare_training_data(frame, "target")

    assert result.X["numeric"].isna().tolist() == [False, True, False]
    assert result.X["category"].isna().tolist() == [False, True, False]
    assert pd.api.types.is_numeric_dtype(result.X["numeric"].dtype)
    assert pd.api.types.is_object_dtype(result.X["category"].dtype)
    with pytest.raises(NotFittedError):
        check_is_fitted(result.preprocessor)


def test_adapter_hook_runs_after_target_preparation_before_blueprint(monkeypatch):
    from app.core import preprocessing

    frame = pd.DataFrame(
        {"feature": [1.0, np.nan, 3.0], "target": [0, 1, 0]}
    )
    observed = []
    original_build_preprocessor = preprocessing.build_preprocessor

    def record_build(X, config=None):
        observed.append(("build", X.copy()))
        return original_build_preprocessor(X, config)

    monkeypatch.setattr(preprocessing, "build_preprocessor", record_build)

    def before_build(X, y):
        observed.append(("adapter", X.copy(), y.copy()))

    TabularWorkflow().prepare_training_data(
        frame,
        "target",
        before_preprocessor_build=before_build,
    )

    assert [entry[0] for entry in observed] == ["adapter", "build"]
    assert observed[0][1]["feature"].isna().tolist() == [False, True, False]


def test_run_eda_forwards_inputs_and_returns_core_result_unchanged(monkeypatch):
    frame = pd.DataFrame({"feature": [1.0, 2.0], "target": [0, 1]})
    core_result = {"summary": {"target": "target"}, "figures": {"target": "chart"}}
    calls = []

    def fake_run_eda(received_frame, *, target=None, task_type=None):
        calls.append((received_frame, target, task_type))
        return core_result

    monkeypatch.setattr(eda_core, "run_eda", fake_run_eda)

    result = TabularWorkflow().run_eda(
        frame,
        target="target",
        task_type=None,
    )

    assert calls == [(frame, "target", None)]
    assert calls[0][0] is frame
    assert result is core_result


@pytest.mark.parametrize("explicit_target", [None, "target"])
def test_detect_target_column_forwards_inputs_and_returns_core_result_unchanged(
    monkeypatch, explicit_target
):
    frame = pd.DataFrame({"feature": [1.0, 2.0], "target": [0, 1]})
    core_result = {"status": "selected", "selected": "target"}
    calls = []

    def fake_detect_target_column(received_frame, *, explicit_target=None):
        calls.append((received_frame, explicit_target))
        return core_result

    monkeypatch.setattr(
        model_selector_core,
        "detect_target_column",
        fake_detect_target_column,
    )

    result = TabularWorkflow().detect_target_column(
        frame,
        explicit_target=explicit_target,
    )

    assert len(calls) == 1
    assert calls[0][0] is frame
    assert calls[0][1] == explicit_target
    assert result is core_result
