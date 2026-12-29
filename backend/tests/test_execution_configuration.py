"""Tests for the canonical, dataset-validated training configuration."""
from __future__ import annotations

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pandas as pd
import pytest
from pydantic import ValidationError

from app.core import model_selector, trainer
from app.config.settings import settings
from app.schemas.chat import AnalysisOptions
from app.schemas.execution_configuration import (
    EffectiveTrainingSettings,
    ExecutionConfiguration,
    ExecutionNeedsInput,
)
from app.services.execution_configuration import (
    adapt_analysis_options,
    adapt_legacy_analysis_options,
    adapt_tool_arguments,
    validate_execution_configuration,
)


def _classification_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal": list(range(100)),
            "label": ["negative", "positive"] * 50,
        }
    )


def _regression_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal": list(range(100)),
            "revenue": [float(value * 2 + 3) for value in range(100)],
        }
    )


def test_shared_analysis_options_keep_the_public_fields_and_defaults():
    assert set(AnalysisOptions.model_fields) == {
        "target_column",
        "task_type",
        "feature_selection",
        "feature_selection_opt_out",
        "feature_selection_recommendation_id",
        "preprocessing",
        "model_selection",
        "cv_folds",
        "cv_scoring",
        "tuning_enabled",
        "tuning_trials",
        "split_strategy",
        "group_column",
        "time_column",
        "random_state",
    }
    assert AnalysisOptions().model_dump() == {
        "target_column": None,
        "task_type": None,
        "feature_selection": None,
        "feature_selection_opt_out": None,
        "feature_selection_recommendation_id": None,
        "preprocessing": None,
        "model_selection": None,
        "cv_folds": None,
        "cv_scoring": None,
        "tuning_enabled": None,
        "tuning_trials": None,
        "split_strategy": None,
        "group_column": None,
        "time_column": None,
        "random_state": None,
    }


def test_tool_and_analysis_adapters_validate_current_supported_options():
    tool_options = adapt_tool_arguments(
        {
            "target_column": "label",
            "task_type": "auto",
            "model_selection": ["LogisticRegression"],
            "cv_folds": 2,
            "tuning_enabled": False,
        }
    )
    analysis_options = adapt_analysis_options(
        AnalysisOptions.model_validate(
            {"target_column": "label", "task_type": "classification"}
        )
    )

    assert tool_options.target_column == "label"
    assert tool_options.task_type is None
    assert analysis_options.task_type == "classification"
    with pytest.raises(ValidationError):
        adapt_tool_arguments({"target_column": "label", "unexpected": True})


def test_canonical_classification_configuration_has_predictable_json():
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
        "session-1", options, _classification_frame()
    )

    assert isinstance(configuration, ExecutionConfiguration)
    assert configuration.session_id == "session-1"
    assert configuration.target_column == "label"
    assert configuration.task_type == "classification"
    assert configuration.task_type_source == "explicit"
    assert configuration.report_mode == "standard"
    assert configuration.effective_training == EffectiveTrainingSettings(
        model_candidates=["LogisticRegression"],
        cv_folds=2,
        cv_scoring="F1_Weighted",
        tuning_enabled=False,
        tuning_trials=None,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE,
    )
    serialized = configuration.model_dump_json()
    assert ExecutionConfiguration.model_validate_json(serialized) == configuration


def test_canonical_regression_configuration_resolves_automatic_defaults():
    options = adapt_tool_arguments({"target_column": "revenue"})
    frame = _regression_frame()
    configuration = validate_execution_configuration("session-2", options, frame)

    assert configuration.task_type == "regression"
    assert configuration.task_type_source == "inferred"
    # The effective values use the same training-only split and Core helpers.
    expected_split = trainer._split_data_after_training_inference(
        frame[["signal"]],
        frame["revenue"],
        target_is_categorical=False,
        target_name="revenue",
    )
    expected_X_train, _, expected_y_train, _, _ = expected_split
    expected_candidates = model_selector.get_candidate_models(
        "regression", n_samples=len(expected_X_train), n_classes=2
    )
    expected_cv = trainer._cv_configuration(expected_y_train, "regression")

    assert configuration.effective_training.model_candidates == [
        name for name, _ in expected_candidates
    ]
    assert configuration.effective_training.cv_folds == expected_cv.n_splits
    assert configuration.effective_training.cv_scoring == "R2"
    assert configuration.effective_training.tuning_enabled is True
    assert configuration.effective_training.tuning_trials == 10


def test_target_and_task_ambiguity_stays_explicit():
    no_obvious_target = pd.DataFrame(
        {"alpha": list(range(30)), "beta": list(range(100, 130))}
    )
    missing_target = validate_execution_configuration(
        "session-3", adapt_tool_arguments({}), no_obvious_target
    )
    assert isinstance(missing_target, ExecutionNeedsInput)
    assert missing_target.error_type == "TargetSelectionRequired"

    ambiguous_numeric_target = pd.DataFrame(
        {
            "signal": list(range(80)),
            "encoded_code": [10, 20, 30, 40] * 20,
        }
    )
    with pytest.raises(ValueError, match="Specify 'classification' or 'regression'"):
        validate_execution_configuration(
            "session-3",
            adapt_tool_arguments({"target_column": "encoded_code"}),
            ambiguous_numeric_target,
        )


def test_target_model_preprocessing_cv_and_tuning_constraints_are_enforced():
    frame = _classification_frame()

    with pytest.raises(ValueError, match="does not exist"):
        validate_execution_configuration(
            "session-4",
            adapt_tool_arguments({"target_column": "missing", "task_type": "classification"}),
            frame,
        )

    neighbor_options = adapt_tool_arguments({"model_selection": ["KNeighborsClassifier"]})
    assert neighbor_options.model_selection == ["KNeighborsClassifier"]
    with pytest.raises(ValidationError, match="incompatible with classification"):
        adapt_tool_arguments(
            {"task_type": "classification", "model_selection": ["LinearRegression"]}
        )
    with pytest.raises(ValidationError):
        adapt_tool_arguments({"cv_folds": 6})
    with pytest.raises(ValidationError):
        adapt_tool_arguments({"tuning_trials": 11})
    with pytest.raises(ValidationError):
        adapt_tool_arguments({"preprocessing": {"rare_threshold": 0}})
    with pytest.raises(ValidationError):
        adapt_tool_arguments({"preprocessing": {"max_categories": 501}})
    with pytest.raises(ValidationError):
        adapt_tool_arguments(
            {
                "feature_selection": {
                    "method": "extra_trees",
                    "top_k": 2,
                    "n_estimators": 201,
                }
            }
        )
    with pytest.raises(ValidationError):
        adapt_tool_arguments({"tuning_enabled": False, "tuning_trials": 2})
    with pytest.raises(ValidationError):
        adapt_tool_arguments(
            {"feature_selection": {"method": "mutual_information", "top_k": 2, "min_features": 3}}
        )

    with pytest.raises(ValueError, match="Regression requires a numeric target"):
        validate_execution_configuration(
            "session-4",
            adapt_tool_arguments(
                {
                    "target_column": "label",
                    "task_type": "regression",
                    "model_selection": ["LinearRegression"],
                }
            ),
            frame,
        )

    rare_class_frame = pd.DataFrame(
        {"signal": list(range(100)), "label": ["rare"] * 3 + ["common"] * 97}
    )
    with pytest.raises(ValueError, match="cv_folds=2 is too high for the rarest class"):
        validate_execution_configuration(
            "session-4",
            adapt_tool_arguments(
                {
                    "target_column": "label",
                    "task_type": "classification",
                    "cv_folds": 2,
                    "tuning_enabled": False,
                }
            ),
            rare_class_frame,
        )

    with pytest.raises(ValueError, match="Scaling 'none' is incompatible"):
        validate_execution_configuration(
            "session-4",
            adapt_tool_arguments(
                {
                    "target_column": "label",
                    "task_type": "classification",
                    "model_selection": ["LogisticRegression"],
                    "preprocessing": {"scaling": "none"},
                }
            ),
            frame,
        )

    with pytest.raises(ValueError, match="must be unique"):
        validate_execution_configuration(
            "session-4",
            adapt_tool_arguments(
                {
                    "target_column": "label",
                    "task_type": "classification",
                    "model_selection": ["LogisticRegression", "LogisticRegression"],
                }
            ),
            frame,
        )


def test_inferred_task_does_not_reinterpret_task_specific_stable_model_ids():
    options = adapt_tool_arguments({
        "target_column": "revenue",
        "model_selection": ["classification.decision_tree"],
    })

    with pytest.raises(ValueError, match="incompatible with regression"):
        validate_execution_configuration(
            "session-4",
            options,
            _regression_frame(),
        )

    compatible = validate_execution_configuration(
        "session-4",
        adapt_tool_arguments({
            "target_column": "label",
            "model_selection": ["classification.decision_tree"],
            "tuning_enabled": False,
        }),
        _classification_frame(),
    )
    assert compatible.model_selection == ["DecisionTree"]
    assert compatible.effective_training.model_candidates == ["DecisionTree"]


def test_legacy_adapter_preserves_target_and_rejects_unsupported_report_mode():
    options = adapt_legacy_analysis_options(
        {"target_column": "label", "report_mode": "standard"}
    )

    assert options.target_column == "label"
    assert options.report_mode == "standard"
    assert not hasattr(options, "task_type")
    with pytest.raises(ValidationError):
        adapt_legacy_analysis_options({"target_column": "label", "report_mode": "ai"})
    with pytest.raises(ValidationError):
        adapt_legacy_analysis_options({"task_type": "classification"})

