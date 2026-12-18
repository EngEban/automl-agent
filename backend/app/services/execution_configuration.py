"""Adapters and dataset-aware validation for Core execution configuration."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
from pydantic import BaseModel

from app.config.settings import settings
from app.core import model_selector, preprocessing, trainer
from app.schemas.execution_configuration import (
    EffectiveTrainingSettings,
    ExecutionConfiguration,
    ExecutionNeedsInput,
    ExecutionOptions,
    LegacyAnalysisOptions,
)
from app.schemas.reports import ReportMode
from app.workflows.tabular_workflow import TabularWorkflow


def _mapping_from(value: Any, *, name: str) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{name} must be an options object.")


def adapt_tool_arguments(arguments: Mapping[str, Any] | BaseModel) -> ExecutionOptions:
    """Validate the existing closed Agent tool shape as shared Core options."""
    payload = _mapping_from(arguments, name="Tool arguments")
    if payload.get("task_type") == "auto":
        payload["task_type"] = None
    return ExecutionOptions.model_validate(payload)


def adapt_analysis_options(options: Mapping[str, Any] | BaseModel | None) -> ExecutionOptions:
    """Translate current AnalysisOptions without changing its public schema."""
    if options is None:
        return ExecutionOptions()
    return ExecutionOptions.model_validate(
        _mapping_from(options, name="Analysis options")
    )


def adapt_legacy_analysis_options(
    options: Mapping[str, Any] | BaseModel | None,
) -> LegacyAnalysisOptions:
    """Validate the legacy worker's target/training/report option mapping."""
    if options is None:
        return LegacyAnalysisOptions()
    return LegacyAnalysisOptions.model_validate(
        _mapping_from(options, name="Legacy analysis options")
    )


def options_from_execution_configuration(
    configuration: ExecutionConfiguration,
) -> ExecutionOptions:
    """Recover the original request controls so Core can revalidate the data."""
    payload = configuration.model_dump(
        exclude={"session_id", "task_type_source", "effective_training", "report_mode"}
    )
    if configuration.task_type_source == "inferred":
        payload["task_type"] = None
    return ExecutionOptions.model_validate(payload)


def validate_execution_configuration(
    session_id: str,
    options: ExecutionOptions | LegacyAnalysisOptions | ExecutionConfiguration | Mapping[str, Any],
    frame: pd.DataFrame,
    *,
    stored_target: str | None = None,
    report_mode: ReportMode | None = None,
    workflow: TabularWorkflow | None = None,
) -> ExecutionConfiguration | ExecutionNeedsInput:
    """Resolve and validate options against the selected Dataset's training rows.

    This function intentionally performs only pure in-memory validation. The
    caller must verify session ownership before loading or passing the Dataset.
    """
    if isinstance(options, ExecutionConfiguration):
        if str(options.session_id) != str(session_id):
            raise ValueError("Execution configuration session_id does not match the selected session.")
        report_mode = options.report_mode if report_mode is None else report_mode
        source_options = options_from_execution_configuration(options)
    elif isinstance(options, LegacyAnalysisOptions):
        report_mode = options.report_mode if report_mode is None else report_mode
        source_options = ExecutionOptions(target_column=options.target_column)
    elif isinstance(options, ExecutionOptions):
        source_options = options
    else:
        source_options = adapt_tool_arguments(options)

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset validation requires a pandas DataFrame.")

    explicit_target = source_options.target_column or stored_target
    target_detector = workflow or TabularWorkflow()
    target_result = target_detector.detect_target_column(
        frame,
        explicit_target=explicit_target,
    )
    target = target_result.get("selected")
    if not target:
        return ExecutionNeedsInput(
            error=target_result.get("message", "Choose a target column before training."),
            target_candidates=[
                str(item["column"])
                for item in target_result.get("candidates", [])
                if isinstance(item, dict) and item.get("column")
            ],
        )

    # Match the trainer's target cleaning before resolving its training split.
    X, y, _ = preprocessing.prepare_xy_for_training(frame, target)
    if X.shape[1] == 0:
        raise ValueError("Training requires at least one feature column besides the target.")
    split_features = pd.DataFrame(index=pd.RangeIndex(len(X)))
    del X

    target_is_categorical = model_selector.is_categorical_target_schema(frame[target])
    if source_options.task_type is None:
        X_train, _, y_train, _, task_type = trainer._split_data_after_training_inference(
            split_features,
            y,
            target_is_categorical=target_is_categorical,
            target_name=target,
        )
        task_type_source = "inferred"
    else:
        model_selector.infer_task_type(y, explicit_task_type=source_options.task_type)
        X_train, _, y_train, _ = trainer._split_data(
            split_features, y, source_options.task_type
        )
        task_type = source_options.task_type
        task_type_source = "explicit"

    if task_type == "regression" and not pd.api.types.is_numeric_dtype(y.dtype):
        raise ValueError(
            "Regression requires a numeric target. Convert the selected target "
            "to numeric measurements or choose classification."
        )

    scoring = trainer._validated_cv_scoring(task_type, source_options.cv_scoring)
    if source_options.tuning_enabled is False and source_options.tuning_trials is not None:
        raise ValueError("tuning_trials cannot be set when tuning_enabled is false.")
    effective_trials = int(source_options.tuning_trials or 10)
    if not 1 <= effective_trials <= 10:
        raise ValueError("tuning_trials must be between 1 and 10.")

    splitter = trainer._cv_configuration(
        y_train,
        task_type,
        requested_folds=source_options.cv_folds,
    )
    if splitter is None:
        raise ValueError(
            "The independent holdout was created, but the remaining training "
            "partition is too small for reliable cross-validation. Add more "
            "training data or adjust TEST_SIZE."
        )

    n_classes = int(y_train.nunique()) if task_type == "classification" else 2
    normalized_model_selection = model_selector.normalize_model_selection(
        source_options.model_selection,
        task_type=task_type,
    )
    candidates = model_selector.get_candidate_models(
        task_type,
        n_samples=len(X_train),
        n_classes=n_classes,
        n_cv_folds=int(splitter.n_splits),
        requested_models=normalized_model_selection,
    )
    normalized_preprocessing = preprocessing.normalize_preprocessing_config(
        source_options.preprocessing
    )
    preprocessing.validate_preprocessing_compatibility(
        normalized_preprocessing,
        candidates,
    )

    tuning_is_enabled = source_options.tuning_enabled is not False and (
        source_options.tuning_enabled is True
        or source_options.tuning_trials is not None
        or len(X_train) > 50
    )
    effective = EffectiveTrainingSettings(
        model_candidates=[name for name, _ in candidates],
        cv_folds=int(splitter.n_splits),
        cv_scoring=scoring,
        tuning_enabled=bool(tuning_is_enabled),
        tuning_trials=effective_trials if tuning_is_enabled else None,
        test_size=float(settings.TEST_SIZE),
        random_state=int(settings.RANDOM_STATE),
    )
    configuration_values = source_options.model_dump()
    configuration_values.update(
        {
            "model_selection": normalized_model_selection,
            "session_id": str(session_id),
            "target_column": str(target),
            "task_type": task_type,
            "task_type_source": task_type_source,
            "effective_training": effective,
            "report_mode": "standard" if report_mode is None else report_mode,
        }
    )
    return ExecutionConfiguration.model_validate(configuration_values)
