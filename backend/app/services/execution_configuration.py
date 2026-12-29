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
    TargetlessExecutionConfiguration,
    TargetlessExecutionOptions,
    TargetlessResourceLimits,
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
    payload = _mapping_from(options, name="Analysis options")
    # The recommendation reference is an Advanced lifecycle handle, not a
    # Core training option; the executor reserves it separately.
    payload.pop("feature_selection_recommendation_id", None)
    return ExecutionOptions.model_validate(payload)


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

    from app.core.split_strategy import normalize_split_options, validate_split_column

    # ML-21: per-run seed (settings default) drives resolution splits
    # exactly as it will drive the trainer.
    effective_seed = (
        int(settings.RANDOM_STATE)
        if source_options.random_state is None
        else int(source_options.random_state)
    )
    strategy, split_column = normalize_split_options(
        source_options.split_strategy,
        source_options.group_column,
        source_options.time_column,
    )
    if strategy != "random":
        validate_split_column(
            frame, strategy=strategy, split_column=split_column,
            target_column=str(target),
        )
    # Match the trainer's target cleaning before resolving its training split.
    X, y, _ = preprocessing.prepare_xy_for_training(frame, target)
    if X.shape[1] == 0:
        raise ValueError("Training requires at least one feature column besides the target.")
    if strategy != "random" and X.shape[1] < 2:
        raise ValueError(
            "Training requires at least one feature column besides the "
            "target and the split column."
        )
    split_features = pd.DataFrame(index=pd.RangeIndex(len(X)))
    if strategy == "random":
        del X

    target_is_categorical = model_selector.is_categorical_target_schema(frame[target])
    if source_options.task_type is None:
        X_train, _, y_train, _, task_type = trainer._split_data_after_training_inference(
            split_features,
            y,
            target_is_categorical=target_is_categorical,
            target_name=target,
            random_state=effective_seed,
        )
        task_type_source = "inferred"
    elif strategy != "random":
        from app.core.split_strategy import cv_splitter as _strategy_cv
        from app.core.split_strategy import holdout_indices as _strategy_holdout

        model_selector.infer_task_type(y, explicit_task_type=source_options.task_type)
        train_idx, _test_idx, _meta = _strategy_holdout(
            X, y, strategy=strategy, split_column=split_column,
            task_type=source_options.task_type,
            test_size=float(settings.TEST_SIZE),
            random_state=effective_seed,
        )
        X_train, y_train = split_features.iloc[train_idx], y.iloc[train_idx]
        task_type = source_options.task_type
        task_type_source = "explicit"
        _strategy_splitter = _strategy_cv(
            strategy=strategy, n_train=len(X_train),
            n_groups=int(X[split_column].iloc[train_idx].nunique())
            if strategy == "group" else None,
            requested_folds=source_options.cv_folds,
        )
        if _strategy_splitter is None:
            raise ValueError(
                "The split training partition is too small for "
                "cross-validation. Add more data or adjust TEST_SIZE."
            )
    else:
        model_selector.infer_task_type(y, explicit_task_type=source_options.task_type)
        X_train, _, y_train, _ = trainer._split_data(
            split_features, y, source_options.task_type,
            random_state=effective_seed,
        )
        task_type = source_options.task_type
        task_type_source = "explicit"

    if task_type == "regression" and not pd.api.types.is_numeric_dtype(y.dtype):
        raise ValueError(
            "Regression requires a numeric target. Convert the selected target "
            "to numeric measurements or choose classification."
        )

    # ML-6: resolve the same imbalance-aware default the trainer will use.
    scoring = trainer._validated_cv_scoring(
        task_type, source_options.cv_scoring, y_train
    )
    if source_options.tuning_enabled is False and source_options.tuning_trials is not None:
        raise ValueError("tuning_trials cannot be set when tuning_enabled is false.")
    effective_trials = int(source_options.tuning_trials or 10)
    if not 1 <= effective_trials <= 10:
        raise ValueError("tuning_trials must be between 1 and 10.")

    splitter = (
        _strategy_splitter if strategy != "random"
        else trainer._cv_configuration(
            y_train,
            task_type,
            requested_folds=source_options.cv_folds,
            random_state=effective_seed,
        )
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
        random_state=effective_seed,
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


def targetless_feature_frame(
    frame: pd.DataFrame,
    configuration: TargetlessExecutionConfiguration,
) -> pd.DataFrame:
    """Return only the resolved training features, never the evaluation label."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Targetless data selection requires a pandas DataFrame.")
    if not isinstance(configuration, TargetlessExecutionConfiguration):
        raise TypeError("configuration must be a TargetlessExecutionConfiguration.")
    if (
        configuration.evaluation_target_column is not None
        and configuration.evaluation_target_column in configuration.feature_columns
    ):
        raise ValueError("The evaluation target cannot be included in training features.")

    missing = [column for column in configuration.feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(
            "Selected targetless feature column(s) do not exist in the dataset: "
            + ", ".join(repr(column) for column in missing)
            + "."
        )
    if frame.columns.has_duplicates:
        raise ValueError("Targetless data requires unique dataset column names.")
    return frame.loc[:, configuration.feature_columns].copy()


def _targetless_resource_limits() -> TargetlessResourceLimits:
    """Build immutable execution limits from server configuration only."""
    return TargetlessResourceLimits(
        max_rows=min(settings.TARGETLESS_MAX_ROWS, settings.MAX_ROWS_SAMPLE),
        max_features=settings.TARGETLESS_MAX_FEATURES,
        max_memory_mb=settings.TARGETLESS_MAX_MEMORY_MB,
        max_execution_seconds=settings.TARGETLESS_MAX_EXECUTION_SECONDS,
    )


def _validate_estimator_parameters(estimator: Any, parameters: Mapping[str, Any]) -> None:
    schemas = {item.name: item for item in estimator.parameter_schemas}
    if len(schemas) != len(estimator.parameter_schemas):
        raise ValueError(
            f"Estimator '{estimator.id}' has duplicate parameter validation metadata."
        )
    unsupported = sorted(set(parameters) - set(schemas))
    if unsupported:
        raise ValueError(
            f"Unsupported estimator parameter(s) for '{estimator.id}': "
            f"{', '.join(unsupported)}."
        )

    for name, value in parameters.items():
        schema = schemas[name]
        value_type = schema.value_type
        if value is None and schema.allow_none:
            continue
        if value_type == "integer":
            matches_type = type(value) is int
        elif value_type == "number":
            matches_type = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif value_type == "boolean":
            matches_type = type(value) is bool
        elif value_type == "string":
            matches_type = isinstance(value, str)
        elif value_type in {"number_or_auto", "number_or_mode"}:
            matches_type = (
                isinstance(value, (int, float)) and not isinstance(value, bool)
            ) or (isinstance(value, str) and value in schema.allowed_values)
        elif value_type == "integer_or_fraction":
            matches_type = (type(value) is int and value >= 1) or (
                type(value) is float and 0 < value <= 1
            )
        elif value_type == "integer_fraction_or_auto":
            matches_type = (type(value) is int and value >= 1) or (
                type(value) is float and 0 < value <= 1
            ) or (isinstance(value, str) and value in schema.allowed_values)
        else:
            raise ValueError(
                f"Estimator '{estimator.id}' has invalid parameter type metadata "
                f"for '{name}'."
            )
        if value_type not in {
            "integer", "number", "number_or_auto", "number_or_mode",
            "integer_or_fraction", "integer_fraction_or_auto",
        } and (
            schema.minimum is not None or schema.maximum is not None
        ):
            raise ValueError(
                f"Estimator '{estimator.id}' has invalid numeric bounds for '{name}'."
            )
        if not matches_type:
            if (
                value_type in {"integer_or_fraction", "integer_fraction_or_auto"}
                and type(value) is float
                and value > 1
            ):
                raise ValueError(
                    f"Estimator parameter '{name}' for '{estimator.id}' must be an integer or a fraction in (0, 1]."
                )
            raise ValueError(
                f"Estimator parameter '{name}' for '{estimator.id}' must have type "
                f"'{value_type}'."
            )
        if value_type in {
            "integer", "number", "number_or_auto", "number_or_mode",
            "integer_or_fraction", "integer_fraction_or_auto",
        } and isinstance(value, (int, float)):
            if value_type in {"integer_or_fraction", "integer_fraction_or_auto"} and type(value) is float and value > 1:
                raise ValueError(
                    f"Estimator parameter '{name}' for '{estimator.id}' must be an integer or a fraction in (0, 1]."
                )
            if schema.minimum is not None and value < schema.minimum:
                raise ValueError(
                    f"Estimator parameter '{name}' for '{estimator.id}' must be at "
                    f"least {schema.minimum}."
                )
            if schema.maximum is not None and value > schema.maximum:
                raise ValueError(
                    f"Estimator parameter '{name}' for '{estimator.id}' must be at "
                    f"most {schema.maximum}."
                )
        if schema.allowed_values and isinstance(value, str) and value not in schema.allowed_values:
            raise ValueError(
                f"Estimator parameter '{name}' for '{estimator.id}' must be one of "
                f"{schema.allowed_values}."
            )

    if "n_jobs" in parameters and parameters["n_jobs"] > settings.TARGETLESS_MAX_ESTIMATOR_JOBS:
        raise ValueError(
            "Estimator parameter 'n_jobs' exceeds the server targetless worker limit "
            f"of {settings.TARGETLESS_MAX_ESTIMATOR_JOBS}."
        )
    if "cache_size" in parameters:
        cache_ceiling = max(32, min(256, settings.TARGETLESS_MAX_MEMORY_MB // 2))
        if parameters["cache_size"] > cache_ceiling:
            raise ValueError(
                f"Estimator parameter 'cache_size' cannot exceed the server limit of {cache_ceiling} MiB."
            )


def validate_targetless_execution_configuration(
    session_id: str,
    options: TargetlessExecutionOptions
    | TargetlessExecutionConfiguration
    | Mapping[str, Any],
    frame: pd.DataFrame,
    *,
    stored_target_column: str | None = None,
) -> TargetlessExecutionConfiguration:
    """Resolve an explicit targetless request without target inference or fitting.

    Only stable IDs present in the implemented catalog and marked targetless
    are accepted. Callers must verify ownership before loading or passing the
    dataset, as with supervised config.

    Leakage guard (P6): when ``stored_target_column`` (the session's stored
    supervised target) is supplied and exists in the dataset, it is always
    excluded from the resolved features — for ``feature_columns=None`` /
    ``"all"`` and for explicit lists alike — and the exclusion is recorded
    on the canonical configuration as ``excluded_session_target_column``.
    """
    recorded_excluded_target: str | None = None
    if isinstance(options, TargetlessExecutionConfiguration):
        if str(options.session_id) != str(session_id):
            raise ValueError(
                "Targetless execution configuration session_id does not match "
                "the selected session."
            )
        recorded_excluded_target = options.excluded_session_target_column
        source_options = TargetlessExecutionOptions.model_validate(
            options.model_dump(
                exclude={
                    "session_id",
                    "resource_limits",
                    "excluded_session_target_column",
                }
            )
        )
    elif isinstance(options, TargetlessExecutionOptions):
        source_options = options
    else:
        source_options = TargetlessExecutionOptions.model_validate(
            _mapping_from(options, name="Targetless execution options")
        )

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Targetless dataset validation requires a pandas DataFrame.")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must not be empty.")

    from app.core import model_catalog

    try:
        estimator = model_catalog.get_estimator_spec(source_options.estimator_id)
    except ValueError:
        raise ValueError(
            f"Targetless estimator '{source_options.estimator_id}' is not implemented. "
            "Choose an estimator currently listed for this targetless task."
        ) from None
    if estimator.id != source_options.estimator_id:
        raise ValueError("Targetless execution requires a stable estimator ID.")
    if estimator.task_type != source_options.task_type:
        raise ValueError(
            f"Estimator '{source_options.estimator_id}' is incompatible with "
            f"{source_options.task_type}."
        )
    if estimator.requires_target:
        raise ValueError(
            f"Estimator '{source_options.estimator_id}' requires a target and "
            "cannot be used for targetless execution."
        )
    # CR31: resolve the seed placeholder from current settings.
    parameters = model_catalog.effective_estimator_parameters(
        estimator, source_options.estimator_parameters
    )
    supported_methods = model_catalog.supported_methods_for(estimator, parameters)
    if not {"fit", "fit_predict"}.intersection(supported_methods):
        raise ValueError(
            f"Estimator '{source_options.estimator_id}' does not support fit or fit_predict."
        )

    _validate_estimator_parameters(estimator, parameters)
    if estimator.task_type == "dimensionality_reduction":
        model_catalog.validate_estimator_parameters(estimator, parameters)
        nonnegative_transform = (
            source_options.preprocessing.nonnegative_transform
            if source_options.preprocessing is not None
            else None
        )
        if estimator.id == "dimensionality_reduction.nmf":
            if nonnegative_transform != "minmax":
                raise ValueError(
                    "NMF requires preprocessing.nonnegative_transform='minmax' to be selected explicitly."
                )
        elif nonnegative_transform is not None:
            raise ValueError(
                "preprocessing.nonnegative_transform is supported only for NMF."
            )

    columns = list(frame.columns)
    if any(not isinstance(column, str) or not column.strip() for column in columns):
        raise ValueError(
            "Targetless execution requires non-empty string dataset column names."
        )
    if frame.columns.has_duplicates:
        raise ValueError("Targetless execution requires unique dataset column names.")

    evaluation_target = source_options.evaluation_target_column
    if evaluation_target is not None and evaluation_target not in columns:
        raise ValueError(
            f"evaluation_target_column '{evaluation_target}' does not exist in the dataset."
        )
    if source_options.feature_columns is None:
        resolved_features = [
            column for column in columns if column != evaluation_target
        ]
    else:
        resolved_features = list(source_options.feature_columns)
        missing_features = [
            column for column in resolved_features if column not in columns
        ]
        if missing_features:
            raise ValueError(
                "Selected targetless feature column(s) do not exist in the dataset: "
                + ", ".join(repr(column) for column in missing_features)
                + "."
            )
        if evaluation_target in resolved_features:
            raise ValueError(
                "evaluation_target_column cannot be selected as a training feature."
            )
    # P6 leakage guard: the stored session target never enters targetless
    # fitting, however the feature list was supplied.
    excluded_session_target = recorded_excluded_target
    stored_target = (
        stored_target_column.strip()
        if isinstance(stored_target_column, str) and stored_target_column.strip()
        else None
    )
    if stored_target is not None and stored_target in columns:
        if stored_target in resolved_features:
            resolved_features = [
                column for column in resolved_features if column != stored_target
            ]
            excluded_session_target = stored_target
        elif source_options.feature_columns is None:
            # "all eligible columns" would have included the stored target;
            # record that it was deliberately withheld.
            excluded_session_target = stored_target
    if not resolved_features:
        raise ValueError(
            "Targetless execution requires at least one eligible feature "
            "after excluding the evaluation label and the stored session "
            "target column."
        )

    if estimator.task_type == "clustering":
        requested_clusters = parameters.get("n_clusters")
        if requested_clusters is not None and requested_clusters > len(frame):
            raise ValueError(
                "Estimator parameter 'n_clusters' cannot exceed the number of rows."
            )
        if estimator.id == "clustering.agglomerative":
            linkage = parameters.get("linkage", model_catalog.effective_estimator_parameters(estimator).get("linkage"))
            metric = parameters.get("metric", model_catalog.effective_estimator_parameters(estimator).get("metric"))
            distance_threshold = parameters.get("distance_threshold")
            if linkage == "ward" and metric != "euclidean":
                raise ValueError("Ward linkage requires the euclidean metric.")
            if distance_threshold is not None:
                if "n_clusters" not in parameters or parameters["n_clusters"] is not None:
                    raise ValueError(
                        "Agglomerative distance_threshold requires explicitly set n_clusters to null."
                    )
            elif parameters.get("n_clusters", model_catalog.effective_estimator_parameters(estimator).get("n_clusters")) is None:
                raise ValueError(
                    "Agglomerative n_clusters may be null only when distance_threshold is set."
                )

    if estimator.task_type == "anomaly_detection":
        if estimator.id == "anomaly_detection.local_outlier_factor":
            if parameters.get("n_neighbors", 20) >= len(frame):
                raise ValueError("LOF n_neighbors must be smaller than the fitted row count.")
            if (
                parameters.get("algorithm") in {"kd_tree", "ball_tree"}
                and parameters.get("metric") == "cosine"
            ):
                raise ValueError("LOF cosine distance requires algorithm='auto' or 'brute'.")
        if estimator.id == "anomaly_detection.isolation_forest":
            max_samples = parameters.get("max_samples", "auto")
            if isinstance(max_samples, int) and max_samples > len(frame):
                raise ValueError("Isolation Forest max_samples cannot exceed the fitted row count.")

    limits = _targetless_resource_limits()
    if len(frame) > limits.max_rows:
        raise ValueError(
            f"Dataset has {len(frame)} rows; targetless execution is limited to "
            f"{limits.max_rows} rows."
        )
    if estimator.max_training_rows is not None and len(frame) > estimator.max_training_rows:
        raise ValueError(
            f"Estimator '{estimator.id}' is limited to {estimator.max_training_rows:,} rows."
        )
    if estimator.id in {
        "clustering.dbscan",
        "clustering.agglomerative",
        "anomaly_detection.local_outlier_factor",
        "anomaly_detection.one_class_svm",
    }:
        pairwise_jobs = (
            min(int(parameters.get("n_jobs", 1)), settings.TARGETLESS_MAX_ESTIMATOR_JOBS)
            if estimator.id == "anomaly_detection.local_outlier_factor"
            else 1
        )
        pairwise_bytes = len(frame) * len(frame) * 8 * pairwise_jobs
        pairwise_budget = limits.max_memory_mb * 1024 * 1024 // 2
        if pairwise_bytes > pairwise_budget:
            work_name = (
                "anomaly neighborhood/kernel"
                if estimator.task_type == "anomaly_detection"
                else "pairwise"
            )
            raise ValueError(
                f"Estimator '{estimator.id}' may require about "
                f"{pairwise_bytes / (1024 * 1024):.1f} MiB for {work_name} work, "
                "above half of the configured targetless memory limit. Reduce rows "
                "or select a lower-memory clustering estimator."
            )
    if len(resolved_features) > limits.max_features:
        raise ValueError(
            f"Selected {len(resolved_features)} features; targetless execution is "
            f"limited to {limits.max_features} features."
        )

    memory_bytes = int(frame.index.memory_usage(deep=True)) + sum(
        int(frame[column].memory_usage(index=False, deep=True))
        for column in resolved_features
    )
    memory_limit_bytes = limits.max_memory_mb * 1024 * 1024
    if memory_bytes > memory_limit_bytes:
        memory_mb = memory_bytes / (1024 * 1024)
        raise ValueError(
            f"Selected targetless features use {memory_mb:.1f} MiB; the server limit is "
            f"{limits.max_memory_mb} MiB."
        )

    return TargetlessExecutionConfiguration(
        operation_kind=source_options.operation_kind,
        session_id=str(session_id),
        task_type=source_options.task_type,
        estimator_id=source_options.estimator_id,
        feature_columns=resolved_features,
        evaluation_target_column=evaluation_target,
        evaluation_anomaly_label_value=source_options.evaluation_anomaly_label_value,
        estimator_parameters=parameters,
        preprocessing=source_options.preprocessing,
        feature_selection=source_options.feature_selection,
        excluded_session_target_column=excluded_session_target,
        resource_limits=limits,
    )
