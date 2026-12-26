"""Feature-only preparation for future targetless model execution."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.pipeline import Pipeline

from app.config.settings import settings
from app.core import model_catalog
from app.core.data_profiler import is_date_like_series
from app.core.feature_selection import (
    MAX_SCORED_FEATURES,
    FeatureSelectionError,
    TargetlessFeatureSelector,
)
from app.core.preprocessing import (
    IntelligentPreprocessor,
    MAX_CARDINALITY,
    RARE_THRESHOLD,
    _looks_like_identifier,
    _numeric_from_training_values,
    normalize_preprocessing_config,
)
from app.schemas.execution_configuration import TargetlessExecutionConfiguration
from app.services.execution_configuration import (
    targetless_feature_frame,
    validate_targetless_execution_configuration,
)


@dataclass(frozen=True)
class TargetlessFeaturePreparationResult:
    """Fitted, row-aligned feature data and metadata for a targetless run."""

    resolved_input_columns: tuple[str, ...]
    output_feature_names: tuple[str, ...]
    matrix: Any
    fitted_pipeline: Pipeline
    input_row_count: int
    output_row_count: int
    input_feature_count: int
    output_feature_count: int
    representation: Literal["sparse", "dense"]
    source_row_scope: Literal["full_source", "loaded_sample", "provided_frame"]
    original_source_row_count: int | None
    source_row_id_kind: str
    source_row_mapping: tuple[Any, ...]
    dropped_features: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]
    resource_usage: dict[str, int | float]
    # Unified bounded feature-selection tracking (P6). Always populated by
    # prepare_targetless_features, including the not-configured state.
    feature_selection_tracking: dict[str, Any] = field(default_factory=dict)


class FeaturePreparationError(ValueError):
    """Feature-only preparation could not satisfy validation or resource limits."""


def _effective_limits(configuration: TargetlessExecutionConfiguration) -> tuple[int, int, int]:
    configured = configuration.resource_limits
    return (
        min(configured.max_rows, settings.TARGETLESS_MAX_ROWS, settings.MAX_ROWS_SAMPLE),
        min(configured.max_features, settings.TARGETLESS_MAX_FEATURES),
        min(configured.max_memory_mb, settings.TARGETLESS_MAX_MEMORY_MB),
    )


def _input_memory_bytes(frame: pd.DataFrame, columns: list[str]) -> int:
    return int(frame.index.memory_usage(deep=True)) + sum(
        int(frame[column].memory_usage(index=False, deep=True)) for column in columns
    )


def _source_row_metadata(
    frame: pd.DataFrame,
) -> tuple[Literal["full_source", "loaded_sample", "provided_frame"], str, tuple[Any, ...], list[str]]:
    attrs = frame.attrs
    metadata = attrs.get("loading_metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    ids = attrs.get("_source_row_ids")
    kind = attrs.get("_source_row_id_kind")
    scope = attrs.get("_source_row_scope")
    warnings: list[str] = []

    if isinstance(ids, (list, tuple)) and len(ids) == len(frame):
        row_ids = tuple(value.item() if isinstance(value, np.generic) else value for value in ids)
        try:
            unique_ids = len(set(row_ids)) == len(row_ids)
        except TypeError:
            unique_ids = False
        if not unique_ids:
            raise FeaturePreparationError("Source row identifiers must be unique and hashable.")
        sampled = bool(metadata.get("sampling_applied", False))
        if scope not in {"full_source", "loaded_sample"}:
            scope = "loaded_sample" if sampled else "full_source"
        return scope, str(kind or "source_row_position"), row_ids, warnings

    sampled = bool(metadata.get("sampling_applied", False))
    row_ids = tuple(range(len(frame)))
    if sampled:
        warnings.append(
            "Original source row identifiers are unavailable; the mapping identifies "
            "loaded-row positions only."
        )
        return "loaded_sample", "loaded_row_position", row_ids, warnings
    if metadata:
        return "full_source", "source_row_position", row_ids, warnings
    return "provided_frame", "input_row_position", row_ids, warnings


def _estimate_encoded_shape(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    max_categories: int,
    numeric_missing_indicator: bool,
    categorical_missing_indicator: bool,
) -> tuple[int, int, int, int]:
    """Return estimated output width, numeric dims, categorical sources, and nnz/row."""
    output_width = 0
    numeric_dimensions = 0
    categorical_sources = 0
    for column in columns:
        series = frame[column]
        if is_date_like_series(series):
            width = 4
            numeric_dimensions += width
        elif (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_bool_dtype(series.dtype)
            and not _looks_like_identifier(column)
        ) or _numeric_from_training_values(series, column):
            width = 1
            numeric_dimensions += width
        else:
            categorical_sources += 1
            unique_count = int(series.nunique(dropna=True))
            width = max(1, min(max_categories, unique_count))
        output_width += width

    numeric_indicators = numeric_dimensions if numeric_missing_indicator else 0
    categorical_indicators = categorical_sources if categorical_missing_indicator else 0
    output_width += numeric_indicators + categorical_indicators
    # Every numeric output may be non-zero; each one-hot source contributes at
    # most one non-zero per row, plus its optional missingness indicator.
    upper_bound_nnz_per_row = (
        numeric_dimensions + numeric_indicators
        + categorical_sources + categorical_indicators
    )
    return (
        output_width,
        numeric_dimensions,
        categorical_sources,
        upper_bound_nnz_per_row,
    )


def _sparse_bytes_upper_bound(rows: int, nonzeros_per_row: int) -> int:
    nonzeros = int(rows) * int(nonzeros_per_row)
    # Use 64-bit upper estimates for data, indices, and row pointers.
    return nonzeros * 16 + (int(rows) + 1) * 8


def _matrix_memory_bytes(matrix: Any) -> int:
    if sparse.issparse(matrix):
        csr = matrix.tocsr(copy=False)
        return int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)
    return int(np.asarray(matrix).nbytes)


def _preprocessor_for(
    columns: list[str],
    normalized: dict[str, Any],
    estimator: model_catalog.EstimatorSpec,
) -> IntelligentPreprocessor:
    scaling = normalized.get("scaling", "automatic")
    if (
        estimator.id == "dimensionality_reduction.nmf"
        and normalized.get("nonnegative_transform") != "minmax"
    ):
        raise FeaturePreparationError(
            "NMF requires preprocessing.nonnegative_transform='minmax' to be selected explicitly."
        )
    if estimator.requires_scaling and scaling == "none":
        raise FeaturePreparationError(
            f"Estimator '{estimator.id}' requires scaling; choose automatic or standard scaling."
        )
    if estimator.requires_nonnegative_input and scaling in {"none", "standard"}:
        raise FeaturePreparationError(
            f"Estimator '{estimator.id}' requires nonnegative input; choose automatic scaling."
        )

    scale_numeric = scaling == "standard" or (
        scaling == "automatic" and estimator.requires_scaling
    )
    return IntelligentPreprocessor(
        columns,
        max_categories=normalized.get("max_categories", MAX_CARDINALITY),
        rare_threshold=normalized.get("rare_threshold", RARE_THRESHOLD),
        scale_numeric=scale_numeric,
        numeric_imputation=normalized.get("numeric_imputation", "median"),
        numeric_fill_value=normalized.get("numeric_fill_value", 0.0),
        numeric_missing_indicator=normalized.get("numeric_missing_indicator", False),
        categorical_imputation=normalized.get("categorical_imputation", "most_frequent"),
        categorical_fill_value=normalized.get("categorical_fill_value", "__MISSING__"),
        categorical_missing_indicator=normalized.get("categorical_missing_indicator", False),
        scaling=scaling,
        categorical_unknown_handling=normalized.get(
            "categorical_unknown_handling", "infrequent_if_exist"
        ),
        requires_nonnegative_input=estimator.requires_nonnegative_input,
    )


def _supports_sparse_configuration(
    estimator: model_catalog.EstimatorSpec,
    configuration: TargetlessExecutionConfiguration,
) -> bool:
    if not estimator.supports_sparse_input:
        return False
    if estimator.id == "anomaly_detection.local_outlier_factor":
        metric = configuration.estimator_parameters.get("metric", "minkowski")
        algorithm = configuration.estimator_parameters.get("algorithm", "auto")
        return metric != "chebyshev" and algorithm not in {"kd_tree", "ball_tree"}
    return True


def _feature_drops(preprocessor: IntelligentPreprocessor) -> list[dict[str, Any]]:
    dropped = [
        {"name": str(column), "reason": "constant input feature"}
        for column in preprocessor.removed_constant_columns_
    ]
    dropped.extend(
        {
            "name": str(item["column"]),
            "reason": "duplicate input feature",
            "duplicate_of": str(item["duplicate_of"]),
        }
        for item in preprocessor.removed_duplicate_columns_
    )
    return dropped


TRACKING_PREVIEW_LIMIT = 100


def _original_feature_for(
    transformed_name: str,
    columns: list[str],
    preprocessor: IntelligentPreprocessor,
) -> str | None:
    """Map a prepared feature name back to its original dataset column."""
    name = str(transformed_name)
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    recorded = getattr(preprocessor, "expanded_feature_sources_", None)
    if isinstance(recorded, dict) and name in recorded:
        return str(recorded[name])
    if name in columns:
        return name
    # Date expansion names encode the kept-column position.
    marker = "__automl_date_"
    if marker in name:
        tail = name.split(marker, 1)[1]
        index_text = tail.split("_", 1)[0]
        kept = list(getattr(preprocessor, "kept_columns_", []) or [])
        if index_text.isdigit() and int(index_text) < len(kept):
            return str(kept[int(index_text)])
        return None
    if name in columns:
        return name
    # One-hot dimensions and missing indicators append "_<suffix>" to the
    # source column; the longest matching source column wins.
    matches = [column for column in columns if name.startswith(f"{column}_")]
    if matches:
        return max(matches, key=len)
    return None


def _feature_selection_warnings(
    canonical: TargetlessExecutionConfiguration,
    preprocessor: IntelligentPreprocessor,
) -> list[str]:
    """Scaling/one-hot semantics the user must know about (P6)."""
    config = canonical.feature_selection
    if config is None:
        return []
    warnings: list[str] = []
    scaled = bool(getattr(preprocessor, "effective_scale_numeric_", False))
    nonnegative = bool(getattr(preprocessor, "effective_nonnegative_numeric_", False))
    if config.method == "variance_filter":
        if scaled or nonnegative:
            warnings.append(
                "Feature selection: the variance threshold applies to "
                "variances after numeric scaling, not to raw dataset units."
            )
        else:
            warnings.append(
                "Feature selection: numeric features are not scaled, so the "
                "variance threshold is in raw dataset units and is "
                "scale-sensitive across columns."
            )
    else:
        warnings.append(
            "Feature selection: the correlation threshold is scale-invariant, "
            "but correlated features are ranked by prepared variance, which "
            "depends on the task's scaling."
        )
    if getattr(preprocessor, "categorical_features_", None):
        warnings.append(
            "Feature selection operates on one-hot dimensions: individual "
            "categories (including rare ones) can be dropped independently "
            "of their source column."
        )
    return warnings


def _bounded_preview(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    preview = items[:TRACKING_PREVIEW_LIMIT]
    return preview, len(items) - len(preview)


def _feature_selection_tracking(
    *,
    canonical: TargetlessExecutionConfiguration,
    columns: list[str],
    preprocessor: IntelligentPreprocessor,
    transformed_names: list[str],
    selector: TargetlessFeatureSelector | None,
    fallback_reason: str | None,
    preprocessing_dropped: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the unified bounded FS tracking record for every targetless task."""
    config = canonical.feature_selection
    excluded_target = canonical.excluded_session_target_column
    tracking: dict[str, Any] = {
        "schema_version": 1,
        "task_type": canonical.task_type,
        "status": "not_configured",
        "config": config.model_dump(mode="json") if config is not None else None,
        "effective_config": None,
        "fallback": None,
        "excluded_session_target": (
            {
                "column": excluded_target,
                "reason": (
                    "Stored session target column automatically excluded "
                    "from targetless fitting to prevent label leakage."
                ),
            }
            if excluded_target is not None
            else None
        ),
        "input_feature_count": len(columns),
        "transformed_feature_count": len(transformed_names),
        "selected_count": len(transformed_names),
        "dropped_count": 0,
        "score_kind": None,
        "selected": [],
        "selected_truncated_count": 0,
        "dropped": [],
        "dropped_truncated_count": 0,
        "original_feature_mapping": [],
        "original_feature_mapping_total_count": len(transformed_names),
        "original_feature_mapping_truncated_count": 0,
        "preprocessing_dropped_count": len(preprocessing_dropped),
        "warnings": _feature_selection_warnings(canonical, preprocessor),
    }
    mapping = [
        {
            "transformed_feature": name,
            "original_feature": _original_feature_for(name, columns, preprocessor),
        }
        for name in transformed_names
    ]
    preview, truncated = _bounded_preview(mapping)
    tracking["original_feature_mapping"] = preview
    tracking["original_feature_mapping_truncated_count"] = truncated
    if config is None:
        return tracking
    if fallback_reason is not None:
        tracking["status"] = "fallback_baseline"
        tracking["fallback"] = {
            "applied": True,
            "policy": "baseline_without_feature_selection",
            "reason": fallback_reason,
        }
        return tracking
    assert selector is not None
    tracking["status"] = "applied"
    tracking["effective_config"] = config.model_dump(mode="json")
    tracking["score_kind"] = getattr(selector, "score_kind_", "variance")
    scores = getattr(selector, "scores_", None)
    selected: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for index, name in enumerate(transformed_names):
        entry = {
            "name": name,
            "original_feature": _original_feature_for(name, columns, preprocessor),
            "score": (
                float(scores[index])
                if scores is not None and index < len(scores)
                else None
            ),
        }
        if bool(selector.support_[index]):
            selected.append({**entry, "reason": "Retained by targetless feature selection."})
        else:
            dropped.append(
                {
                    **entry,
                    "reason": str(
                        selector.excluded_reasons_.get(
                            index, "Excluded by targetless feature selection."
                        )
                    ),
                }
            )
    tracking["selected_count"] = len(selected)
    tracking["dropped_count"] = len(dropped)
    tracking["selected"], tracking["selected_truncated_count"] = _bounded_preview(selected)
    tracking["dropped"], tracking["dropped_truncated_count"] = _bounded_preview(dropped)
    return tracking


def prepare_targetless_features(
    frame: pd.DataFrame,
    configuration: TargetlessExecutionConfiguration,
    *,
    defer_dense_conversion: bool = False,
    stored_target_column: str | None = None,
) -> TargetlessFeaturePreparationResult:
    """Fit a feature-only transformer while retaining exact row alignment.

    This path never calls ``prepare_xy_for_training`` and does not accept a
    target argument. The optional evaluation target is never selected from the
    source frame, fitted, or passed through feature selection.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Targetless preparation requires a pandas DataFrame.")
    if not isinstance(configuration, TargetlessExecutionConfiguration):
        raise TypeError("configuration must be a TargetlessExecutionConfiguration.")
    if len(frame) == 0:
        raise FeaturePreparationError("Targetless preparation requires at least one row.")

    try:
        canonical = validate_targetless_execution_configuration(
            configuration.session_id,
            configuration,
            frame,
            stored_target_column=stored_target_column,
        )
        estimator = model_catalog.get_estimator_spec(
            canonical.estimator_id, task_type=canonical.task_type
        )
    except (TypeError, ValueError) as exc:
        raise FeaturePreparationError(str(exc)) from exc

    # A canonical caller may request a tighter budget than the server ceiling.
    if any(
        value > getattr(canonical.resource_limits, name)
        for name, value in configuration.resource_limits.model_dump().items()
    ):
        raise FeaturePreparationError("Targetless resource limits exceed the server limits.")
    canonical = canonical.model_copy(update={"resource_limits": configuration.resource_limits})

    if not estimator.supports_sparse_input and not estimator.supports_dense_input:
        raise FeaturePreparationError(
            f"Estimator '{estimator.id}' declares no supported matrix representation."
        )

    row_limit, feature_limit, memory_limit_mb = _effective_limits(canonical)
    if len(frame) > row_limit:
        raise FeaturePreparationError(
            f"Targetless preparation received {len(frame)} rows; the server limit is {row_limit}."
        )
    columns = list(canonical.feature_columns)
    if len(columns) > feature_limit:
        raise FeaturePreparationError(
            f"Targetless preparation received {len(columns)} features; "
            f"the server limit is {feature_limit}."
        )
    input_bytes = _input_memory_bytes(frame, columns)
    max_memory_bytes = memory_limit_mb * 1024 * 1024
    if input_bytes > max_memory_bytes:
        raise FeaturePreparationError(
            f"Selected input features use {input_bytes / (1024 ** 2):.1f} MiB; "
            f"the server limit is {memory_limit_mb} MiB."
        )
    row_mapping_estimate_bytes = len(frame) * 16
    base_working_set_bytes = 3 * input_bytes + row_mapping_estimate_bytes
    if base_working_set_bytes > max_memory_bytes:
        raise FeaturePreparationError(
            "Estimated input and row-mapping memory is "
            f"{base_working_set_bytes / (1024 ** 2):.1f} MiB; "
            f"the server limit is {memory_limit_mb} MiB."
        )

    row_scope, row_id_kind, row_mapping, row_warnings = _source_row_metadata(frame)
    try:
        normalized = normalize_preprocessing_config(canonical.preprocessing)
    except (TypeError, ValueError) as exc:
        raise FeaturePreparationError(f"Invalid targetless preprocessing configuration: {exc}") from exc

    max_categories = int(normalized.get("max_categories", MAX_CARDINALITY))
    estimated_width, numeric_dimensions, categorical_sources, nnz_per_row = (
        _estimate_encoded_shape(
            frame,
            columns,
            max_categories=max_categories,
            numeric_missing_indicator=bool(normalized.get("numeric_missing_indicator", False)),
            categorical_missing_indicator=bool(
                normalized.get("categorical_missing_indicator", False)
            ),
        )
    )
    dense_estimate_bytes = len(frame) * estimated_width * np.dtype(np.float64).itemsize
    sparse_estimate_bytes = _sparse_bytes_upper_bound(len(frame), nnz_per_row)
    categorical_possible = categorical_sources > 0
    sparse_supported_for_configuration = _supports_sparse_configuration(
        estimator, canonical
    )
    dense_required_for_estimate = (
        not sparse_supported_for_configuration or not categorical_possible
    )
    if dense_required_for_estimate and dense_estimate_bytes > max_memory_bytes:
        raise FeaturePreparationError(
            "Estimated dense preprocessing output is "
            f"{dense_estimate_bytes / (1024 ** 2):.1f} MiB; the server limit is "
            f"{memory_limit_mb} MiB. Reduce rows/features or use a sparse-compatible estimator."
        )
    if (
        not sparse_supported_for_configuration
        and estimator.max_dense_features is not None
        and estimated_width > estimator.max_dense_features
        # A configured selector may legitimately reduce the width below the
        # cap; the exact post-selection checks below still enforce it, and
        # an unsafe baseline fallback is rejected explicitly (P6).
        and canonical.feature_selection is None
    ):
        raise FeaturePreparationError(
            f"Estimator '{estimator.id}' supports at most "
            f"{estimator.max_dense_features} dense features."
        )
    if categorical_possible and sparse_supported_for_configuration and sparse_estimate_bytes > max_memory_bytes:
        raise FeaturePreparationError(
            "Estimated sparse preprocessing output is "
            f"{sparse_estimate_bytes / (1024 ** 2):.1f} MiB; the server limit is "
            f"{memory_limit_mb} MiB. Reduce rows/features or category expansion."
        )
    estimated_matrix_bytes = (
        dense_estimate_bytes if dense_required_for_estimate else sparse_estimate_bytes
    )
    estimated_working_set_bytes = base_working_set_bytes + estimated_matrix_bytes
    if estimated_working_set_bytes > max_memory_bytes:
        raise FeaturePreparationError(
            "Estimated preprocessing working set is "
            f"{estimated_working_set_bytes / (1024 ** 2):.1f} MiB; "
            f"the server limit is {memory_limit_mb} MiB."
        )

    X = targetless_feature_frame(frame, canonical)
    if list(X.columns) != columns:
        raise FeaturePreparationError(
            "Resolved targetless feature ordering changed during selection."
        )
    preprocessor = _preprocessor_for(columns, normalized, estimator)
    # Fit preprocessing first so the selector can be pre-validated against
    # the exact transformed width before any estimator fitting (P6).
    baseline_matrix = preprocessor.fit_transform(X)
    if len(getattr(baseline_matrix, "shape", ())) != 2:
        raise FeaturePreparationError("Preprocessing did not produce a two-dimensional matrix.")
    transformed_width = int(baseline_matrix.shape[1])
    selector: TargetlessFeatureSelector | None = None
    fallback_reason: str | None = None
    matrix = baseline_matrix
    if canonical.feature_selection is not None:
        selector_config = canonical.feature_selection
        if selector_config.min_features > transformed_width:
            # Even the baseline cannot satisfy the requested floor; reject
            # explicitly before execution instead of silently weakening it.
            raise FeaturePreparationError(
                "Targetless feature selection requires min_features="
                f"{selector_config.min_features}, but preprocessing produced "
                f"only {transformed_width} feature(s). Lower min_features or "
                "select more input columns."
            )
        if (
            selector_config.method == "correlation_filter"
            and transformed_width > MAX_SCORED_FEATURES
        ):
            fallback_reason = (
                "correlation_filter is limited to "
                f"{MAX_SCORED_FEATURES} transformed features; preprocessing "
                f"produced {transformed_width}."
            )
        else:
            candidate = TargetlessFeatureSelector(
                method=selector_config.method,
                threshold=float(selector_config.threshold),
                top_k=selector_config.top_k,
                min_features=selector_config.min_features,
            )
            try:
                matrix = candidate.fit_transform(baseline_matrix)
                selector = candidate
            except FeatureSelectionError as exc:
                # Selector retained too few features (or none). Fall back to
                # the recorded baseline below instead of failing the run.
                fallback_reason = str(exc)
                matrix = baseline_matrix
        if fallback_reason is not None:
            # The baseline is only a safe fallback when the estimator can
            # actually consume the full prepared width.
            if (
                not sparse_supported_for_configuration
                and estimator.max_dense_features is not None
                and transformed_width > estimator.max_dense_features
            ):
                raise FeaturePreparationError(
                    "Targetless feature selection could not be applied "
                    f"({fallback_reason}) and the baseline fallback is "
                    f"unsafe: estimator '{estimator.id}' supports at most "
                    f"{estimator.max_dense_features} dense features, but "
                    f"preprocessing produced {transformed_width}. Adjust "
                    "the feature-selection settings or select fewer columns."
                )
            selector = None
    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
    if selector is not None:
        steps.append(("feature_selection", selector))
    pipeline = Pipeline(steps)
    if len(getattr(matrix, "shape", ())) != 2:
        raise FeaturePreparationError("Preprocessing did not produce a two-dimensional matrix.")
    if int(matrix.shape[0]) != len(frame):
        raise FeaturePreparationError(
            "Preprocessing changed the row count; source row alignment cannot be guaranteed."
        )
    output_values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(output_values).all():
        raise FeaturePreparationError(
            "Preprocessing produced non-finite values after imputation and scaling."
        )

    transformed_names = np.asarray(preprocessor.get_feature_names_out(), dtype=object)
    if selector is not None:
        output_names = selector.get_feature_names_out(transformed_names)
    else:
        output_names = transformed_names

    preprocessing_dropped = _feature_drops(preprocessor)
    dropped = list(preprocessing_dropped)
    if selector is not None:
        for index, reason in selector.excluded_reasons_.items():
            if index < len(transformed_names):
                dropped.append({
                    "name": str(transformed_names[index]),
                    "reason": str(reason),
                })

    tracking = _feature_selection_tracking(
        canonical=canonical,
        columns=columns,
        preprocessor=preprocessor,
        transformed_names=[str(name) for name in transformed_names],
        selector=selector,
        fallback_reason=fallback_reason,
        preprocessing_dropped=preprocessing_dropped,
    )

    warnings = list(row_warnings)
    if canonical.excluded_session_target_column is not None:
        warnings.append(
            "Stored session target column "
            f"'{canonical.excluded_session_target_column}' was automatically "
            "excluded from targetless fitting to prevent label leakage."
        )
    if fallback_reason is not None:
        warnings.append(
            "Feature selection fallback: the requested selector could not "
            f"be applied ({fallback_reason}) The run continued with the "
            "baseline prepared features and no feature selection."
        )
    warnings.extend(tracking["warnings"])
    if row_scope == "loaded_sample":
        loading_metadata = frame.attrs.get("loading_metadata", {})
        original_count = int(loading_metadata.get("original_row_count", len(frame)))
        warnings.append(
            f"Preparation covers the loaded sample ({len(frame)} of {original_count} source rows), "
            "not necessarily the full source dataset."
        )
    if preprocessor.near_constant_columns_:
        warnings.append("Near-constant input features were retained.")
    for operation in preprocessor.operations_:
        if operation.get("type") == "high_cardinality_handling":
            warnings.append(
                "High-cardinality categorical features were capped and rare values grouped."
            )

    if sparse.issparse(matrix):
        matrix = matrix.tocsr()
        representation: Literal["sparse", "dense"] = "sparse"
        if not sparse_supported_for_configuration:
            dense_bytes = int(matrix.shape[0]) * int(matrix.shape[1]) * 8
            if dense_bytes > max_memory_bytes:
                raise FeaturePreparationError(
                    f"Required dense conversion is {dense_bytes / (1024 ** 2):.1f} MiB; "
                    f"the server limit is {memory_limit_mb} MiB."
                )
            if (
                estimator.max_dense_features is not None
                and matrix.shape[1] > estimator.max_dense_features
            ):
                raise FeaturePreparationError(
                    f"Estimator '{estimator.id}' supports at most "
                    f"{estimator.max_dense_features} dense features."
                )
            if not defer_dense_conversion:
                matrix = matrix.toarray()
                representation = "dense"
    else:
        matrix = np.asarray(matrix)
        representation = "dense"
        if not estimator.supports_dense_input:
            if not estimator.supports_sparse_input:
                raise FeaturePreparationError(
                    f"Estimator '{estimator.id}' cannot accept dense or sparse input."
                )
            nonzeros = int(np.count_nonzero(matrix))
            sparse_conversion_bytes = nonzeros * 16 + (int(matrix.shape[0]) + 1) * 8
            if sparse_conversion_bytes > max_memory_bytes:
                raise FeaturePreparationError(
                    "Required sparse conversion is "
                    f"{sparse_conversion_bytes / (1024 ** 2):.1f} MiB; "
                    f"the server limit is {memory_limit_mb} MiB."
                )
            matrix = sparse.csr_matrix(matrix)
            representation = "sparse"

    output_bytes = _matrix_memory_bytes(matrix)
    if output_bytes > max_memory_bytes:
        raise FeaturePreparationError(
            f"Prepared matrix uses {output_bytes / (1024 ** 2):.1f} MiB; "
            f"the server limit is {memory_limit_mb} MiB."
        )
    actual_working_set_estimate = base_working_set_bytes + output_bytes
    if actual_working_set_estimate > max_memory_bytes:
        raise FeaturePreparationError(
            "Prepared feature working set is "
            f"{actual_working_set_estimate / (1024 ** 2):.1f} MiB; "
            f"the server limit is {memory_limit_mb} MiB."
        )
    if representation == "dense" and estimator.max_dense_features is not None:
        if matrix.shape[1] > estimator.max_dense_features:
            raise FeaturePreparationError(
                f"Estimator '{estimator.id}' supports at most "
                f"{estimator.max_dense_features} dense features."
            )
    if len(output_names) != int(matrix.shape[1]):
        raise FeaturePreparationError("Prepared feature names do not match the output matrix.")

    return TargetlessFeaturePreparationResult(
        resolved_input_columns=tuple(columns),
        output_feature_names=tuple(str(name) for name in output_names),
        matrix=matrix,
        fitted_pipeline=pipeline,
        input_row_count=int(len(frame)),
        output_row_count=int(matrix.shape[0]),
        input_feature_count=len(columns),
        output_feature_count=int(matrix.shape[1]),
        representation=representation,
        source_row_scope=row_scope,
        original_source_row_count=(
            int(frame.attrs["loading_metadata"]["original_row_count"])
            if isinstance(frame.attrs.get("loading_metadata"), dict)
            and frame.attrs["loading_metadata"].get("original_row_count") is not None
            else None
        ),
        source_row_id_kind=row_id_kind,
        source_row_mapping=row_mapping,
        dropped_features=tuple(dropped),
        warnings=tuple(warnings),
        feature_selection_tracking=tracking,
        resource_usage={
            "input_memory_bytes": input_bytes,
            "estimated_dense_output_bytes": int(dense_estimate_bytes),
            "estimated_sparse_output_bytes": int(sparse_estimate_bytes),
            "estimated_row_mapping_bytes": int(row_mapping_estimate_bytes),
            "estimated_working_set_bytes": int(estimated_working_set_bytes),
            "output_memory_bytes": output_bytes,
            "actual_working_set_estimate_bytes": int(actual_working_set_estimate),
            "memory_limit_bytes": int(max_memory_bytes),
        },
    )

