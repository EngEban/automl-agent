"""Deterministic, side-effect-free Feature Selection policy decisions."""
from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pydantic import ValidationError
from scipy import sparse

from app.core import preprocessing as preprocessing_module
from app.core.feature_selection import MAX_SCORED_FEATURES
from app.core.model_catalog import get_estimator_spec
from app.schemas.feature_selection import FeatureSelectionConfig


POLICY_VERSION = "1"
SHADOW_POLICY_SOURCE = "simple_agent_shadow_policy"
_EXTRA_TREES_PROPOSED_ESTIMATORS = 50


@dataclass(frozen=True)
class ResolvedFeatureSelectionConfig:
    """Resolved policy proposal, deliberately distinct from a public request.

    ``applied`` describes this proposal only: the resolver never applies a
    selector, so it always resolves with ``applied=False``. An execution layer
    that actually runs the proposal may set ``applied=True`` on the persisted
    copy of ``to_dict()`` once a selector has really been fitted; shadow
    records keep ``applied=False`` because nothing was applied. Actual fallback
    attempts are recorded by the execution layer (``attempts`` in the
    execution record), not on this proposal, and there is no benchmark
    reference until a benchmark exists, so neither is modelled here.
    """

    config: FeatureSelectionConfig | None
    source: str
    policy_rule_id: str | None
    policy_inputs: dict[str, Any]
    policy_version: str
    applied: bool
    fallback_plan: tuple[str, ...] = ()
    decision_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": (
                self.config.model_dump(mode="json", exclude_none=True)
                if self.config is not None
                else None
            ),
            "source": self.source,
            "policy_rule_id": self.policy_rule_id,
            "policy_inputs": dict(self.policy_inputs),
            "policy_version": self.policy_version,
            "applied": bool(self.applied),
            "fallback_plan": list(self.fallback_plan),
            "decision_reason": self.decision_reason,
        }


def estimate_transformed_width(
    X_train_raw: pd.DataFrame,
    preprocessing_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate fitted preprocessor width without fitting a transformer.

    The result is a conservative estimate, not a measured shape. It mirrors the
    current `IntelligentPreprocessor`: exact constant/duplicate removal on the
    supplied training partition, four date parts, and a per-categorical-column
    OneHotEncoder cap. It may overestimate because rare-category grouping and
    imputation choices can reduce the observed output width.
    """
    if not isinstance(X_train_raw, pd.DataFrame):
        return {
            "raw_feature_count": int(getattr(X_train_raw, "shape", (0, 0))[1]),
            "estimated_transformed_width": int(getattr(X_train_raw, "shape", (0, 0))[1]),
            "constant_columns_removed": 0,
            "duplicate_columns_removed": 0,
            "numeric_features_estimated": 0,
            "categorical_features_estimated": 0,
            "date_columns_estimated": 0,
            "assumptions": ["Input was not a DataFrame; raw width is used conservatively."],
            "uncertainties": ["Column type and preprocessing behavior could not be classified."],
        }

    try:
        normalized = preprocessing_module.normalize_preprocessing_config(
            dict(preprocessing_config or {})
        )
    except (TypeError, ValueError, ValidationError) as exc:
        normalized = {}
        preprocessing_uncertainty = f"Invalid preprocessing override was ignored for estimation ({type(exc).__name__})."
    else:
        preprocessing_uncertainty = None

    max_categories = int(normalized.get("max_categories", preprocessing_module.MAX_CARDINALITY))
    numeric_indicator = bool(normalized.get("numeric_missing_indicator", False))
    categorical_indicator = bool(normalized.get("categorical_missing_indicator", False))
    categorical_imputation = normalized.get("categorical_imputation", "most_frequent")
    categorical_fill_value = normalized.get("categorical_fill_value", "__MISSING__")

    retained: list[tuple[Any, pd.Series]] = []
    duplicate_candidates: dict[tuple[str, str], list[pd.Series]] = {}
    constant_count = 0
    duplicate_count = 0
    uncertainty: list[str] = []
    if preprocessing_uncertainty:
        uncertainty.append(preprocessing_uncertainty)

    for index, column_name in enumerate(X_train_raw.columns):
        values = X_train_raw.iloc[:, index]
        try:
            if int(values.nunique(dropna=False)) <= 1:
                constant_count += 1
                continue
            duplicate_key = _duplicate_candidate_key(values)
            candidates = duplicate_candidates.get(duplicate_key, [])
            if any(values.equals(prior_values) for prior_values in candidates):
                duplicate_count += 1
                continue
        except (TypeError, ValueError):
            uncertainty.append(f"Column {index} could not be checked for constant/duplicate removal.")
            duplicate_key = None
        retained.append((column_name, values))
        if duplicate_key is not None:
            duplicate_candidates.setdefault(duplicate_key, []).append(values)

    width = 0
    numeric_count = 0
    categorical_count = 0
    date_count = 0
    numeric_indicator_count = 0
    categorical_indicator_count = 0
    date_parts = len(preprocessing_module._DATE_PARTS)

    for index, (column_name, values) in enumerate(retained):
        try:
            is_date = preprocessing_module.is_date_like_series(values)
            is_bool = pd.api.types.is_bool_dtype(values.dtype)
            is_numeric_identifier = (
                pd.api.types.is_numeric_dtype(values.dtype)
                and not is_bool
                and preprocessing_module._looks_like_identifier(column_name)
            )
            numeric_string = preprocessing_module._numeric_from_training_values(
                values, column_name
            )
            is_native_numeric = (
                pd.api.types.is_numeric_dtype(values.dtype) and not is_bool
            )
        except (TypeError, ValueError, OverflowError):
            is_date = False
            is_bool = False
            is_numeric_identifier = False
            numeric_string = False
            is_native_numeric = False
            uncertainty.append(f"Column {index} type could not be classified; categorical cap used.")

        if is_date:
            date_count += 1
            width += date_parts
            if numeric_indicator and _date_has_missing(values):
                width += date_parts
                numeric_indicator_count += date_parts
            continue

        is_numeric = (is_native_numeric or numeric_string) and not is_numeric_identifier
        if is_numeric:
            numeric_count += 1
            width += 1
            if numeric_indicator and _numeric_has_missing(values, numeric_string=numeric_string):
                width += 1
                numeric_indicator_count += 1
            continue

        categorical_count += 1
        category_count = int(values.nunique(dropna=True))
        if values.isna().any() and categorical_imputation == "constant":
            try:
                if str(categorical_fill_value) not in {str(value) for value in values.dropna().unique()}:
                    category_count += 1
            except (TypeError, ValueError):
                category_count += 1
                uncertainty.append(f"Column {index} category fill cardinality is uncertain.")
        width += min(max_categories, max(1, category_count))
        if categorical_indicator and values.isna().any():
            width += min(max_categories, 2)
            categorical_indicator_count += 1

    if len({str(name) for name, _ in retained}) != len(retained):
        uncertainty.append("Distinct source column labels stringify identically in preprocessing.")
        width = max(width, len(retained))

    assumptions = [
        "Constant and exact duplicate removal is estimated from this outer training partition only.",
        f"Each recognized date column expands to {date_parts} numeric parts.",
        f"Each categorical or identifier column is capped at {max_categories} one-hot outputs.",
        "Rare-category grouping can reduce categorical width; the estimate does not fit an encoder.",
        "The estimate is an upper bound for supported columns, not an exact transformed shape.",
    ]
    return {
        "raw_feature_count": int(X_train_raw.shape[1]),
        "estimated_transformed_width": int(width),
        "constant_columns_removed": int(constant_count),
        "duplicate_columns_removed": int(duplicate_count),
        "numeric_features_estimated": int(numeric_count),
        "categorical_features_estimated": int(categorical_count),
        "date_columns_estimated": int(date_count),
        "numeric_missing_indicators_estimated": int(numeric_indicator_count),
        "categorical_missing_indicator_columns_estimated": int(categorical_indicator_count),
        "max_categories": max_categories,
        "rare_threshold": float(normalized.get("rare_threshold", preprocessing_module.RARE_THRESHOLD)),
        "assumptions": assumptions,
        "uncertainties": uncertainty,
    }


def resolve_feature_selection(
    request: Mapping[str, Any] | None,
    *,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    task_type: str,
    settings: Any,
    preprocessing_config: Mapping[str, Any] | None = None,
) -> ResolvedFeatureSelectionConfig:
    """Resolve the versioned P0 policy using training-partition inputs only.

    This function performs no I/O and does not instantiate or fit a model or
    preprocessing transformer. `request` carries already-resolved controls such
    as CV folds; it does not introduce a public automatic-selection contract.
    """
    request_values = dict(request or {})
    width_estimate = estimate_transformed_width(X_train_raw, preprocessing_config)
    raw_width = int(width_estimate["raw_feature_count"])
    transformed_width = int(width_estimate["estimated_transformed_width"])
    shape = getattr(X_train_raw, "shape", None)
    rows = int(shape[0]) if shape is not None else int(len(X_train_raw))
    cv_folds = _bounded_int(request_values.get("cv_folds", 3), default=3, low=2, high=5)
    minority_ratio = _minority_class_ratio(y_train) if task_type == "classification" else None
    dense_limit_mb = float(getattr(settings, "MAX_DENSE_CONVERSION_MB", 512))
    dense_estimate_bytes = rows * transformed_width * np.dtype(np.float64).itemsize
    dense_estimate_mb = dense_estimate_bytes / (1024 * 1024)
    dense_safe = dense_estimate_mb <= dense_limit_mb
    extra_trees = _extra_trees_budget_estimate(rows, transformed_width, cv_folds, settings)
    # CR18: top_k is bounded by training rows as well as width, so a
    # 40-row/200-feature dataset is not told to keep 50 features.
    top_k_row_cap = max(10, min(50, rows // 2))

    inputs: dict[str, Any] = {
        "training_rows": rows,
        "raw_feature_count": raw_width,
        "transformed_width_estimate": width_estimate,
        "task_type": task_type,
        "minority_class_ratio": minority_ratio,
        "input_matrix_kind": (
            "raw_dataframe"
            if isinstance(X_train_raw, pd.DataFrame)
            else "sparse_matrix"
            if sparse.issparse(X_train_raw)
            else "dense_array"
        ),
        "preprocessing_output_kind": "potentially_sparse_one_hot",
        "estimated_dense_matrix_bytes_for_mutual_information": int(dense_estimate_bytes),
        "estimated_dense_matrix_mb_for_mutual_information": round(dense_estimate_mb, 6),
        "dense_conversion_limit_mb": dense_limit_mb,
        "mutual_information_dense_safe": bool(dense_safe),
        "scored_method_feature_limit": MAX_SCORED_FEATURES,
        "scored_method_width_within_limit": transformed_width <= MAX_SCORED_FEATURES,
        "cv_folds_for_resource_estimate": cv_folds,
        "extra_trees_budget": extra_trees,
        "top_k_row_cap": top_k_row_cap,
    }
    inputs.update({
        key: value
        for key, value in request_values.items()
        if key not in inputs and _is_json_scalar_or_list(value)
    })

    if task_type not in {"classification", "regression"}:
        return _resolved(None, inputs, rule_id="unsupported_task", reason="Task type is unresolved or unsupported.")
    if raw_width <= 1 or transformed_width <= 1:
        return _resolved(None, inputs, rule_id="R0", reason="There is at most one usable feature.")
    if transformed_width <= 25:
        return _resolved(None, inputs, rule_id="R1", reason="Estimated transformed width is at most 25.")

    # R2 takes precedence over R3. Extra Trees is proposed only when the actual
    # selector width and current catalog resource ceilings are satisfied.
    if (
        task_type == "classification"
        and minority_ratio is not None
        and minority_ratio < 0.10
        and transformed_width > 100
        and bool(extra_trees["within_budget"])
    ):
        return _resolved(
            _validated_config({"method": "extra_trees", "top_k": top_k_row_cap, "n_estimators": 50}),
            inputs,
            rule_id="R2",
            fallback=("extra_trees", "univariate_test", "variance_filter", "baseline"),
            reason="Rare-class classification with a high-width dataset and an in-budget Extra Trees selector.",
        )

    if transformed_width > MAX_SCORED_FEATURES:
        return _resolved(
            None,
            inputs,
            rule_id="R3_width_limit",
            fallback=("baseline",),
            reason=(
                f"Estimated width exceeds the current {MAX_SCORED_FEATURES}-feature limit "
                "for scored selectors; no invalid selector is proposed."
            ),
        )

    if transformed_width > 150:
        if dense_safe:
            config = _validated_config({"method": "mutual_information", "top_k": top_k_row_cap})
            reason = "Mutual Information is the R3 proposal and its estimated dense matrix fits the configured limit."
        else:
            config = _validated_config({"method": "univariate_test", "top_k": top_k_row_cap})
            reason = "Mutual Information exceeds the dense-conversion budget; R3 proposes Univariate Test."
        return _resolved(
            config,
            inputs,
            rule_id="R3",
            fallback=("mutual_information", "univariate_test", "variance_filter", "baseline"),
            reason=reason,
        )

    top_k = max(1, min(top_k_row_cap, math.ceil(transformed_width / 2)))
    return _resolved(
        _validated_config({"method": "univariate_test", "top_k": top_k}),
        inputs,
        rule_id="R4",
        fallback=("univariate_test", "variance_filter", "baseline"),
        reason="Estimated transformed width is between 26 and 150 inclusive.",
    )


def feature_selection_attempt_plan(
    resolved: ResolvedFeatureSelectionConfig,
) -> list[dict[str, Any]]:
    """Materialize the resolver's planned selector chain as validated attempts.

    The proposal remains first. Planned methods are deduplicated, and Mutual
    Information is omitted when the resolver already established that its
    dense conversion would exceed the configured budget. A final baseline
    entry always represents the existing no-selector pipeline.
    """
    if resolved.config is None:
        return [{
            "method": "baseline",
            "configuration": None,
            "policy_selected": True,
        }]

    methods: list[str] = [resolved.config.method]
    methods.extend(resolved.fallback_plan)
    attempts: list[dict[str, Any]] = []
    seen: set[str] = set()
    dense_safe = bool(
        resolved.policy_inputs.get("mutual_information_dense_safe", False)
    )
    for method in methods:
        if method in seen:
            continue
        seen.add(method)
        if method == "mutual_information" and not dense_safe:
            continue
        if method == "baseline":
            attempts.append({
                "method": "baseline",
                "configuration": None,
                "policy_selected": False,
            })
            continue
        configuration = (
            resolved.config
            if resolved.config.method == method
            else _fallback_configuration(method, resolved.config)
        )
        # Validate every attempt before any training work starts. A policy
        # programming error must not be mistaken for a selector execution error.
        validated = FeatureSelectionConfig.model_validate(
            configuration.model_dump(mode="python", exclude_none=True)
        )
        attempts.append({
            "method": method,
            "configuration": validated.model_dump(mode="json", exclude_none=True),
            "policy_selected": method == resolved.config.method,
        })
    if not attempts or attempts[-1]["method"] != "baseline":
        attempts.append({
            "method": "baseline",
            "configuration": None,
            "policy_selected": False,
        })
    return attempts


def fallback_configuration_for(
    method: str,
    proposal: FeatureSelectionConfig,
) -> FeatureSelectionConfig:
    """Derive the deterministic fallback configuration for a planned method.

    This is the single derivation used by the Simple Auto attempt plan and
    by Advanced approved recommendations, so the configurations shown for
    approval are exactly the configurations training may execute.
    """
    return _fallback_configuration(method, proposal)


def _fallback_configuration(
    method: str,
    proposal: FeatureSelectionConfig,
) -> FeatureSelectionConfig:
    top_k = proposal.top_k if proposal.top_k is not None else 50
    if method == "extra_trees":
        return _validated_config({
            "method": "extra_trees",
            "top_k": top_k,
            "n_estimators": 50,
        })
    if method in {"mutual_information", "univariate_test"}:
        return _validated_config({"method": method, "top_k": top_k})
    if method == "variance_filter":
        return _validated_config({"method": "variance_filter", "threshold": 0.0})
    raise ValueError(f"Unsupported Feature Selection fallback method '{method}'.")


def build_original_feature_map(fitted_preprocessor: Any) -> dict[str, Any]:
    """Map fitted transformed output positions to original columns via fitted objects.

    The helper uses `ColumnTransformer.output_indices_`, fitted imputer indicator
    metadata, and `OneHotEncoder` category/infrequent metadata. It does not parse
    generated feature-name strings. Unknown transformer layouts return an
    unavailable result rather than guessing.
    """
    transformer = getattr(fitted_preprocessor, "column_transformer_", None)
    if transformer is None:
        return _mapping_unavailable("preprocessor_is_not_fitted")
    try:
        transformed_names = [str(value) for value in fitted_preprocessor.get_feature_names_out()]
        original_names = list(fitted_preprocessor.feature_names_in_)
        if len({str(value) for value in original_names}) != len(original_names):
            return _mapping_unavailable("original_column_labels_are_ambiguous_after_string_conversion")
        source_for_expanded = _expanded_feature_sources(fitted_preprocessor)
        transformed_sources: list[Any | None] = [None] * len(transformed_names)
        output_indices = transformer.output_indices_

        for name in ("num", "cat"):
            output_slice = output_indices.get(name)
            if output_slice is None or output_slice.stop == output_slice.start:
                continue
            fitted_pipe = transformer.named_transformers_.get(name)
            if fitted_pipe is None or fitted_pipe == "drop" or fitted_pipe == "passthrough":
                return _mapping_unavailable(f"unsupported_{name}_transformer")
            input_columns = list(
                next(
                    columns
                    for transformer_name, _, columns in transformer.transformers_
                    if transformer_name == name
                )
            )
            source_columns = [source_for_expanded.get(str(column)) for column in input_columns]
            if any(source is None for source in source_columns):
                return _mapping_unavailable(f"unmapped_{name}_input_column")
            imputer = fitted_pipe.named_steps.get("imputer")
            indicator = getattr(imputer, "indicator_", None)
            indicator_positions = list(getattr(indicator, "features_", []))

            if name == "num":
                local_sources = list(source_columns)
                local_sources.extend(source_columns[int(position)] for position in indicator_positions)
                if output_slice.stop - output_slice.start != len(local_sources):
                    return _mapping_unavailable("numeric_transformer_width_does_not_match_fitted_imputer")
                for local_index, source in enumerate(local_sources):
                    transformed_sources[output_slice.start + local_index] = source
            else:
                encoder = fitted_pipe.named_steps.get("encoder")
                if encoder is None or not hasattr(encoder, "categories_"):
                    return _mapping_unavailable("categorical_encoder_metadata_is_unavailable")
                encoder_sources = list(source_columns)
                encoder_sources.extend(source_columns[int(position)] for position in indicator_positions)
                output_position = output_slice.start
                infrequent = getattr(encoder, "infrequent_categories_", None)
                dropped = getattr(encoder, "drop_idx_", None)
                if dropped is not None and any(value is not None for value in dropped):
                    return _mapping_unavailable("one_hot_encoder_category_dropping_is_unsupported")
                for feature_index, categories in enumerate(encoder.categories_):
                    output_count = len(categories)
                    infrequent_categories = (
                        infrequent[feature_index]
                        if infrequent is not None and feature_index < len(infrequent)
                        else None
                    )
                    if infrequent_categories is not None and len(infrequent_categories):
                        output_count -= len(infrequent_categories) - 1
                    if output_count < 1 or feature_index >= len(encoder_sources):
                        return _mapping_unavailable("one_hot_encoder_output_width_is_ambiguous")
                    source = encoder_sources[feature_index]
                    for _ in range(output_count):
                        if output_position >= output_slice.stop:
                            return _mapping_unavailable("one_hot_encoder_span_exceeds_transformer_output")
                        transformed_sources[output_position] = source
                        output_position += 1
                if output_position != output_slice.stop:
                    return _mapping_unavailable("one_hot_encoder_span_does_not_match_transformer_output")

        if any(source is None for source in transformed_sources):
            return _mapping_unavailable("transformed_output_contains_an_unmapped_column")

        transformed_by_source: dict[str, list[str]] = {str(name): [] for name in original_names}
        for transformed_name, source in zip(transformed_names, transformed_sources, strict=False):
            transformed_by_source[str(source)].append(transformed_name)

        dropped: list[dict[str, str]] = []
        for column in getattr(fitted_preprocessor, "removed_constant_columns_", []):
            dropped.append({"original_feature": str(column), "reason": "constant_in_preprocessor_fit_partition"})
        for item in getattr(fitted_preprocessor, "removed_duplicate_columns_", []):
            dropped.append({
                "original_feature": str(item.get("column")),
                "reason": "exact_duplicate_in_preprocessor_fit_partition",
                "duplicate_of": str(item.get("duplicate_of")),
            })

        original_to_transformed = [
            {
                "original_feature": str(name),
                "transformed_features": transformed_by_source[str(name)],
                "status": "transformed" if transformed_by_source[str(name)] else "dropped_or_unused",
            }
            for name in original_names
        ]
        transformed_to_original = [
            {"transformed_feature": transformed_name, "original_feature": str(source)}
            for transformed_name, source in zip(transformed_names, transformed_sources, strict=False)
        ]
        return {
            "available": True,
            "mapping_method": "fitted_transformer_spans_and_metadata",
            "original_to_transformed": original_to_transformed,
            "transformed_to_original": transformed_to_original,
            "dropped_features": dropped,
            "uncertainties": [],
        }
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError, IndexError):
        return _mapping_unavailable("fitted_transformer_metadata_is_incomplete_or_unsupported")


def _expanded_feature_sources(preprocessor: Any) -> dict[str, Any]:
    recorded = getattr(preprocessor, "expanded_feature_sources_", None)
    if isinstance(recorded, dict) and recorded:
        return dict(recorded)
    sources: dict[str, Any] = {}
    for column in preprocessor.kept_columns_:
        if column in preprocessor.date_columns_:
            source_index = list(preprocessor.kept_columns_).index(column)
            for part in preprocessing_module._DATE_PARTS:
                expanded_name = f"__automl_date_{source_index}_{part}"
                while expanded_name in preprocessor.feature_columns:
                    expanded_name = f"_{expanded_name}"
                sources[expanded_name] = column
        else:
            sources[str(column)] = column
    return sources


def _mapping_unavailable(reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "mapping_method": "fitted_transformer_spans_and_metadata",
        "original_to_transformed": [],
        "transformed_to_original": [],
        "dropped_features": [],
        "uncertainties": [reason],
    }


def _duplicate_candidate_key(values: pd.Series) -> tuple[str, str]:
    """Hash one column once to avoid quadratic pairwise duplicate scans.

    A digest collision only chooses comparison candidates; ``Series.equals``
    still confirms every reported duplicate, so the estimate never drops a
    column based on the hash alone.
    """
    hashes = pd.util.hash_pandas_object(values, index=False, categorize=True).to_numpy(
        dtype=np.uint64,
        copy=False,
    )
    canonical = np.ascontiguousarray(hashes.astype("<u8", copy=False))
    digest = hashlib.sha256(memoryview(canonical).cast("B")).hexdigest()
    return str(values.dtype), digest


def _date_has_missing(values: pd.Series) -> bool:
    try:
        parsed = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
        return bool(parsed.isna().any())
    except (TypeError, ValueError, OverflowError):
        return True


def _numeric_has_missing(values: pd.Series, *, numeric_string: bool) -> bool:
    try:
        converted = pd.to_numeric(values, errors="coerce") if numeric_string else values
        return bool(converted.isna().any() or np.isinf(converted.to_numpy(dtype=float, na_value=np.nan)).any())
    except (TypeError, ValueError, OverflowError):
        return True


def _minority_class_ratio(y_train: pd.Series) -> float | None:
    try:
        labels = pd.Series(y_train).dropna()
        if labels.empty:
            return None
        counts = labels.value_counts(dropna=False)
        if len(counts) < 2:
            return 1.0
        return float(counts.min() / counts.sum())
    except (TypeError, ValueError, OverflowError):
        return None


def _extra_trees_budget_estimate(
    rows: int,
    transformed_width: int,
    cv_folds: int,
    settings: Any,
) -> dict[str, Any]:
    try:
        spec = get_estimator_spec("classification.extra_trees", task_type="classification")
        resource_units = float(spec.resource_units)
        # Supervised catalog entries carry defaults in notebook_parameters,
        # not default_parameters (CR18); consult both before falling back.
        catalog_defaults = dict(spec.notebook_parameters)
        catalog_defaults.update(dict(spec.default_parameters))
        default_estimators = int(catalog_defaults.get("n_estimators", 100))
        max_training_rows = spec.max_training_rows
    except (KeyError, TypeError, ValueError, AttributeError):
        resource_units = 3.0
        default_estimators = 100
        max_training_rows = None

    configured_limit = int(getattr(settings, "MAX_MANUAL_MODEL_RESOURCE_UNITS", 20))
    row_limit = configured_limit
    if rows > 100_000:
        row_limit = min(row_limit, 17)
    elif rows > 25_000:
        row_limit = min(row_limit, 18)
    estimated_units = resource_units * (
        _EXTRA_TREES_PROPOSED_ESTIMATORS / max(1, default_estimators)
    ) * max(2, cv_folds) / 3
    within_row_limit = max_training_rows is None or rows <= int(max_training_rows)
    within_width_limit = transformed_width <= MAX_SCORED_FEATURES
    within_budget = bool(
        within_row_limit and within_width_limit and estimated_units <= row_limit
    )
    return {
        "estimator_id": "classification.extra_trees",
        "proposed_n_estimators": _EXTRA_TREES_PROPOSED_ESTIMATORS,
        "catalog_default_n_estimators": default_estimators,
        "estimated_resource_units": round(estimated_units, 6),
        "resource_unit_limit": row_limit,
        "training_row_limit": max_training_rows,
        "within_row_limit": bool(within_row_limit),
        "within_width_limit": bool(within_width_limit),
        "within_budget": within_budget,
        "n_jobs": 1,
        "assumption": "Catalog resource units are scaled by proposed estimator count and CV fold count.",
    }


def _bounded_int(value: Any, *, default: int, low: int, high: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if result == value and low <= result <= high else default


def _validated_config(value: dict[str, Any]) -> FeatureSelectionConfig:
    return FeatureSelectionConfig.model_validate(value)


def _resolved(
    config: FeatureSelectionConfig | None,
    inputs: dict[str, Any],
    *,
    rule_id: str,
    fallback: tuple[str, ...] = (),
    reason: str,
) -> ResolvedFeatureSelectionConfig:
    return ResolvedFeatureSelectionConfig(
        config=config,
        source=SHADOW_POLICY_SOURCE,
        policy_rule_id=rule_id,
        policy_inputs=inputs,
        policy_version=POLICY_VERSION,
        applied=False,
        fallback_plan=fallback,
        decision_reason=reason,
    )


def _is_json_scalar_or_list(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_is_json_scalar_or_list(item) for item in value)
    return False
