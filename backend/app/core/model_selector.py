"""
Model Catalog & Intelligent Selection.
Provides a registry of supported estimators and selects candidates based on
task type, dataset size, and feature count to prevent resource exhaustion.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from app.config.settings import settings
from app.core.model_catalog import (
    EstimatorSpec as ModelSpec,
    get_estimator_spec,
    get_estimator_spec_for_instance,
    list_estimators,
    resolve_legacy_name,
    validate_estimator_compatibility,
)

logger = logging.getLogger(__name__)

TaskType = str  # Current runtime tasks are classification and regression.

# Kept as a compatibility view for existing callers and tests. Entries and
# estimator factories come from the single canonical catalog.
MODEL_REGISTRY: dict[str, list[ModelSpec]] = {
    task: list_estimators(task)
    for task in ("classification", "regression")
}


def model_requires_scaling(model: Any) -> bool:
    """Return the registered preprocessing requirement for a candidate estimator."""
    spec = get_estimator_spec_for_instance(model)
    return spec.requires_scaling if spec is not None else False


def model_supports_sparse_input(model: Any) -> bool:
    """Return sparse-input capability recorded for a registered estimator."""
    spec = get_estimator_spec_for_instance(model)
    return spec.supports_sparse_input if spec is not None else True


def model_requires_nonnegative_input(model: Any) -> bool:
    """Return whether a catalog estimator needs nonnegative transformed features."""
    spec = get_estimator_spec_for_instance(model)
    return spec.requires_nonnegative_input if spec is not None else False


def model_max_dense_features(model: Any) -> int | None:
    """Return a dense feature-count limit for memory-sensitive estimators."""
    spec = get_estimator_spec_for_instance(model)
    return spec.max_dense_features if spec is not None else None


_TARGET_NAME_SIGNALS = {
    "target", "label", "class", "outcome", "result", "response", "output",
    "prediction", "diagnosis", "species", "survived", "churn", "fraud",
    "default", "approved", "purchase", "price", "saleprice",
}
_TARGET_NAME_PARTS = {
    "target", "label", "class", "outcome", "result", "response", "output", "diagnosis",
    "species", "survived", "churn", "fraud", "default", "approved", "price",
}
_ID_NAME_PARTS = {"id", "uuid", "guid", "key", "index", "identifier"}
_CLASSIFICATION_NAME_PARTS = {
    "class", "label", "category", "status", "type", "segment", "group",
    "outcome", "result", "diagnosis", "species", "grade", "severity",
}
_REGRESSION_NAME_PARTS = {
    "price", "cost", "amount", "count", "quantity", "age", "salary", "income",
    "revenue", "distance", "duration", "weight", "height", "temperature",
    "measurement", "rate", "value", "score",
}


def _name_tokens(name: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(name).casefold())


def is_categorical_target_schema(series: pd.Series | None) -> bool:
    """Return whether the target's schema denotes categorical labels."""
    if series is None:
        return False
    return bool(
        pd.api.types.is_bool_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or series.dtype.name == "string"
    )


def _is_identifier_column(name: Any, series: pd.Series) -> bool:
    tokens = _name_tokens(name)
    if any(token in _ID_NAME_PARTS for token in tokens) or str(name).casefold().startswith("unnamed"):
        return True

    values = series.dropna()
    if len(values) < 5 or values.nunique() / len(values) < 0.98:
        return False
    if pd.api.types.is_numeric_dtype(values.dtype):
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        return bool(np.all(np.diff(numeric) == 1) or np.all(np.diff(numeric) == -1))
    if pd.api.types.is_string_dtype(values.dtype) or values.dtype == object:
        sample = values.astype(str).head(20)
        return bool(sample.str.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}").all())
    return False


def validate_target_column(df: pd.DataFrame, target: Any) -> str:
    """Validate an explicitly selected supervised target without replacing it."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Choose a non-empty target column name.")
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' does not exist. Choose one of: "
            f"{', '.join(map(str, df.columns))}."
        )
    series = df[target].dropna()
    if series.empty:
        raise ValueError(
            f"Target column '{target}' contains no usable values. Choose a column "
            "with at least two non-missing target values."
        )
    if series.nunique(dropna=True) < 2:
        raise ValueError(
            f"Target column '{target}' has only one usable value. Choose a target "
            "with at least two distinct values."
        )
    if (
        pd.api.types.is_datetime64_any_dtype(series.dtype)
        or pd.api.types.is_complex_dtype(series.dtype)
    ):
        raise ValueError(
            f"Target column '{target}' has unsupported type '{series.dtype}'. "
            "Convert it to numeric measurements or categorical labels first."
        )
    return target


def detect_target_column(df: pd.DataFrame, explicit_target: str | None = None) -> dict[str, Any]:
    """Resolve an explicit target or conservatively rank automatic candidates."""
    if explicit_target is not None:
        selected = validate_target_column(df, explicit_target)
        return {
            "status": "selected",
            "best": selected,
            "selected": selected,
            "confidence": 100,
            "candidates": [{"column": selected, "score": 100, "reasons": ["Explicitly selected by the user."]}],
            "reason": "The selected target exists and contains at least two usable values.",
            "message": f"Using the explicitly selected target column '{selected}'.",
        }

    if not isinstance(df, pd.DataFrame) or df.shape[1] == 0:
        return {
            "status": "not_found", "best": None, "selected": None,
            "confidence": 0, "candidates": [],
            "reason": "The dataset has no columns to use as a target.",
            "message": "No target column can be detected because the dataset has no columns.",
        }

    ranked: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        if series.dropna().nunique() < 2 or _is_identifier_column(column, series):
            continue
        tokens = _name_tokens(column)
        token_set = set(tokens)
        normalized = "".join(tokens)
        reasons: list[str] = []
        score = 0
        if normalized in _TARGET_NAME_SIGNALS:
            score = 95
            reasons.append("Column name is a recognized target or outcome name.")
        elif token_set & _TARGET_NAME_PARTS:
            score = 82
            reasons.append("Column name contains a recognized target or outcome term.")
        elif any(token.startswith("is") or token.startswith("has") for token in tokens) and len(tokens) > 1:
            score = 55
            reasons.append("Column name may describe a yes/no outcome; user confirmation is needed.")
        elif pd.api.types.is_bool_dtype(series.dtype):
            score = 25
            reasons.append("Boolean schema is compatible with a classification target, but is not sufficient by itself.")
        elif (
            pd.api.types.is_object_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or series.dtype.name == "string"
        ):
            score = 20
            reasons.append("Categorical schema is compatible with a target, but may also be a feature.")
        elif pd.api.types.is_numeric_dtype(series.dtype) and series.nunique() == 2:
            score = 18
            reasons.append("Binary numeric schema is compatible with a target, but may also be a feature.")
        if score:
            ranked.append({"column": str(column), "score": score, "reasons": reasons})

    ranked.sort(key=lambda item: (-item["score"], item["column"].casefold()))
    strong = [candidate for candidate in ranked if candidate["score"] >= 60]
    if strong:
        top = strong[0]
        tied = [candidate for candidate in strong if top["score"] - candidate["score"] < 12]
        if len(tied) > 1:
            names = [candidate["column"] for candidate in tied]
            message = (
                "Several target columns are similarly plausible: "
                f"{', '.join(names)}. Choose the column you want to predict."
            )
            return {
                "status": "ambiguous", "best": None, "selected": None,
                "confidence": top["score"], "candidates": tied,
                "reason": "Multiple columns have similarly strong target-name evidence.",
                "message": message,
            }
        if top["score"] >= 75:
            return {
                "status": "selected", "best": top["column"], "selected": top["column"],
                "confidence": top["score"], "candidates": strong[:5],
                "reason": top["reasons"][0],
                "message": f"Detected '{top['column']}' as the likely target. {top['reasons'][0]}",
            }

    suggestions = ranked[:5]
    if suggestions:
        message = "No target is sufficiently clear. Choose the column you want to predict."
        reason = "Available columns have only weak target evidence, such as dtype or binary values."
        status = "ambiguous"
    else:
        message = (
            "No reliable target column was found. Set the target column explicitly "
            "to the value you want the model to predict."
        )
        reason = "No non-identifier column has sufficiently strong target-name evidence."
        status = "not_found"
    return {
        "status": status, "best": None, "selected": None, "confidence": 0,
        "candidates": suggestions, "reason": reason, "message": message,
    }


def auto_detect_target(df: pd.DataFrame) -> dict[str, Any]:
    """Backward-compatible name for conservative target detection."""
    return detect_target_column(df)


def infer_task_type(
    y: pd.Series,
    *,
    target_name: str | None = None,
    target_is_categorical: bool | None = None,
    explicit_task_type: str | None = None,
) -> dict[str, Any]:
    """Infer classification/regression from schema and supplied training labels."""
    usable = y.dropna()
    if usable.empty:
        raise ValueError("The target has no usable training values. Provide more non-missing target data.")

    if explicit_task_type is not None and explicit_task_type != "auto":
        if usable.nunique(dropna=True) < 2:
            raise ValueError("The training target has only one usable value; add target variation.")
        if explicit_task_type not in {"classification", "regression"}:
            raise ValueError(
                f"Unsupported task type '{explicit_task_type}'. Choose 'classification' or 'regression'."
            )
        return {
            "status": "resolved", "task_type": explicit_task_type,
            "confidence": 100, "reason": "The task type was explicitly selected.",
        }

    tokens = set(_name_tokens(target_name or y.name or ""))
    if (
        target_is_categorical is True
        or is_categorical_target_schema(y)
    ):
        return {
            "status": "resolved", "task_type": "classification", "confidence": 95,
            "reason": "Boolean, string, or categorical target schema indicates class labels.",
        }

    # CR15: value structure outranks the column name. A two-valued numeric
    # target (including 0.0/1.0 floats) is class labels even when named
    # e.g. "rate"/"score"; a many-valued float named "grade" is regression.
    if pd.api.types.is_numeric_dtype(y.dtype) and not pd.api.types.is_bool_dtype(y.dtype):
        distinct_values = int(usable.nunique(dropna=True))
        if distinct_values == 2:
            return {
                "status": "resolved", "task_type": "classification", "confidence": 90,
                "reason": "A two-valued numeric target is treated as binary class labels.",
            }
        if pd.api.types.is_float_dtype(y.dtype) and distinct_values > 20:
            return {
                "status": "resolved", "task_type": "regression", "confidence": 90,
                "reason": "Many distinct floating-point values indicate a continuous measurement.",
            }

    if tokens & _REGRESSION_NAME_PARTS:
        return {
            "status": "resolved", "task_type": "regression", "confidence": 90,
            "reason": "The target name describes a numeric measurement or amount.",
        }
    if tokens & _CLASSIFICATION_NAME_PARTS:
        return {
            "status": "resolved", "task_type": "classification", "confidence": 90,
            "reason": "The target name describes a class, label, status, or category.",
        }
    if pd.api.types.is_float_dtype(y.dtype):
        return {
            "status": "resolved", "task_type": "regression", "confidence": 90,
            "reason": "Floating-point target values are treated as continuous measurements.",
        }
    if pd.api.types.is_integer_dtype(y.dtype):
        distinct = usable.nunique(dropna=True)
        if distinct < 2:
            return {
                "status": "ambiguous", "task_type": None, "confidence": 0,
                "reason": "The training-only probe contains one numeric value.",
                "message": (
                    f"Could not infer a task type for target '{target_name or y.name}' "
                    "from the training rows. Add more varied examples or explicitly "
                    "choose classification or regression."
                ),
            }
        values = np.sort(pd.to_numeric(usable, errors="coerce").unique())
        if distinct == 2:
            return {
                "status": "resolved", "task_type": "classification", "confidence": 90,
                "reason": "A two-valued integer target is treated as binary class labels.",
            }
        compact_codes = (
            distinct <= 20
            and np.all(np.diff(values) == 1)
            and int(values[0]) in {0, 1}
        )
        if compact_codes:
            return {
                "status": "resolved", "task_type": "classification", "confidence": 80,
                "reason": "Low-cardinality consecutive integers starting at 0 or 1 look like encoded classes.",
            }
        if distinct > 20:
            return {
                "status": "resolved", "task_type": "regression", "confidence": 85,
                "reason": "The high-cardinality integer target is treated as a numeric measurement.",
            }

    candidates = ["classification", "regression"]
    return {
        "status": "ambiguous", "task_type": None, "confidence": 0,
        "candidates": candidates,
        "reason": "The numeric target values could represent either class codes or measurements.",
        "message": (
            f"Could not reliably infer a task type for target '{target_name or y.name}'. "
            "Specify 'classification' or 'regression' to continue."
        ),
    }


def detect_task_type(
    y: pd.Series,
    original: pd.Series | None = None,
    *,
    explicit_task_type: str | None = None,
    target_name: str | None = None,
) -> TaskType:
    """Compatibility wrapper returning one resolved task type or a clear error."""
    inference = infer_task_type(
        y,
        target_name=target_name or getattr(original, "name", None) or y.name,
        target_is_categorical=is_categorical_target_schema(original),
        explicit_task_type=explicit_task_type,
    )
    if inference["status"] == "ambiguous":
        raise ValueError(inference["message"])
    return inference["task_type"]


_AUTO_SELECTION_POLICY = {
    # Within the bounded shortlist, order is the priority if an operator sets a
    # lower MAX_CANDIDATE_MODELS limit.
    "classification": (
        "classification.logistic_regression",
        "classification.decision_tree",
        "classification.random_forest",
        "classification.hist_gradient_boosting",
        "classification.gradient_boosting",
    ),
    # Keep one of the two boosting families in the automatic shortlist: the
    # medium-resource HistGradientBoosting entry is the default booster, while
    # GradientBoosting remains available through explicit selection.
    "regression": (
        "regression.linear_regression",
        "regression.ridge",
        "regression.decision_tree",
        "regression.random_forest",
        "regression.hist_gradient_boosting",
    ),
}
_SMALL_DATASET_SELECTION = {
    "classification": {
        "classification.logistic_regression",
        "classification.decision_tree",
    },
    "regression": {
        "regression.linear_regression",
        "regression.ridge",
        "regression.decision_tree",
    },
}


def normalize_model_selection(
    requested_models: list[str] | None,
    *,
    task_type: str | None = None,
) -> list[str] | None:
    """Validate IDs/aliases and return existing public model-name values."""
    if requested_models is None:
        return None
    if not requested_models:
        raise ValueError("Choose at least one model candidate.")
    if task_type is not None:
        for identifier in requested_models:
            validate_estimator_compatibility(
                identifier,
                task_type,
                has_target=True,
                required_methods=("fit", "predict"),
            )
    normalized = [resolve_legacy_name(name) for name in requested_models]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Model candidates must be unique.")
    return normalized


def manual_selection_resource_budget(n_samples: int) -> int:
    """Return the explicit-selection workload budget for a training partition."""
    configured = int(settings.MAX_MANUAL_MODEL_RESOURCE_UNITS)
    if n_samples > 100_000:
        return min(configured, 17)
    if n_samples > 25_000:
        return min(configured, 18)
    return configured


def validate_manual_selection_resources(
    specs: list[ModelSpec],
    *,
    n_samples: int,
    n_cv_folds: int,
    n_features: int | None = None,
) -> None:
    """Reject unsafe explicit model combinations before constructing estimators."""
    training_rows = int(n_samples)
    limited = [
        spec for spec in specs
        if spec.max_training_rows is not None and training_rows > spec.max_training_rows
    ]
    if limited:
        limits = "; ".join(
            f"{spec.display_name} is limited to {spec.max_training_rows:,} training rows"
            for spec in limited
        )
        raise ValueError(
            f"This selection is not safe for {training_rows:,} training rows: {limits}. "
            "Choose a lower-cost compatible model or reduce the training dataset."
        )

    # CR16: heavy estimators also scale with width; reject n x p blowups
    # for high-resource manual selections before constructing them.
    if n_features is not None and int(n_features) > 0:
        cells = int(n_samples) * int(n_features)
        heavy = [spec for spec in specs if spec.resource_units >= 3]
        if heavy and cells > 20_000_000:
            names = ", ".join(spec.display_name for spec in heavy)
            raise ValueError(
                f"This selection is not safe for {n_samples:,} rows x "
                f"{int(n_features):,} features ({cells:,} cells): {names} "
                "scale with both dimensions. Reduce rows/features or choose "
                "a lower-cost model."
            )

    requested_units = sum(spec.resource_units for spec in specs) * max(2, n_cv_folds) / 3
    budget = manual_selection_resource_budget(training_rows)
    if requested_units > budget:
        breakdown = ", ".join(
            f"{spec.display_name} ({spec.resource_units} units)" for spec in specs
        )
        raise ValueError(
            "The explicit model selection exceeds the safe resource budget: "
            f"estimated workload {requested_units:.1f} units versus a limit of {budget} "
            f"for {training_rows:,} training rows and {n_cv_folds} CV folds. "
            f"Selected models: {breakdown}. Remove costly candidates or choose fewer CV folds."
        )


def get_candidate_models(
    task_type: TaskType,
    n_samples: int = 1000,
    n_classes: int = 2,
    requested_models: list[str] | None = None,
    n_cv_folds: int = 3,
    n_features: int | None = None,
) -> list[tuple[str, Any]]:
    """Instantiate the selected catalog entries using a separate shortlist policy.

    ``n_features`` (CR16) bounds manual heavy-model selections by n x p.
    """
    if task_type not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported task type: {task_type}")

    requested_models = normalize_model_selection(
        requested_models,
        task_type=task_type,
    )
    if requested_models is not None:
        candidates = [
            get_estimator_spec(name, task_type=task_type)
            for name in requested_models
        ]
        validate_manual_selection_resources(
            candidates,
            n_samples=n_samples,
            n_cv_folds=n_cv_folds,
            n_features=n_features,
        )
    else:
        candidates = [
            get_estimator_spec(estimator_id, task_type=task_type)
            for estimator_id in _AUTO_SELECTION_POLICY[task_type]
        ]
        if task_type == "classification" and n_classes > 2:
            candidates = [spec for spec in candidates if spec.supports_multiclass]
        if n_samples > 100_000:
            logger.info("Large dataset detected. Prioritizing fast models.")
            candidates = [spec for spec in candidates if spec.is_fast]
        elif n_samples < 50:
            logger.info("Small dataset detected. Dropping heavy ensembles.")
            candidates = [
                spec for spec in candidates
                if spec.id in _SMALL_DATASET_SELECTION[task_type]
            ]

        # The explicit policy already defines an ordered, bounded shortlist;
        # this guard protects deployments with a lower configured safety cap.
        candidates = candidates[: settings.MAX_CANDIDATE_MODELS]

    for spec in candidates:
        validate_estimator_compatibility(
            spec.id,
            task_type,
            has_target=True,
            required_methods=("fit", "predict"),
        )
    return [(spec.legacy_name, spec.factory()) for spec in candidates]
