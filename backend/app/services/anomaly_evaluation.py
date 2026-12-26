"""Score normalization and optional post-fit evaluation for anomaly detectors."""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.core.model_catalog import EstimatorSpec

ScoreDirection = Literal[
    "lower_is_more_anomalous",
    "higher_is_more_normal",
    "higher_is_more_anomalous",
]


def orient_anomaly_scores(scores: Any, direction: str) -> np.ndarray:
    """Orient raw scores so larger values consistently indicate anomalies."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Anomaly scores must be a finite one-dimensional array.")
    if direction in {"lower_is_more_anomalous", "higher_is_more_normal"}:
        return -values
    if direction == "higher_is_more_anomalous":
        return values.copy()
    raise ValueError("The estimator declares an unsupported anomaly score direction.")


def build_threshold_metadata(
    estimator: Any,
    spec: EstimatorSpec,
    parameters: dict[str, Any],
    *,
    raw_score_method: str,
) -> dict[str, Any]:
    """Describe only thresholds supplied by the fitted estimator."""
    directions = dict(spec.raw_score_directions)
    direction = directions.get(raw_score_method, spec.raw_score_direction)
    parameter_name = "contamination" if "contamination" in parameters else "nu"
    if raw_score_method == "decision_function":
        raw_threshold = 0.0
        return {
            "available": True,
            "raw_threshold": raw_threshold,
            "anomaly_score_threshold": float(orient_anomaly_scores(np.asarray([raw_threshold]), direction)[0]),
            "threshold_method": "decision_boundary",
            "threshold_source": "decision_function_zero",
            "raw_score_method": raw_score_method,
            "decision_rule": "raw_score < 0",
            "configuration_parameter": parameter_name,
            "configuration_value": parameters.get(parameter_name),
            "semantics": "The estimator's documented decision boundary; does not replace the estimator's binary prediction.",
        }
    threshold_attribute = spec.threshold_source_attribute
    raw_threshold = getattr(estimator, threshold_attribute, None) if threshold_attribute else None
    if raw_threshold is None:
        return {
            "available": False,
            "raw_threshold": None,
            "anomaly_score_threshold": None,
            "threshold_method": None,
            "threshold_source": None,
            "raw_score_method": raw_score_method,
            "decision_rule": None,
            "configuration_parameter": parameter_name,
            "configuration_value": parameters.get(parameter_name),
        }
    threshold_values = np.asarray(raw_threshold)
    if threshold_values.size != 1 or not np.isfinite(threshold_values).all():
        return {
            "available": False,
            "raw_threshold": None,
            "anomaly_score_threshold": None,
            "threshold_method": None,
            "threshold_source": None,
            "raw_score_method": raw_score_method,
            "decision_rule": None,
            "configuration_parameter": parameter_name,
            "configuration_value": parameters.get(parameter_name),
        }
    value = float(threshold_values.reshape(-1)[0])
    return {
        "available": True,
        "raw_threshold": value,
        "anomaly_score_threshold": float(
            orient_anomaly_scores(np.asarray([value]), direction)[0]
        ),
        "threshold_method": "fitted_offset",
        "threshold_source": threshold_attribute,
        "raw_score_method": raw_score_method,
        "decision_rule": "raw_score < raw_threshold",
        "configuration_parameter": parameter_name,
        "configuration_value": parameters.get(parameter_name),
        "semantics": spec.threshold_semantics,
    }


def summarize_anomaly_outputs(
    model_labels: Any | None,
    raw_scores: Any | None,
    anomaly_scores: Any | None,
    *,
    raw_score_method: str,
    raw_score_direction: str,
    threshold: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
    processed_rows: int | None = None,
) -> dict[str, Any]:
    """Build a bounded summary suitable for run JSON and artifact metadata."""
    labels = None if model_labels is None else np.asarray(model_labels).reshape(-1)
    raw = None if raw_scores is None else np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    oriented = (
        None if anomaly_scores is None
        else np.asarray(anomaly_scores, dtype=np.float64).reshape(-1)
    )
    count_candidates = [len(value) for value in (labels, raw, oriented) if value is not None]
    if count_candidates and len(set(count_candidates)) != 1:
        raise ValueError("Anomaly labels and scores must be row aligned.")
    row_count = count_candidates[0] if count_candidates else int(processed_rows or 0)
    if processed_rows is not None and count_candidates and row_count != processed_rows:
        raise ValueError("Anomaly outputs do not match the processed row count.")
    if labels is not None and not set(np.unique(labels)).issubset({-1, 1}):
        raise ValueError("Anomaly model labels must use +1 for inliers and -1 for anomalies.")
    if raw is not None and not np.isfinite(raw).all():
        raise ValueError("Raw anomaly scores must be finite.")
    if oriented is not None and not np.isfinite(oriented).all():
        raise ValueError("Normalized anomaly scores must be finite.")

    distribution = None
    if labels is not None:
        anomaly_count = int(np.count_nonzero(labels == -1))
        inlier_count = int(np.count_nonzero(labels == 1))
        distribution = {"anomaly": anomaly_count, "inlier": inlier_count}
    else:
        anomaly_count = None
        inlier_count = None

    score_quantiles: dict[str, float] = {}
    if oriented is not None and len(oriented):
        for name, quantile in (
            ("min", 0.0), ("p05", 0.05), ("p25", 0.25), ("p50", 0.5),
            ("p75", 0.75), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99), ("max", 1.0),
        ):
            score_quantiles[name] = float(np.quantile(oriented, quantile))
    raw_summary = None
    if raw is not None and len(raw):
        raw_summary = {
            "min": float(np.min(raw)),
            "max": float(np.max(raw)),
            "mean": float(np.mean(raw)),
            "std": float(np.std(raw)),
        }

    return {
        "processed_rows": int(row_count),
        "detected_anomaly_count": anomaly_count,
        "anomaly_percentage": (
            round(anomaly_count * 100.0 / row_count, 6)
            if anomaly_count is not None and row_count
            else None
        ),
        "inlier_count": inlier_count,
        "normal_anomalous_distribution": distribution,
        "raw_score_method": raw_score_method,
        "raw_score_direction": raw_score_direction,
        "raw_score_summary": raw_summary,
        "anomaly_score_quantiles": score_quantiles,
        "threshold": dict(threshold),
        "diagnostics": dict(diagnostics or {}),
        "fitted_row_outputs_available": labels is not None and raw is not None,
    }


def evaluate_external_anomaly_labels(
    evaluation_labels: Any,
    model_labels: Any | None,
    anomaly_scores: Any | None,
    *,
    anomaly_label_value: Any | None,
    evaluation_scope: str = "fitted_rows",
) -> dict[str, Any]:
    """Evaluate fitted outputs after training using an explicit anomaly value."""
    if anomaly_label_value is None:
        return {
            "status": "skipped",
            "warning": "External evaluation was skipped because no anomaly label value was specified.",
        }
    if model_labels is None or anomaly_scores is None:
        return {
            "status": "skipped",
            "warning": "External evaluation requires aligned fitted-row labels and anomaly scores.",
        }

    raw_labels = list(evaluation_labels)
    predicted = np.asarray(model_labels).reshape(-1)
    scores = np.asarray(anomaly_scores, dtype=np.float64).reshape(-1)
    if len(raw_labels) != len(predicted) or len(predicted) != len(scores):
        raise ValueError("External evaluation labels, predictions, and scores must align by row.")

    valid_positions: list[int] = []
    truth: list[int] = []
    for index, value in enumerate(raw_labels):
        try:
            missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            missing = False
        if missing:
            continue
        valid_positions.append(index)
        truth.append(int(value == anomaly_label_value))
    if not valid_positions:
        return {
            "status": "skipped",
            "warning": "External evaluation was skipped because the selected label has no non-missing values.",
        }
    if not any(truth):
        # A typo'd or wrong-typed anomaly value would otherwise produce a
        # misleading all-normal confusion matrix with recall 0.
        return {
            "status": "skipped",
            "warning": (
                "External evaluation was skipped because the specified "
                "anomaly label value does not occur in the evaluation column."
            ),
        }

    y_true = np.asarray(truth, dtype=np.int8)
    y_pred = (predicted[valid_positions] == -1).astype(np.int8)
    y_score = scores[valid_positions]
    labels_present = np.unique(y_true)
    metrics: dict[str, Any] = {
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    warnings: list[str] = []
    if len(labels_present) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["average_precision"] = float(average_precision_score(y_true, y_score))
    else:
        warnings.append("ROC-AUC and Average Precision require both normal and anomaly labels.")
    warnings.append(
        "External labels were compared with scores on the same fitted rows "
        "(in-sample); this is not an independent/holdout evaluation."
    )
    return {
        "status": "completed",
        "display_label": "External labels, in-sample scores (not independent)",
        "evaluation_scope": evaluation_scope,
        "data_scope": "in_sample_fitted_rows",
        "anomaly_label_value": anomaly_label_value,
        "evaluated_rows": int(len(valid_positions)),
        "excluded_rows": int(len(raw_labels) - len(valid_positions)),
        "metrics": metrics,
        "warnings": warnings,
    }
