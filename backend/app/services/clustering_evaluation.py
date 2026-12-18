"""Bounded internal evaluation for fitted clustering outputs."""
from __future__ import annotations

import warnings as python_warnings
from typing import Any

import numpy as np


MAX_METRIC_ROWS = 2_000
_NOISE_LABEL = -1


def _warning_text(value: str) -> str:
    return value.replace("\n", " ")[:400]


def _slice_rows(matrix: Any, indices: np.ndarray) -> Any:
    return matrix[indices]


def _call_metric(name: str, function: Any, matrix: Any, labels: np.ndarray, warnings: list[str]):
    try:
        with python_warnings.catch_warnings(record=True) as captured:
            python_warnings.simplefilter("always")
            value = float(function(matrix, labels))
        warnings.extend(
            _warning_text(f"{name}: {item.message}") for item in captured
        )
        if not np.isfinite(value):
            raise ValueError("metric returned a non-finite value")
        return value
    except Exception as exc:  # metric failures must not discard a successful fit
        warnings.append(_warning_text(f"{name} could not be computed: {type(exc).__name__}: {exc}"))
        return None


def evaluate_clustering(
    estimator_id: str,
    matrix: Any,
    labels: Any,
    *,
    estimator: Any | None = None,
    max_metric_rows: int | None = None,
) -> dict[str, Any]:
    """Summarize labels and calculate guarded, deterministically sampled metrics.

    DBSCAN's ``-1`` noise rows are counted in summaries and excluded from all
    cluster quality metrics. At most ``MAX_METRIC_ROWS`` rows reach sklearn's
    metric functions; sampling uses a fixed seed and preserves input order.
    """
    normalized = np.asarray(labels).reshape(-1)
    if len(getattr(matrix, "shape", ())) != 2 or matrix.shape[0] != len(normalized):
        raise ValueError("Clustering labels must align with the prepared fitted rows.")
    if not np.issubdtype(normalized.dtype, np.number) or not np.isfinite(normalized).all():
        raise ValueError("Clustering labels must be finite numeric values.")

    if max_metric_rows is None:
        metric_row_cap = MAX_METRIC_ROWS
    elif type(max_metric_rows) is not int or max_metric_rows < 2:
        raise ValueError("max_metric_rows must be an integer of at least two.")
    else:
        metric_row_cap = min(MAX_METRIC_ROWS, max_metric_rows)

    unique, counts = np.unique(normalized, return_counts=True)
    is_dbscan = estimator_id == "clustering.dbscan"
    noise_mask = normalized == _NOISE_LABEL if is_dbscan else np.zeros(len(normalized), dtype=bool)
    cluster_mask = ~noise_mask
    cluster_sizes = {
        str(int(label) if float(label).is_integer() else float(label)): int(count)
        for label, count in zip(unique, counts)
    }
    cluster_labels = np.unique(normalized[cluster_mask])
    noise_count = int(noise_mask.sum())
    result: dict[str, Any] = {
        "cluster_count": int(len(cluster_labels)),
        "cluster_size_distribution": cluster_sizes,
        "noise_count": noise_count if is_dbscan else 0,
        "noise_ratio": float(noise_count / len(normalized)) if is_dbscan and len(normalized) else 0.0,
        "evaluation_scope": "non_noise_rows" if is_dbscan else "all_fitted_rows",
        "metrics": {},
        "warnings": [],
        "metric_sample_rows": 0,
    }
    metric_indices = np.flatnonzero(cluster_mask)
    if not len(metric_indices):
        result["warnings"].append(
            "DBSCAN found no non-noise clusters; cluster-quality metrics were skipped."
        )
    else:
        if len(metric_indices) > metric_row_cap:
            rng = np.random.default_rng(42)
            metric_indices = np.sort(
                rng.choice(metric_indices, size=metric_row_cap, replace=False)
            )
            result["warnings"].append(
                f"Cluster-quality metrics use a deterministic sample of {metric_row_cap} rows."
            )
        metric_matrix = _slice_rows(matrix, metric_indices)
        metric_labels = normalized[metric_indices]
        result["metric_sample_rows"] = int(len(metric_indices))
        metric_cluster_count = len(np.unique(metric_labels))
        if metric_cluster_count < 2:
            result["warnings"].append(
                "Cluster-quality metrics require at least two clusters; metrics were skipped."
            )
        elif metric_cluster_count >= len(metric_labels):
            result["warnings"].append(
                "Cluster-quality metrics were skipped because there is one cluster per row."
            )
        else:
            from sklearn.metrics import (
                calinski_harabasz_score,
                davies_bouldin_score,
                silhouette_score,
            )

            for key, function in (
                ("silhouette_score", silhouette_score),
                ("calinski_harabasz_index", calinski_harabasz_score),
                ("davies_bouldin_index", davies_bouldin_score),
            ):
                value = _call_metric(key, function, metric_matrix, metric_labels, result["warnings"])
                if value is not None:
                    result["metrics"][key] = value

    inertia = getattr(estimator, "inertia_", None)
    if isinstance(inertia, (int, float, np.number)) and np.isfinite(inertia):
        result["metrics"]["inertia"] = float(inertia)
    return result
