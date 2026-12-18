"""Bounded views of fitted dimensionality reduction coordinates."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

MAX_DR_VISUALIZATION_POINTS = 2000
DEFAULT_DR_VISUALIZATION_POINTS = 1500


def sample_positions(row_count: int, limit: int) -> np.ndarray:
    """Select evenly spaced fitted positions, including both ends when possible."""
    if row_count < 0 or limit < 1 or limit > MAX_DR_VISUALIZATION_POINTS:
        raise ValueError("Invalid dimensionality reduction sample size.")
    count = min(row_count, limit)
    return np.linspace(0, row_count - 1, num=count, dtype=np.int64) if count else np.empty(0, dtype=np.int64)


def sample_projection(
    matrix: np.ndarray,
    mapping: list[Any] | tuple[Any, ...],
    names: list[str] | tuple[str, ...],
    x: int,
    y: int | None,
    limit: int = DEFAULT_DR_VISUALIZATION_POINTS,
) -> list[dict[str, Any]]:
    """Read only selected coordinates at the same positions as the saved mapping."""
    if matrix.ndim != 2 or matrix.shape != (len(mapping), len(names)):
        raise ValueError("The projection and source-row mapping are misaligned.")
    if not 0 <= x < len(names) or (y is not None and (not 0 <= y < len(names) or y == x)):
        raise ValueError("Choose distinct valid component indexes.")
    positions = sample_positions(len(mapping), limit)
    points = []
    for index in positions:
        position = int(index)
        x_value = float(matrix[position, x])
        y_value = float(matrix[position, y]) if y is not None else None
        if not math.isfinite(x_value) or (y_value is not None and not math.isfinite(y_value)):
            raise ValueError("The projection contains non-finite sampled coordinates.")
        points.append({"row_index": position, "source_row_id": mapping[position], "x": x_value, "y": y_value})
    return points


def sample_composite_projection(matrix, mapping, cluster_mapping, assignments, names, x, y, limit):
    """Sample coordinates and assignments only after confirming the shared row mapping."""
    labels = np.asarray(assignments)
    if list(mapping) != list(cluster_mapping) or labels.shape != (len(mapping),) or labels.dtype.kind not in "iu":
        raise ValueError("The reduction and clustering row mappings do not match.")
    points = sample_projection(matrix, mapping, names, x, y, limit)
    return [{**point, "cluster_id": int(labels[point["row_index"]])} for point in points]


def diagnostic_view(estimator_id: str, statistics: dict[str, Any], limit: int = 100) -> dict[str, Any]:
    """Project recorded statistics to estimator-specific, bounded display values."""
    def recorded_values(key: str) -> list[Any] | tuple[Any, ...]:
        raw = next((statistics[name] for name in (key, f"{key}_", f"{key}_preview", f"{key}__preview") if name in statistics), [])
        return raw if isinstance(raw, (list, tuple)) else []

    def values(key: str) -> list[float]:
        raw = recorded_values(key)
        return [float(value) for value in raw[:limit] if isinstance(value, (int, float)) and math.isfinite(value)]

    if estimator_id in {"dimensionality_reduction.pca", "dimensionality_reduction.incremental_pca", "dimensionality_reduction.truncated_svd"}:
        ratios = values("explained_variance_ratio")
        cumulative = np.cumsum(ratios).tolist()
        total = statistics.get("explained_variance_ratio_sum", statistics.get("explained_variance_ratio__sum"))
        recorded = recorded_values("explained_variance_ratio")
        if total is None and recorded:
            total = math.fsum(float(value) for value in recorded if isinstance(value, (int, float)) and math.isfinite(value))
        return {
            "explained_variance_ratio": ratios,
            "cumulative_explained_variance": cumulative,
            "ratio_count": statistics.get("explained_variance_ratio_count", statistics.get("explained_variance_ratio__count", len(recorded))),
            "ratio_total": total,
            "centered": estimator_id != "dimensionality_reduction.truncated_svd",
        }
    if estimator_id == "dimensionality_reduction.kernel_pca":
        return {"kernel_eigenvalues": values("kernel_eigenvalues"), "eigenvalue_count": statistics.get("kernel_eigenvalue_count")}
    if estimator_id == "dimensionality_reduction.nmf":
        return {"reconstruction_error": statistics.get("reconstruction_error")}
    if estimator_id == "dimensionality_reduction.fast_ica":
        return {key: statistics.get(key) for key in ("converged", "n_iter", "components_shape", "mixing_shape")}
    return {}


def report_scatter(matrix: np.ndarray, mapping: tuple[Any, ...], names: tuple[str, ...]) -> dict[str, Any] | None:
    """Prepare coordinates for a small report figure using the same sampling policy."""
    if not names or not len(mapping):
        return None
    points = sample_projection(matrix, mapping, names, 0, 1 if len(names) > 1 else None, limit=500)
    xs = [point["x"] for point in points]
    ys = [point["y"] for point in points] if len(names) > 1 else [0.0] * len(points)

    # Compute the ranges once for the bounded sample.
    x_low, x_high, y_low, y_high = min(xs), max(xs), min(ys), max(ys)
    def position(value: float, low: float, high: float) -> float:
        return (value - low) / (high - low) if high != low else 0.5

    return {
        "x_label": names[0], "y_label": names[1] if len(names) > 1 else None,
        "sample_count": len(points), "row_count": len(mapping),
        "points": [
            [round(48 + 480 * position(x, x_low, x_high), 2), round(18 + 210 * (1 - position(y, y_low, y_high)), 2)]
            for x, y in zip(xs, ys, strict=True)
        ],
    }


def report_component_preview(estimator_id: str, estimator: Any, prepared_names: tuple[str, ...]) -> dict[str, Any] | None:
    """Describe a small part of fitted coefficients in prepared-feature space."""
    labels = {
        "dimensionality_reduction.pca": "Principal axes in prepared-feature space",
        "dimensionality_reduction.incremental_pca": "Principal axes in prepared-feature space",
        "dimensionality_reduction.truncated_svd": "Right singular vectors in prepared-feature space",
        "dimensionality_reduction.nmf": "NMF factor weights in prepared-feature space",
        "dimensionality_reduction.fast_ica": "ICA unmixing coefficients in prepared-feature space",
    }
    if estimator_id not in labels:
        return None
    matrix = getattr(estimator, "components_", None)
    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2 or matrix.shape[1] != len(prepared_names):
        return None
    rows, columns = min(5, matrix.shape[0]), min(10, matrix.shape[1])
    values = np.asarray(matrix[:rows, :columns], dtype=float)
    if not np.isfinite(values).all():
        return None
    result = {
        "label": labels[estimator_id], "feature_names": list(prepared_names[:columns]),
        "values": values.tolist(), "shape": list(matrix.shape),
    }
    if estimator_id == "dimensionality_reduction.fast_ica":
        mixing = getattr(estimator, "mixing_", None)
        if isinstance(mixing, np.ndarray) and mixing.shape == (len(prepared_names), matrix.shape[0]):
            preview = np.asarray(mixing[:columns, :rows].T, dtype=float)
            if np.isfinite(preview).all():
                result["mixing_values"] = preview.tolist()
    return result
