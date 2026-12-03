"""Bounded, deterministic visualization aggregations for the Results workspace."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MAX_VISUALIZATION_ROWS = 2_000
MAX_CATEGORIES = 24
MAX_CORRELATION_COLUMNS = 24

CHART_TYPES = (
    "histogram",
    "density",
    "category_frequency",
    "box",
    "scatter",
    "correlation",
    "missingness",
    "evaluation",
)


def _json_value(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _column_kind(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def column_summaries(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return metadata only; raw rows are never included in this summary."""
    result: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        result.append(
            {
                "name": str(name),
                "dtype": str(series.dtype),
                "kind": _column_kind(series),
                "missing_count": int(series.isna().sum()),
                "unique_count": int(series.nunique(dropna=True)),
            }
        )
    return result


def _valid_column(frame: pd.DataFrame, name: str | None) -> str | None:
    if name is None:
        return None
    candidate = name.strip()
    return candidate if candidate in frame.columns else None


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [str(name) for name in frame.columns if pd.api.types.is_numeric_dtype(frame[name])]


def _sample(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    bounded_limit = max(1, min(int(limit), MAX_VISUALIZATION_ROWS))
    if len(frame) <= bounded_limit:
        return frame.copy()
    return frame.sample(n=bounded_limit, random_state=42)


def _histogram(frame: pd.DataFrame, column: str, bins: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy(dtype=float)
    if values.size == 0:
        return [], {"count": 0, "message": "The selected column has no numeric values."}
    bounded_bins = max(5, min(int(bins), 80))
    counts, edges = np.histogram(values, bins=bounded_bins)
    density, _ = np.histogram(values, bins=edges, density=True)
    rows = [
        {
            "bin_start": _json_value(edges[index]),
            "bin_end": _json_value(edges[index + 1]),
            "count": int(counts[index]),
            "density": _json_value(density[index]),
            "label": f"{edges[index]:.4g}–{edges[index + 1]:.4g}",
        }
        for index in range(len(counts))
    ]
    return rows, {"count": int(values.size), "bins": bounded_bins, "min": _json_value(values.min()), "max": _json_value(values.max())}


def _category_frequency(frame: pd.DataFrame, column: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    series = frame[column].astype("object").where(frame[column].notna(), "<missing>").astype(str)
    counts = series.value_counts(dropna=False).head(MAX_CATEGORIES)
    total = max(1, int(len(series)))
    rows = [
        {"category": str(category), "count": int(count), "percent": float(count * 100 / total)}
        for category, count in counts.items()
    ]
    return rows, {"total": int(len(series)), "returned_categories": len(rows), "truncated": int(series.nunique() > len(rows))}


def _box(frame: pd.DataFrame, column: str, group: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    working = frame[[column] + ([group] if group else [])].copy()
    working[column] = pd.to_numeric(working[column], errors="coerce")
    working = working.dropna(subset=[column])
    if group:
        working[group] = working[group].astype("object").where(working[group].notna(), "<missing>").astype(str)
        groups = list(working[group].value_counts().head(MAX_CATEGORIES).index)
        grouped = [(str(value), subset[column]) for value, subset in working.groupby(group, sort=False) if value in groups]
    else:
        grouped = [("All rows", working[column])]
    rows: list[dict[str, Any]] = []
    for label, values in grouped:
        numeric = values.to_numpy(dtype=float)
        if numeric.size == 0:
            continue
        q1, median, q3 = np.percentile(numeric, [25, 50, 75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        rows.append(
            {
                "group": label,
                "min": _json_value(numeric.min()),
                "q1": _json_value(q1),
                "median": _json_value(median),
                "q3": _json_value(q3),
                "max": _json_value(numeric.max()),
                "lower_whisker": _json_value(max(numeric.min(), lower)),
                "upper_whisker": _json_value(min(numeric.max(), upper)),
                "outlier_count": int(((numeric < lower) | (numeric > upper)).sum()),
                "count": int(numeric.size),
            }
        )
    return rows, {"groups": len(rows), "grouped_by": group}


def _scatter(frame: pd.DataFrame, x: str, y: str, group: str | None, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected = [x, y] + ([group] if group else [])
    working = frame[selected].copy()
    working[x] = pd.to_numeric(working[x], errors="coerce")
    working[y] = pd.to_numeric(working[y], errors="coerce")
    working = working.dropna(subset=[x, y])
    working = _sample(working, limit)
    rows: list[dict[str, Any]] = []
    for record in working.to_dict(orient="records"):
        row = {"x": _json_value(record[x]), "y": _json_value(record[y])}
        if group:
            row["group"] = str(_json_value(record[group]) if record[group] is not None else "<missing>")
        rows.append(row)
    return rows, {"points": len(rows), "max_points": min(limit, MAX_VISUALIZATION_ROWS)}


def _correlation(frame: pd.DataFrame, requested: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    requested_columns = [item.strip() for item in (requested or "").split(",") if item.strip()]
    numeric = _numeric_columns(frame)
    columns = [item for item in requested_columns if item in numeric] if requested_columns else numeric
    columns = columns[:MAX_CORRELATION_COLUMNS]
    if len(columns) < 2:
        return [], {"message": "At least two numeric columns are required for correlation."}
    matrix = frame[columns].corr(method="pearson")
    rows = [
        {"row": row_name, "column": column_name, "value": _json_value(matrix.loc[row_name, column_name])}
        for row_name in columns
        for column_name in columns
    ]
    return rows, {"columns": columns, "method": "pearson"}


def _missingness(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    total = max(1, len(frame))
    for name in frame.columns:
        missing = int(frame[name].isna().sum())
        rows.append({"column": str(name), "missing_count": missing, "missing_percent": missing * 100 / total, "observed_count": total - missing})
    rows.sort(key=lambda row: (-row["missing_count"], row["column"]))
    return rows, {"rows": int(len(frame))}


def _evaluation(training_state: dict[str, Any] | None) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    if not training_state:
        return [], {"available": False}, ["Holdout evaluation is unavailable until a completed run snapshot exists."]
    evaluation = training_state.get("evaluation")
    metrics = evaluation.get("metrics") if isinstance(evaluation, dict) else None
    if not isinstance(metrics, dict) or not metrics:
        metrics = training_state.get("final_test_metrics")
    if not isinstance(metrics, dict):
        return [], {"available": False}, ["The completed run did not persist structured holdout metrics."]
    rows = [
        {"metric": str(name), "value": _json_value(value)}
        for name, value in metrics.items()
        if isinstance(value, (int, float, np.number)) and np.isfinite(value)
    ]
    return rows, {"available": bool(rows), "method": evaluation.get("method") if isinstance(evaluation, dict) else None}, [] if rows else ["The completed run did not persist finite holdout metrics."]


def build_visualization(
    frame: pd.DataFrame,
    *,
    chart: str,
    x: str | None = None,
    y: str | None = None,
    group: str | None = None,
    bins: int = 24,
    limit: int = MAX_VISUALIZATION_ROWS,
    training_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one bounded chart payload from an already authorized dataframe."""
    if chart not in CHART_TYPES:
        raise ValueError(f"Unsupported visualization type: {chart}")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("The saved dataset is empty or invalid.")

    columns = [str(name) for name in frame.columns]
    x_name = _valid_column(frame, x)
    y_name = _valid_column(frame, y)
    group_name = _valid_column(frame, group)
    numeric = _numeric_columns(frame)
    limitations: list[str] = []

    if chart in {"histogram", "density", "box"}:
        x_name = x_name or (numeric[0] if numeric else None)
        if x_name is None or x_name not in numeric:
            raise ValueError("Select a numeric column for this chart.")
    if chart == "category_frequency":
        x_name = x_name or next((name for name in columns if name not in numeric), columns[0])
    if chart == "scatter":
        x_name = x_name or (numeric[0] if numeric else None)
        y_name = y_name or next((name for name in numeric if name != x_name), None)
        if x_name not in numeric or y_name not in numeric:
            raise ValueError("Select two numeric columns for a scatter plot.")
    if chart == "correlation" and not numeric:
        raise ValueError("No numeric columns are available for correlation.")

    if chart in {"histogram", "density"}:
        data, meta = _histogram(frame, x_name, bins)
    elif chart == "category_frequency":
        data, meta = _category_frequency(frame, x_name)
    elif chart == "box":
        data, meta = _box(frame, x_name, group_name)
    elif chart == "scatter":
        data, meta = _scatter(frame, x_name, y_name, group_name, limit)
    elif chart == "correlation":
        data, meta = _correlation(frame, x)
    elif chart == "missingness":
        data, meta = _missingness(frame)
    else:
        data, meta, limitations = _evaluation(training_state)

    if len(frame) > MAX_VISUALIZATION_ROWS and chart not in {"missingness", "correlation", "evaluation"}:
        limitations.append(f"Point-level data is bounded to {MAX_VISUALIZATION_ROWS:,} rows for responsiveness.")
    return {
        "row_count": int(len(frame)),
        "sample_count": int(min(len(frame), MAX_VISUALIZATION_ROWS)),
        "sampled": len(frame) > MAX_VISUALIZATION_ROWS,
        "chart_type": chart,
        "x": x_name,
        "y": y_name,
        "group": group_name,
        "data": data,
        "meta": meta,
        "limitations": limitations,
    }
