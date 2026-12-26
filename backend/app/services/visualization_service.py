"""Bounded, deterministic visualization aggregations for the Results workspace."""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm, t as student_t

MAX_VISUALIZATION_ROWS = 2_000
MAX_DENSITY_ROWS = 10_000
MAX_DENSITY_POINTS = 120
MAX_CORRELATION_ROWS = 100_000
MAX_CORRELATION_COLUMNS = 12
MAX_VISUALIZATION_COLUMNS = 100
MAX_CATEGORIES = 24
MAX_OUTLIERS_PER_GROUP = 100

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
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def column_summaries(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return at most 100 columns of metadata; never include raw rows."""
    result: list[dict[str, Any]] = []
    for name in list(frame.columns)[:MAX_VISUALIZATION_COLUMNS]:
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
    return [
        str(name)
        for name in list(frame.columns)[:MAX_VISUALIZATION_COLUMNS]
        if pd.api.types.is_numeric_dtype(frame[name])
        and not pd.api.types.is_bool_dtype(frame[name])
    ]


def _finite_values(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def _sample(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    bounded_limit = max(1, min(int(limit), MAX_VISUALIZATION_ROWS))
    if len(frame) <= bounded_limit:
        return frame.copy()
    return frame.sample(n=bounded_limit, random_state=42)


def _validated_range(lower: float | None, upper: float | None, label: str) -> None:
    if lower is not None and not math.isfinite(float(lower)):
        raise ValueError(f"The {label} range bounds must be finite numbers.")
    if upper is not None and not math.isfinite(float(upper)):
        raise ValueError(f"The {label} range bounds must be finite numbers.")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(f"The {label} range minimum cannot exceed its maximum.")


def _filter_range(
    values: pd.Series,
    lower: float | None,
    upper: float | None,
) -> pd.Series:
    filtered = values
    if lower is not None:
        filtered = filtered[filtered >= lower]
    if upper is not None:
        filtered = filtered[filtered <= upper]
    return filtered


def _summary(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {"n": 0, "mean": None, "standard_deviation": None}
    standard_deviation = float(np.std(array, ddof=1)) if array.size >= 2 else None
    return {
        "n": int(array.size),
        "mean": _json_value(float(np.mean(array))),
        "standard_deviation": _json_value(standard_deviation),
    }


def _mean_ci_95(values: np.ndarray) -> dict[str, float] | None:
    if values.size < 2:
        return None
    standard_deviation = float(np.std(values, ddof=1))
    if not math.isfinite(standard_deviation) or standard_deviation <= 0:
        return None
    margin = float(student_t.ppf(0.975, df=values.size - 1)) * standard_deviation / math.sqrt(values.size)
    mean = float(np.mean(values))
    return {"lower": mean - margin, "upper": mean + margin}


def _histogram(
    values: np.ndarray,
    bins: int,
    bin_width: float | None,
    mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    statistics = _summary(values)
    if values.size == 0:
        return [], {
            "count": 0,
            "histogram_mode": mode,
            "statistics": statistics,
            "message": "The selected range contains no finite numeric values.",
        }

    if bin_width is not None:
        if not math.isfinite(float(bin_width)) or bin_width <= 0:
            raise ValueError("Bin width must be a positive finite number.")
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        minimum_index = minimum / bin_width
        maximum_index = maximum / bin_width
        if not math.isfinite(minimum_index) or not math.isfinite(maximum_index):
            raise ValueError("The selected bin width is too small for the value range.")
        start_index = math.floor(minimum_index)
        end_index = math.ceil(maximum_index)
        if end_index <= start_index:
            end_index = start_index + 1
        bin_count = end_index - start_index
        if bin_count > 80:
            raise ValueError("The selected bin width would create more than 80 bins. Increase the bin width.")
        edge_values = [index * bin_width for index in range(start_index, end_index + 1)]
        if any(not math.isfinite(edge) for edge in edge_values) or any(right <= left for left, right in zip(edge_values, edge_values[1:], strict=False)):
            raise ValueError("The selected bin width cannot be represented at this value range.")
        edges = np.asarray(edge_values, dtype=float)
    else:
        bounded_bins = max(5, min(int(bins), 80))
        counts, edges = np.histogram(values, bins=bounded_bins)

    if bin_width is not None:
        counts, edges = np.histogram(values, bins=edges)
    widths = np.diff(edges)
    densities = counts / (values.size * widths)
    rows = [
        {
            "bin_start": _json_value(edges[index]),
            "bin_end": _json_value(edges[index + 1]),
            "count": int(counts[index]),
            "density": _json_value(densities[index]),
            "label": f"{edges[index]:.4g}–{edges[index + 1]:.4g}",
        }
        for index in range(len(counts))
    ]
    return rows, {
        "count": int(values.size),
        "bins": int(len(counts)),
        "bin_width": _json_value(float(widths[0])) if widths.size and np.allclose(widths, widths[0]) else None,
        "histogram_mode": mode,
        "area": _json_value(float(np.sum(densities * widths))),
        "statistics": statistics,
    }


def _density(values: np.ndarray, fit: str) -> tuple[list[dict[str, Any]], dict[str, Any], bool, int]:
    statistics = _summary(values)
    ci = _mean_ci_95(values)
    statistics["mean_ci_95"] = ci
    if values.size < 2:
        return [], {"statistics": statistics, "message": "At least two finite observations are required for density estimation."}, False, int(values.size)
    if float(np.std(values, ddof=1)) <= 0:
        return [], {"statistics": statistics, "message": "Density is undefined for a constant column."}, False, int(values.size)

    kde_values = values
    sampled = values.size > MAX_DENSITY_ROWS
    if sampled:
        rng = np.random.default_rng(42)
        indices = rng.choice(values.size, size=MAX_DENSITY_ROWS, replace=False)
        kde_values = values[indices]

    try:
        kde = gaussian_kde(kde_values, bw_method="scott")
        bandwidth = float(math.sqrt(kde.covariance[0, 0]))
        domain_min = float(np.min(kde_values)) - (3 * bandwidth)
        domain_max = float(np.max(kde_values)) + (3 * bandwidth)
        grid = np.linspace(domain_min, domain_max, MAX_DENSITY_POINTS)
        estimated = kde(grid)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return [], {
            "statistics": statistics,
            "message": "Density could not be estimated from the selected observations.",
            "error_type": type(exc).__name__,
        }, sampled, int(kde_values.size)

    normal_values = norm.pdf(grid, loc=float(np.mean(values)), scale=float(np.std(values, ddof=1))) if fit == "normal" else None
    rows = []
    for index, value in enumerate(grid):
        row = {"x": _json_value(value), "density": _json_value(estimated[index])}
        if normal_values is not None:
            row["normal_density"] = _json_value(normal_values[index])
        rows.append(row)
    return rows, {
        "estimator": "gaussian_kde_scott",
        "fit": fit,
        "area": _json_value(float(np.trapz(estimated, grid))),
        "sampled": sampled,
        "kde_sample_count": int(kde_values.size),
        "statistics": statistics,
    }, sampled, int(kde_values.size)


def _category_frequency(frame: pd.DataFrame, column: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    series = frame[column].astype("object").where(frame[column].notna(), "<missing>").astype(str)
    counts = series.value_counts(dropna=False).head(MAX_CATEGORIES)
    total = int(len(series))
    rows = [
        {"category": str(category), "count": int(count), "percent": float(count * 100 / total)}
        for category, count in counts.items()
    ] if total else []
    truncated = int(series.nunique() > len(rows))
    return rows, {"total": total, "returned_categories": len(rows), "truncated": truncated}


def _box(frame: pd.DataFrame, column: str, group: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    numeric = _finite_values(frame[column])
    statistics = _summary(numeric.to_numpy(dtype=float))
    if group:
        group_values = frame[group].astype("object").where(frame[group].notna(), "<missing>").astype(str)
        groups = list(group_values.value_counts().head(MAX_CATEGORIES).index)
        grouped = [
            (str(label), _finite_values(frame.loc[group_values == label, column]).to_numpy(dtype=float))
            for label in groups
        ]
        omitted_groups = max(0, int(group_values.nunique() - len(groups)))
    else:
        grouped = [("All rows", numeric.to_numpy(dtype=float))]
        omitted_groups = 0

    rows: list[dict[str, Any]] = []
    outliers_sampled = False
    for label, values in grouped:
        if values.size == 0:
            continue
        q1, median, q3 = np.percentile(values, [25, 50, 75], method="linear")
        iqr = q3 - q1
        lower_fence = q1 - (1.5 * iqr)
        upper_fence = q3 + (1.5 * iqr)
        inliers = values[(values >= lower_fence) & (values <= upper_fence)]
        outliers = values[(values < lower_fence) | (values > upper_fence)]
        outlier_values = outliers[:MAX_OUTLIERS_PER_GROUP]
        group_outliers_sampled = outliers.size > len(outlier_values)
        outliers_sampled = outliers_sampled or group_outliers_sampled
        rows.append(
            {
                "group": label,
                "min": _json_value(float(np.min(values))),
                "q1": _json_value(float(q1)),
                "median": _json_value(float(median)),
                "q3": _json_value(float(q3)),
                "max": _json_value(float(np.max(values))),
                "lower_whisker": _json_value(float(np.min(inliers))) if inliers.size else None,
                "upper_whisker": _json_value(float(np.max(inliers))) if inliers.size else None,
                "outlier_count": int(outliers.size),
                "outliers": [_json_value(float(value)) for value in outlier_values],
                "outliers_sampled": bool(group_outliers_sampled),
                "count": int(values.size),
            }
        )
    return rows, {
        "groups": len(rows),
        "grouped_by": group,
        "quartile_method": "linear",
        "whisker_rule": "1.5*IQR",
        "statistics": statistics,
        "omitted_groups": omitted_groups,
        "outliers_sampled": outliers_sampled,
    }


def _pair_correlation(left: np.ndarray, right: np.ndarray) -> tuple[float | None, str | None]:
    if left.size < 3:
        return None, "insufficient_observations"
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return None, "constant_column"
    value = float(np.corrcoef(left, right)[0, 1])
    return (_json_value(value), None) if math.isfinite(value) else (None, "insufficient_observations")


def _correlation(
    frame: pd.DataFrame,
    requested: list[str] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    numeric = _numeric_columns(frame)
    chosen = list(dict.fromkeys(numeric if requested is None else requested))
    invalid = [name for name in chosen if name not in numeric]
    if invalid:
        raise ValueError("Correlation requires numeric columns. Invalid features: " + ", ".join(invalid[:5]))
    columns = chosen[:MAX_CORRELATION_COLUMNS]
    if len(columns) < 2:
        return [], {"columns": columns, "message": "Select at least two numeric columns for correlation."}, False

    numeric_frame = pd.DataFrame({column: _finite_values(frame[column]) for column in columns}, index=frame.index)
    sampled = len(numeric_frame) > MAX_CORRELATION_ROWS
    if sampled:
        numeric_frame = numeric_frame.sample(n=MAX_CORRELATION_ROWS, random_state=42)
    rows = []
    for row_name in columns:
        for column_name in columns:
            valid = numeric_frame[row_name].notna() & numeric_frame[column_name].notna()
            left = numeric_frame.loc[valid, row_name].to_numpy(dtype=float)
            right = numeric_frame.loc[valid, column_name].to_numpy(dtype=float)
            value, reason = _pair_correlation(left, right)
            rows.append(
                {
                    "row": row_name,
                    "column": column_name,
                    "value": value,
                    "valid_count": int(left.size),
                    "reason": reason,
                }
            )
    return rows, {
        "columns": columns,
        "method": "pearson",
        "columns_limited": len(chosen) > MAX_CORRELATION_COLUMNS,
        "available_numeric_column_count": len(numeric),
        "sampled": sampled,
        "sample_count": int(len(numeric_frame)),
        "source_row_count": int(len(frame)),
        "feature_limit": MAX_CORRELATION_COLUMNS,
    }, sampled


def _missingness(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    total = max(1, len(frame))
    for name in list(frame.columns)[:MAX_VISUALIZATION_COLUMNS]:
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
    size: str | None = None,
    bins: int = 24,
    bin_width: float | None = None,
    histogram_mode: str = "count",
    value_min: float | None = None,
    value_max: float | None = None,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    group_a: str | None = None,
    group_b: str | None = None,
    fit: str = "none",
    limit: int = MAX_VISUALIZATION_ROWS,
    features: list[str] | None = None,
    training_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one bounded chart payload from an already authorized dataframe."""
    if chart not in CHART_TYPES:
        raise ValueError(f"Unsupported visualization type: {chart}")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("The saved dataset is empty or invalid.")
    if histogram_mode not in {"count", "density"}:
        raise ValueError("Histogram mode must be count or density.")
    if fit not in {"none", "normal"}:
        raise ValueError("Density fit must be none or normal.")
    if limit < 1:
        raise ValueError("The point limit must be positive.")

    _validated_range(value_min, value_max, "value")
    _validated_range(x_min, x_max, "X")
    _validated_range(y_min, y_max, "Y")

    columns = [str(name) for name in list(frame.columns)[:MAX_VISUALIZATION_COLUMNS]]
    x_name = _valid_column(frame, x)
    y_name = _valid_column(frame, y)
    group_name = _valid_column(frame, group)
    size_name = _valid_column(frame, size)
    numeric = _numeric_columns(frame)
    limitations: list[str] = []
    sampled = False
    sample_count = int(len(frame))

    if x is not None and x_name is None and chart != "correlation":
        raise ValueError("The selected X feature is not available in this dataset.")
    if y is not None and y_name is None:
        raise ValueError("The selected Y feature is not available in this dataset.")
    if group is not None and group_name is None:
        raise ValueError("The selected color/group feature is not available in this dataset.")
    if size is not None and size_name is None:
        raise ValueError("The selected point-size feature is not available in this dataset.")

    if len(frame.columns) > MAX_VISUALIZATION_COLUMNS:
        limitations.append(f"Feature selection is limited to the first {MAX_VISUALIZATION_COLUMNS} columns.")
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
        if size_name is not None and size_name not in numeric:
            raise ValueError("Point size must use a numeric column.")
        if bool(group_a) != bool(group_b):
            raise ValueError("Choose both A and B categories for comparison.")
        if group_a and group_b:
            if not group_name:
                raise ValueError("Select a categorical color column before choosing A and B groups.")
            if group_name in numeric or group_a == group_b:
                raise ValueError("A/B comparison requires two distinct categories in a categorical column.")
    if chart == "correlation" and not numeric:
        raise ValueError("No numeric columns are available for correlation.")

    if chart in {"histogram", "density"}:
        values = _filter_range(_finite_values(frame[x_name]), value_min, value_max).to_numpy(dtype=float)
        if chart == "histogram":
            data, meta = _histogram(values, bins, bin_width, histogram_mode)
            sample_count = int(values.size)
            if values.size == 0:
                limitations.append(meta["message"])
        else:
            data, meta, sampled, sample_count = _density(values, fit)
            if sampled:
                limitations.append(f"Density is estimated from a deterministic sample of {MAX_DENSITY_ROWS:,} of {values.size:,} filtered observations.")
            if not data and meta.get("message"):
                limitations.append(meta["message"])
    elif chart == "category_frequency":
        data, meta = _category_frequency(frame, x_name)
        sample_count = int(meta["total"])
        if meta["truncated"]:
            limitations.append(f"Only the top {MAX_CATEGORIES} categories are shown.")
    elif chart == "box":
        data, meta = _box(frame, x_name, group_name)
        sample_count = int(meta["statistics"]["n"])
        if meta["omitted_groups"]:
            limitations.append(f"Only the top {MAX_CATEGORIES} groups are shown.")
        if meta["outliers_sampled"]:
            limitations.append(f"At most {MAX_OUTLIERS_PER_GROUP} outlier marks are shown per group; the outlier count remains exact.")
    elif chart == "scatter":
        selected = list(dict.fromkeys([x_name, y_name] + ([group_name] if group_name else []) + ([size_name] if size_name else [])))
        working = frame[selected].copy()
        if group_name:
            available_group_labels = frame[group_name].astype("object").where(frame[group_name].notna(), "<missing>").astype(str)
            group_categories = list(available_group_labels.value_counts().head(MAX_CATEGORIES).index)
            group_categories_truncated = int(available_group_labels.nunique() > len(group_categories))
            group_label_column = "__melyron_group_label__"
            while group_label_column in working.columns:
                group_label_column += "_"
            working[group_label_column] = working[group_name].astype("object").where(working[group_name].notna(), "<missing>").astype(str)
        else:
            group_categories = []
            group_categories_truncated = 0
            group_label_column = None
        working[x_name] = _finite_values(working[x_name])
        working[y_name] = _finite_values(working[y_name])
        if size_name:
            working[size_name] = _finite_values(working[size_name])
        working = working.dropna(subset=[x_name, y_name])
        range_mask = pd.Series(True, index=working.index)
        if x_min is not None:
            range_mask &= working[x_name] >= x_min
        if x_max is not None:
            range_mask &= working[x_name] <= x_max
        if y_min is not None:
            range_mask &= working[y_name] >= y_min
        if y_max is not None:
            range_mask &= working[y_name] <= y_max
        working = working[range_mask]
        if group_a and group_b and group_label_column:
            working = working[working[group_label_column].isin([group_a, group_b])]

        group_statistics: dict[str, Any] = {}
        group_labels = working[group_label_column] if group_label_column else pd.Series("All rows", index=working.index)
        x_values = working[x_name].to_numpy(dtype=float)
        y_values = working[y_name].to_numpy(dtype=float)
        if group_name:
            visible_group_labels = list(group_labels.value_counts().head(MAX_CATEGORIES).index)
        else:
            visible_group_labels = ["All rows"]
        for label in visible_group_labels:
            mask = group_labels.to_numpy() == label
            group_x, group_y = x_values[mask], y_values[mask]
            coefficient, reason = _pair_correlation(group_x, group_y)
            group_statistics[str(label)] = {"n": int(group_x.size), "correlation": coefficient, "correlation_reason": reason}
        point_count = len(working)
        sampled_frame = _sample(working, min(int(limit), MAX_VISUALIZATION_ROWS))
        data = []
        for record in sampled_frame.to_dict(orient="records"):
            color_value = record.get(group_name) if group_name else None
            group_label = record[group_label_column] if group_label_column else "All rows"
            row = {
                "x": _json_value(record[x_name]),
                "y": _json_value(record[y_name]),
                "group": str(group_label),
                "color": _json_value(color_value),
            }
            if size_name:
                row["size"] = _json_value(record[size_name])
            data.append(row)
        x_summary, y_summary = _summary(x_values), _summary(y_values)
        meta = {
            "points": len(data),
            "points_before_sampling": int(point_count),
            "max_points": min(int(limit), MAX_VISUALIZATION_ROWS),
            "sampled": point_count > len(data),
            "statistics": {
                "n": int(point_count),
                "x_mean": x_summary["mean"],
                "x_standard_deviation": x_summary["standard_deviation"],
                "y_mean": y_summary["mean"],
                "y_standard_deviation": y_summary["standard_deviation"],
            },
            "group_statistics": group_statistics,
            "group_categories": group_categories,
            "group_categories_truncated": group_categories_truncated,
            "comparison": {"group_a": group_a, "group_b": group_b} if group_a and group_b else None,
            "color_kind": _column_kind(frame[group_name]) if group_name else None,
        }
        sample_count = len(data)
        sampled = bool(meta["sampled"])
        if sampled:
            limitations.append(f"Scatter points are limited to {len(data):,} of {point_count:,} filtered observations for responsiveness.")
        if meta["group_categories_truncated"]:
            limitations.append(f"A/B comparison options are limited to the top {MAX_CATEGORIES} categories.")
    elif chart == "correlation":
        requested = features
        if requested is None and x:
            requested = [item.strip() for item in x.split(",") if item.strip()]
        data, meta, sampled = _correlation(frame, requested)
        sample_count = int(meta.get("sample_count", len(frame)))
        if len(meta.get("columns", [])) < 2:
            limitations.append(meta.get("message", "At least two numeric columns are required for correlation."))
        if meta.get("columns_limited"):
            limitations.append(f"Correlation is limited to {MAX_CORRELATION_COLUMNS} selected numeric features.")
        if sampled:
            limitations.append(f"Correlation uses a deterministic sample of {MAX_CORRELATION_ROWS:,} of {len(frame):,} rows.")
    elif chart == "missingness":
        data, meta = _missingness(frame)
        sample_count = int(len(frame))
    else:
        data, meta, evaluation_limitations = _evaluation(training_state)
        limitations.extend(evaluation_limitations)
        sample_count = 0

    return {
        "row_count": int(len(frame)),
        "sample_count": int(sample_count),
        "sampled": bool(sampled),
        "chart_type": chart,
        "x": x_name,
        "y": y_name,
        "group": group_name,
        "size": size_name,
        "data": data,
        "meta": meta,
        "limitations": list(dict.fromkeys(limitations)),
    }
