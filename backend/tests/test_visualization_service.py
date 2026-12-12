from __future__ import annotations

import math

import pandas as pd
import pytest

from app.services.visualization_service import build_visualization, column_summaries


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20, 21, 22, 23, 24, 25],
            "score": [0.1, 0.2, 0.3, 0.5, 0.8, 0.9],
            "segment": ["a", "a", "b", "b", "b", "c"],
        }
    )


def test_column_summaries_and_histogram_are_bounded_and_typed() -> None:
    frame = _frame()

    columns = column_summaries(frame)
    histogram = build_visualization(frame, chart="histogram", x="age", bins=5)

    assert columns[0] == {
        "name": "age",
        "dtype": "int64",
        "kind": "numeric",
        "missing_count": 0,
        "unique_count": 6,
    }
    assert histogram["chart_type"] == "histogram"
    assert sum(row["count"] for row in histogram["data"]) == len(frame)
    assert histogram["sampled"] is False


def test_category_scatter_box_and_correlation_use_real_values() -> None:
    frame = _frame()

    category = build_visualization(frame, chart="category_frequency", x="segment")
    scatter = build_visualization(frame, chart="scatter", x="age", y="score", group="segment")
    box = build_visualization(frame, chart="box", x="score", group="segment")
    correlation = build_visualization(frame, chart="correlation", x="age,score")

    assert category["data"][0]["category"] == "b"
    assert len(scatter["data"]) == len(frame)
    assert {row["group"] for row in scatter["data"]} == {"a", "b", "c"}
    assert {row["group"] for row in box["data"]} == {"a", "b", "c"}
    assert len(correlation["data"]) == 4
    assert correlation["meta"]["method"] == "pearson"


def test_evaluation_chart_reports_unavailable_without_persisted_metrics() -> None:
    result = build_visualization(_frame(), chart="evaluation")

    assert result["data"] == []
    assert result["meta"]["available"] is False
    assert result["limitations"]


def test_evaluation_chart_only_uses_finite_backend_metrics() -> None:
    result = build_visualization(
        _frame(),
        chart="evaluation",
        training_state={
            "evaluation": {"method": "holdout", "metrics": {"RMSE": 1.2, "broken": "n/a"}},
        },
    )

    assert result["data"] == [{"metric": "RMSE", "value": 1.2}]
    assert result["meta"] == {"available": True, "method": "holdout"}


def test_histogram_count_density_and_inclusive_range_are_consistent() -> None:
    frame = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0, 4.0, None]})

    counted = build_visualization(
        frame,
        chart="histogram",
        x="value",
        bins=4,
        value_min=1.0,
        value_max=3.0,
        histogram_mode="count",
    )
    density = build_visualization(
        frame,
        chart="histogram",
        x="value",
        bin_width=1.0,
        value_min=1.0,
        value_max=3.0,
        histogram_mode="density",
    )

    assert sum(row["count"] for row in counted["data"]) == 3
    assert counted["meta"]["statistics"]["n"] == 3
    assert counted["meta"]["statistics"]["mean"] == 2
    assert sum(row["count"] for row in density["data"]) == 3
    assert math.isclose(
        sum(row["density"] * (row["bin_end"] - row["bin_start"]) for row in density["data"]),
        1.0,
    )
    assert density["meta"]["histogram_mode"] == "density"


def test_histogram_rejects_bin_width_that_overflows_float_range() -> None:
    frame = pd.DataFrame({"value": [1.0e150, 1.0e150]})

    with pytest.raises(ValueError, match="too small"):
        build_visualization(frame, chart="histogram", x="value", bin_width=1.0e-308)


@pytest.mark.parametrize(
    ("value_min", "value_max"),
    [(3.0, 1.0), (float("nan"), 3.0), (1.0, float("inf"))],
)
def test_histogram_rejects_invalid_value_ranges(value_min: float, value_max: float) -> None:
    with pytest.raises(ValueError, match="range"):
        build_visualization(
            pd.DataFrame({"value": [1.0, 2.0, 3.0]}),
            chart="histogram",
            x="value",
            value_min=value_min,
            value_max=value_max,
        )


def test_density_is_kde_with_optional_normal_fit_and_valid_mean_interval() -> None:
    frame = pd.DataFrame({"value": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]})

    fitted = build_visualization(frame, chart="density", x="value", fit="normal")
    unfitted = build_visualization(frame, chart="density", x="value", fit="none")

    assert len(fitted["data"]) == 120
    assert all(row["density"] >= 0 for row in fitted["data"])
    assert any(row.get("normal_density") is not None for row in fitted["data"])
    assert all("normal_density" not in row for row in unfitted["data"])
    assert fitted["meta"]["statistics"]["n"] == 7
    assert fitted["meta"]["statistics"]["mean_ci_95"] is not None
    assert fitted["meta"]["estimator"] == "gaussian_kde_scott"
    assert fitted["meta"]["area"] == pytest.approx(1.0, abs=0.03)


def test_density_rejects_constant_or_insufficient_values_without_fake_curve() -> None:
    constant = build_visualization(pd.DataFrame({"value": [2.0] * 5}), chart="density", x="value", fit="normal")
    missing = build_visualization(pd.DataFrame({"value": [float("nan"), float("nan")]}), chart="density", x="value")

    assert constant["data"] == []
    assert constant["meta"]["statistics"]["mean_ci_95"] is None
    assert "constant" in constant["meta"]["message"].lower()
    assert missing["data"] == []
    assert missing["meta"]["statistics"]["n"] == 0
    assert missing["meta"]["statistics"]["mean_ci_95"] is None


def test_density_sampling_limit_is_reported() -> None:
    frame = pd.DataFrame({"value": range(10_001)})

    result = build_visualization(frame, chart="density", x="value")

    assert result["sampled"] is True
    assert result["sample_count"] == 10_000
    assert result["meta"]["kde_sample_count"] == 10_000
    assert any("10,000" in item for item in result["limitations"])


def test_scatter_filters_encodes_color_and_size_and_compares_two_categories() -> None:
    frame = pd.DataFrame(
        {
            "x": [0, 1, 2, 3, 4, 5],
            "y": [0, 2, 4, 3, 6, 9],
            "segment": ["A", "A", "A", "B", "B", "B"],
            "weight": [1, 2, 3, 4, 5, 6],
        }
    )

    result = build_visualization(
        frame,
        chart="scatter",
        x="x",
        y="y",
        group="segment",
        size="weight",
        x_min=1,
        x_max=5,
        y_min=2,
        y_max=9,
        group_a="A",
        group_b="B",
    )

    assert len(result["data"]) == 5
    assert {row["group"] for row in result["data"]} == {"A", "B"}
    assert all(row["color"] in {"A", "B"} for row in result["data"])
    assert all(row["size"] is not None for row in result["data"])
    assert {key: value["n"] for key, value in result["meta"]["group_statistics"].items()} == {"A": 2, "B": 3}
    assert result["meta"]["statistics"]["n"] == 5


def test_scatter_sampling_is_bounded_and_disclosed() -> None:
    frame = pd.DataFrame({"x": range(2505), "y": range(2505)})

    result = build_visualization(frame, chart="scatter", x="x", y="y", limit=2000)

    assert len(result["data"]) == 2000
    assert result["sampled"] is True
    assert result["sample_count"] == 2000
    assert result["meta"]["points_before_sampling"] == 2505
    assert any("2,000" in item for item in result["limitations"])


def test_scatter_keeps_numeric_axes_when_the_same_feature_is_used_for_color() -> None:
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [3, 2, 1]})

    result = build_visualization(frame, chart="scatter", x="x", y="y", group="x")

    assert [row["x"] for row in result["data"]] == [1, 2, 3]
    assert [row["color"] for row in result["data"]] == [1, 2, 3]


def test_box_plot_uses_linear_quartiles_observed_whiskers_and_tukey_outliers() -> None:
    result = build_visualization(
        pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0]}),
        chart="box",
        x="value",
    )
    box = result["data"][0]

    assert box["q1"] == pytest.approx(2.25)
    assert box["median"] == pytest.approx(3.5)
    assert box["q3"] == pytest.approx(4.75)
    assert box["lower_whisker"] == 1.0
    assert box["upper_whisker"] == 5.0
    assert box["outlier_count"] == 1
    assert box["outliers"] == [100.0]
    assert result["meta"]["quartile_method"] == "linear"
    assert result["meta"]["whisker_rule"] == "1.5*IQR"


def test_box_plot_bounds_outlier_marks_but_keeps_the_exact_outlier_count() -> None:
    frame = pd.DataFrame({"value": [0.0] * 900 + [1000.0] * 150})

    result = build_visualization(frame, chart="box", x="value")

    assert result["data"][0]["outlier_count"] == 150
    assert len(result["data"][0]["outliers"]) == 100
    assert result["data"][0]["outliers_sampled"] is True
    assert result["meta"]["outliers_sampled"] is True
    assert any("outlier marks" in item for item in result["limitations"])


def test_correlations_use_pairwise_finite_rows_and_mark_invalid_pairs_unavailable() -> None:
    frame = pd.DataFrame(
        {
            "left": [1, 2, None, 4, 5],
            "right": [2, 4, 3, None, 10],
            "constant": [1, 1, 1, 1, 1],
            "short": [2, 3, None, None, None],
        }
    )

    result = build_visualization(frame, chart="correlation", features=["left", "right", "constant", "short"])
    cells = {(row["row"], row["column"]): row for row in result["data"]}

    assert cells[("left", "right")]["value"] == pytest.approx(1.0)
    assert cells[("left", "right")]["valid_count"] == 3
    assert cells[("left", "constant")]["value"] is None
    assert cells[("left", "constant")]["reason"] == "constant_column"
    assert cells[("left", "short")]["value"] is None
    assert cells[("left", "short")]["valid_count"] == 2
    assert cells[("left", "short")]["reason"] == "insufficient_observations"


def test_correlation_is_capped_and_empty_or_invalid_chart_inputs_are_explicit() -> None:
    frame = pd.DataFrame({f"x{index}": [1, 2, 3, 4] for index in range(15)})

    limited = build_visualization(frame, chart="correlation", features=list(frame.columns))
    limited_defaults = build_visualization(frame, chart="correlation")
    empty = build_visualization(pd.DataFrame({"x": [float("nan"), float("nan")]}), chart="histogram", x="x")
    with pytest.raises(ValueError, match="not available"):
        build_visualization(frame, chart="scatter", x="x0", y="missing")
    with pytest.raises(ValueError, match="empty"):
        build_visualization(pd.DataFrame(), chart="histogram")

    assert len(limited["meta"]["columns"]) == 12
    assert any("12" in item for item in limited["limitations"])
    assert any("12" in item for item in limited_defaults["limitations"])
    assert empty["data"] == []
    assert empty["meta"]["statistics"]["n"] == 0


def test_correlation_empty_feature_selection_does_not_fall_back_to_every_numeric_column() -> None:
    frame = pd.DataFrame({"left": [1, 2, 3], "right": [3, 2, 1]})

    result = build_visualization(frame, chart="correlation", features=[])

    assert result["data"] == []
    assert result["meta"]["columns"] == []
    assert "at least two" in result["meta"]["message"].lower()


def test_scatter_limits_category_options_and_discloses_truncation() -> None:
    frame = pd.DataFrame({
        "x": range(30),
        "y": range(30),
        "segment": [f"group-{index}" for index in range(30)],
    })

    result = build_visualization(frame, chart="scatter", x="x", y="y", group="segment")

    assert len(result["meta"]["group_categories"]) == 24
    assert result["meta"]["group_categories_truncated"] == 1
    assert any("top 24 categories" in item for item in result["limitations"])


def test_correlation_uses_a_deterministic_row_cap() -> None:
    frame = pd.DataFrame({"left": range(100_001), "right": range(100_001)})

    result = build_visualization(frame, chart="correlation", features=["left", "right"])

    assert result["sampled"] is True
    assert result["sample_count"] == 100_000
    assert result["meta"]["sampled"] is True
    assert any("100,000" in item for item in result["limitations"])


def test_visualization_column_metadata_is_capped_and_disclosed() -> None:
    frame = pd.DataFrame({f"feature-{index}": [1.0, 2.0] for index in range(101)})

    result = build_visualization(frame, chart="histogram", x="feature-0")

    assert len(column_summaries(frame)) == 100
    assert any("first 100 columns" in item for item in result["limitations"])
