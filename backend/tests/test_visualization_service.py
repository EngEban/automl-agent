from __future__ import annotations

import pandas as pd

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
