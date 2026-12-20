from __future__ import annotations

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex

from app.core import eda
from app.core.eda import run_eda
from app.core.report_generator import BRAND, CHART_PALETTE


def test_eda_uses_the_resolved_task_type_for_numeric_classification_target():
    frame = pd.DataFrame({
        "measurement": [float(index) for index in range(30)],
        "class_code": [0, 1] * 15,
    })

    result = run_eda(frame, target="class_code", task_type="classification")

    assert result["summary"]["task_type"] == "classification"
    target = result["summary"]["profile"]["target_info"]
    assert target["class_count"] == 2
    assert target["task_type"] == "classification"
    assert target["is_imbalanced"] is False
    assert result["figures"].get("target")


def test_missing_value_chart_uses_carbon_and_citrus_colors(monkeypatch):
    captured = {}

    def capture_figure(fig):
        axis = fig.axes[0]
        captured["bar_colors"] = [to_hex(patch.get_facecolor()) for patch in axis.patches]
        captured["axes_facecolor"] = to_hex(axis.get_facecolor())
        captured["label_color"] = axis.xaxis.label.get_color()
        plt.close(fig)
        return "figure-data"

    monkeypatch.setattr(eda, "_to_b64", capture_figure)
    result = eda._plot_missing(pd.DataFrame({"feature": [1.0, None, 2.0]}))

    assert result == "figure-data"
    assert captured["bar_colors"] == [CHART_PALETTE[0].lower()]
    assert captured["axes_facecolor"] == "#ffffff"
    assert captured["label_color"] == BRAND["muted"]
