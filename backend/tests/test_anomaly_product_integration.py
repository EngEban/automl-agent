"""Focused anomaly report and notebook integration coverage."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from app.core import model_catalog, report_generator
from app.core.artifact_manifest import build_model_manifest
from app.core.code_generator import generate_anomaly_notebook
from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.services.execution_configuration import validate_targetless_execution_configuration


def _anomaly_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "signal": [0.0, 0.2, 0.3, 0.4, 0.5, 4.5, 5.0, 5.5],
        "aux": [1.0, 1.2, 1.3, 1.4, 1.5, 4.5, 5.0, 5.5],
        "ground_truth": ["normal"] * 6 + ["anomaly"] * 2,
    })


def _configuration(estimator_id: str, parameters: dict, novelty: bool | None = None):
    frame = _anomaly_frame()
    selected = dict(parameters)
    if novelty is not None:
        selected["novelty"] = novelty
    return validate_targetless_execution_configuration(
        "notebook-session",
        TargetlessExecutionOptions(
            operation_kind="targetless",
            task_type="anomaly_detection",
            estimator_id=estimator_id,
            feature_columns=["signal", "aux"],
            evaluation_target_column="ground_truth",
            evaluation_anomaly_label_value="anomaly",
            estimator_parameters=selected,
        ),
        frame,
    )


def _payload(*, with_evaluation: bool = False):
    anomaly = {
        "processed_rows": 8,
        "detected_anomaly_count": 2,
        "inlier_count": 6,
        "anomaly_percentage": 25.0,
        "normal_anomalous_distribution": {"inlier": 6, "anomaly": 2},
        "raw_score_method": "score_samples",
        "raw_score_direction": "lower_is_more_anomalous",
        "raw_score_summary": {"min": -0.8, "max": -0.1, "mean": -0.4, "std": 0.2},
        "score_quantiles": {"p50": 0.4, "p95": 0.75},
        "threshold": {
            "available": True,
            "raw_threshold": -0.5,
            "anomaly_score_threshold": 0.5,
            "threshold_method": "fitted_offset",
            "threshold_source": "offset_",
        },
        "diagnostics": {"tree_count": 25},
        "fitted_row_outputs_available": True,
        "novelty": None,
    }
    if with_evaluation:
        anomaly.update({
            "evaluation_target_column": "ground_truth",
            "evaluation_anomaly_label_value": "anomaly",
            "external_evaluation": {
                "status": "completed",
                "data_scope": "in_sample_fitted_rows",
                "evaluated_rows": 8,
                "excluded_rows": 0,
                "metrics": {"precision": 0.8, "recall": 0.9, "f1": 0.84, "confusion_matrix": [[5, 1], [0, 2]]},
                "warnings": [],
            },
        })
    return {
        "dataset_name": "observations.csv",
        "dataset": {
            "input_rows": 8,
            "processed_rows": 8,
            "input_columns": 3,
            "selected_features": ["signal", "aux"],
            "selected_feature_count": 2,
            "missing_values": 0,
            "source_row_scope": "full_source",
            "source_row_count": 8,
        },
        "estimator": {
            "display_name": "Isolation Forest",
            "estimator_id": "anomaly_detection.isolation_forest",
            "parameters": {"n_estimators": 25, "contamination": 0.1},
        },
        "preprocessing": {
            "method": "Melyron IntelligentPreprocessor",
            "configuration": {"scaling": "none"},
            "representation": "dense",
            "output_feature_count": 2,
        },
        "anomaly": anomaly,
        "new_row_operations": ["predict", "score_samples", "decision_function"],
        "duration_seconds": 1.25,
        "resources": {"retained_anomaly_output_bytes": 192},
        "warnings": [],
        "limitations": ["Scores are not probabilities."],
    }


def test_anomaly_report_has_anomaly_sections_without_supervised_or_clustering_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator.settings, "REPORT_DIR", tmp_path)
    captured = []

    def render_pdf(html, output_path, *, report_label, reference):
        assert report_label == "Anomaly detection report"
        assert reference == "anomaly-report-run"
        captured.append(html)
        output_path.write_bytes(b"%PDF-anomaly")

    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", render_pdf)
    pdf_path, html_path = report_generator.generate_anomaly_report("anomaly-report-run", _payload())
    html = html_path.read_text(encoding="utf-8")

    assert pdf_path.is_file()
    assert "--chart-1: #D8691A" in html
    assert 'class="banner"' in html
    assert "Anomaly detection results" in html
    assert "Higher normalized anomaly scores mean more anomalous" in html
    assert "offset_" in html
    assert "score_samples" in html
    assert "Tree Count" in html
    assert "accuracy" not in html.casefold()
    assert "silhouette" not in html.casefold()
    assert "confusion matrix" not in html.casefold()
    assert captured


def test_anomaly_report_separates_in_sample_evaluation_and_keeps_html_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator.settings, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            report_generator.PdfRenderError("browser unavailable")
        ),
    )
    pdf_path, html_path = report_generator.generate_anomaly_report(
        "anomaly-report-evaluation", _payload(with_evaluation=True)
    )
    html = html_path.read_text(encoding="utf-8")

    assert pdf_path is None
    assert html_path.is_file()
    assert "Optional external evaluation · in-sample" in html
    assert "not independent test-set performance" in html
    assert "Confusion Matrix" in html
    assert "Accuracy" not in html


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "novelty"),
    [
        ("anomaly_detection.isolation_forest", {"n_estimators": 25, "contamination": 0.1, "random_state": 7}, None),
        ("anomaly_detection.local_outlier_factor", {"n_neighbors": 3}, False),
        ("anomaly_detection.local_outlier_factor", {"n_neighbors": 3}, True),
    ],
)
def test_anomaly_notebook_reuses_melyron_pipeline_and_mode_contract(
    tmp_path, monkeypatch, estimator_id, parameters, novelty
):
    monkeypatch.setattr(report_generator.settings, "STORAGE_DIR", tmp_path / "storage")
    configuration = _configuration(estimator_id, parameters, novelty)
    spec = model_catalog.get_estimator_spec(estimator_id, task_type="anomaly_detection")
    estimator_parameters = configuration.estimator_parameters
    manifest = build_model_manifest(
        spec,
        spec.factory(),
        "anomaly_detection",
        estimator_parameters=estimator_parameters,
    )
    path = generate_anomaly_notebook(
        session_id="notebook-session",
        dataset_name="observations",
        configuration=configuration,
        model_manifest=manifest,
        source_row_scope="full_source",
        source_row_count=8,
        processed_row_count=8,
        source_row_mapping_sha256="c" * 64,
        output_dir=tmp_path / "storage" / "sessions" / "notebook-session" / "targetless_runs",
    )
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    markdown = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )

    assert 'DATASET_PATH = Path("replace/with/dataset.csv")' in code
    assert f'ESTIMATOR_ID = "{estimator_id}"' in code
    assert 'EXPECTED_FEATURE_COLUMNS = ["signal", "aux"]' in code
    assert "ground_truth" not in code.split("EXPECTED_FEATURE_COLUMNS =", 1)[1].split("\n", 1)[0]
    assert "prepare_targetless_features" in code
    assert "anomaly_output_contract" in code
    assert "orient_anomaly_scores" in code
    assert "build_threshold_metadata" in code
    assert "anomaly_fitted_rows.csv" in code
    assert "predict_proba" not in code
    assert "not probabilities" in markdown
    assert "C:\\Users\\" not in code
    assert f"NEW_ROW_OPERATIONS = {json.dumps(manifest['new_row_operations'])}" in code
    expected_score_methods = [
        operation for operation in manifest["new_row_operations"]
        if operation in {"score_samples", "decision_function"}
        and operation in manifest["anomaly_output_contract"]["raw_score_directions"]
    ]
    assert f"NEW_ROW_SCORE_METHODS = {json.dumps(expected_score_methods)}" in code
    if estimator_id == "anomaly_detection.local_outlier_factor" and novelty:
        assert "does not call predict, decision_function, or score_samples on the fitted rows" in markdown
        assert "NEW_ROW_OPERATIONS = []" not in code
    if estimator_id == "anomaly_detection.local_outlier_factor" and novelty is False:
        assert "NEW_ROW_OPERATIONS = []" in code
        assert "estimator.fit_predict(prepared.matrix)" in code

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "generated_anomaly_notebook", "exec")
