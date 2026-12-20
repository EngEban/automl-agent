"""Focused report and notebook coverage for explicit clustering runs."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from app.core import report_generator
from app.core.code_generator import generate_clustering_notebook
from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.services.execution_configuration import validate_targetless_execution_configuration


def _report_payload():
    return {
        "dataset_name": "customer_segments.csv",
        "dataset": {
            "input_rows": 18,
            "processed_rows": 18,
            "input_columns": 4,
            "selected_features": ["age", "income", "region"],
            "missing_values": 2,
            "duplicate_rows": 1,
            "source_row_scope": "loaded_sample",
            "source_row_count": 60,
        },
        "estimator": {
            "display_name": "DBSCAN",
            "estimator_id": "clustering.dbscan",
            "parameters": {"eps": 0.4, "min_samples": 4},
        },
        "clustering": {
            "cluster_count": 2,
            "cluster_size_distribution": {"0": 9, "1": 6, "-1": 3},
            "noise_count": 3,
            "noise_ratio": 3 / 18,
            "evaluation_scope": "non_noise_rows",
            "metric_sample_rows": 15,
            "metrics": {
                "silhouette_score": 0.61,
                "calinski_harabasz_index": 25.3,
                "davies_bouldin_index": 0.48,
            },
        },
        "preprocessing": {
            "method": "Melyron IntelligentPreprocessor",
            "configuration": {"scaling": "automatic", "numeric_imputation": "median"},
            "representation": "dense",
            "output_feature_count": 5,
            "feature_selection": None,
            "dropped_features": [],
        },
        "duration_seconds": 1.25,
        "resources": {"actual_working_set_estimate_bytes": 4096},
        "warnings": ["Cluster quality metrics use only non-noise rows."],
        "limitations": ["Cluster labels describe fitted rows only."],
    }


def _configuration(estimator_id, feature_columns, parameters, evaluation_target=None):
    frame = pd.DataFrame({"income": [10.0, 11.0, 30.0, 31.0], "age": [20, 21, 50, 51], "segment_hint": ["a", "a", "b", "b"]})
    return validate_targetless_execution_configuration(
        "session-1",
        TargetlessExecutionOptions(
            operation_kind="targetless",
            task_type="clustering",
            estimator_id=estimator_id,
            feature_columns=feature_columns,
            evaluation_target_column=evaluation_target,
            estimator_parameters=parameters,
        ),
        frame,
    )


def test_clustering_report_contains_cluster_details_without_supervised_metrics(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(report_generator.settings, "REPORT_DIR", tmp_path)

    def render_pdf(html, output_path, *, report_label, reference):
        assert report_label == "Clustering report"
        assert reference == "run-report-test"
        assert "DBSCAN" in html
        output_path.write_bytes(b"%PDF-test")

    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", render_pdf)
    pdf_path, html_path = report_generator.generate_clustering_report(
        "run-report-test", _report_payload()
    )

    html = html_path.read_text(encoding="utf-8")
    assert pdf_path.is_file()
    assert "Melyron" in html
    assert "--chart-1: #D8691A" in html
    assert 'class="banner"' in html
    assert "clustering.dbscan" in html
    assert "Loaded Sample" in html
    assert "Noise rows" in html
    assert "Silhouette score" in html
    assert "Calinski-Harabasz index" in html
    assert "Davies-Bouldin index" in html
    assert "confusion matrix" not in html.casefold()
    assert "accuracy" not in html.casefold()
    assert "f1 score" not in html.casefold()
    assert "r2 score" not in html.casefold()


def test_clustering_report_remains_available_as_html_when_pdf_rendering_fails(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(report_generator.settings, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            report_generator.PdfRenderError("browser unavailable")
        ),
    )

    pdf_path, html_path = report_generator.generate_clustering_report(
        "run-html-fallback", _report_payload()
    )

    assert pdf_path is None
    assert html_path.is_file()
    assert "Warnings and limitations" in html_path.read_text(encoding="utf-8")


def test_clustering_report_does_not_hide_renderer_programming_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator.settings, "REPORT_DIR", tmp_path)

    def invalid_renderer(_html, _output_path, **_kwargs):
        raise TypeError("unexpected renderer programming error")

    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", invalid_renderer)

    with pytest.raises(TypeError, match="unexpected renderer programming error"):
        report_generator.generate_clustering_report("run-renderer-error", _report_payload())

    assert (tmp_path / "run-renderer-error.clustering.html").is_file()


def test_clustering_html_fallback_does_not_return_a_stale_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator.settings, "REPORT_DIR", tmp_path)
    old_pdf = tmp_path / "run-stale.clustering.pdf"
    old_pdf.write_bytes(b"%PDF-old-report")
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            report_generator.PdfRenderError("browser unavailable")
        ),
    )

    pdf_path, html_path = report_generator.generate_clustering_report(
        "run-stale", _report_payload()
    )

    assert pdf_path is None
    assert html_path.is_file()
    assert old_pdf.read_bytes() == b"%PDF-old-report"


def test_supervised_report_contract_still_renders_with_existing_generator(tmp_path, monkeypatch):
    captured_html = []
    monkeypatch.setattr(report_generator.settings, "REPORT_DIR", tmp_path)

    def render_pdf(html, output_path, *, report_label, reference):
        assert report_label == "Automated analysis report"
        assert reference == "supervised-report-regression"
        captured_html.append(html)
        output_path.write_bytes(b"%PDF-supervised")

    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", render_pdf)
    path = report_generator.generate_report(
        task_id="supervised-report-regression",
        data={"dataset_name": "customers.csv", "n_rows": 6, "n_columns": 2, "columns": ["age", "label"]},
        eda={},
        operations=[],
        training={
            "best_model_name": "DecisionTree",
            "metric": "Accuracy",
            "best_score": 0.83,
            "metric_names": ["Accuracy"],
            "results": [{"model": "DecisionTree", "Accuracy": 0.83}],
        },
        task_type="classification",
        target_column="label",
    )

    assert path.is_file()
    assert path.read_bytes().startswith(b"%PDF-")
    assert "--chart-1: #D8691A" in captured_html[0]
    assert 'class="cover"' in captured_html[0]
    assert "Classification" in captured_html[0]
    assert "Accuracy" in captured_html[0]
    assert "label" in captured_html[0]


def test_clustering_notebook_uses_melyron_pipeline_and_manifest_capabilities(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator.settings, "STORAGE_DIR", tmp_path / "storage")
    configuration = _configuration(
        "clustering.kmeans", ["income", "age"], {"n_clusters": 3, "random_state": 7}, "segment_hint"
    )
    manifest = {
        "estimator_id": "clustering.kmeans",
        "task_type": "clustering",
        "new_row_operations": ["predict"],
        "dependency_versions": {
            "python": "3.12.0",
            "scikit_learn": "1.7.0",
            "numpy": "2.0.0",
            "scipy": "1.14.0",
            "joblib": "1.4.0",
        },
    }
    path = generate_clustering_notebook(
        session_id="session-1",
        dataset_name="customer_segments",
        configuration=configuration,
        model_manifest=manifest,
        source_row_scope="loaded_sample",
        source_row_count=60,
        processed_row_count=18,
        source_row_mapping_sha256="a" * 64,
        metric_sample_rows=18,
        output_dir=tmp_path / "storage" / "sessions" / "session-1" / "targetless_runs",
    )

    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert 'DATASET_PATH = Path("replace/with/dataset.csv")' in code
    assert "clustering.kmeans" in code
    assert 'EXPECTED_FEATURE_COLUMNS = ["income", "age"]' in code
    assert "segment_hint" not in code.split("EXPECTED_FEATURE_COLUMNS =", 1)[1].split("\n", 1)[0]
    assert "prepare_targetless_features" in code
    assert "validate_targetless_execution_configuration" in code
    assert "fit_predict" in code
    assert "evaluate_clustering" in code
    assert "predict" in code
    assert "EXPECTED_DEPENDENCIES" in code
    assert "replace/with/dataset.csv" in code
    assert "C:\\Users\\" not in code
    assert "accuracy_score" not in code
    assert "confusion_matrix" not in code
    assert "Melyron backend environment" in "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "generated_clustering_notebook", "exec")


def test_clustering_notebook_omits_new_row_prediction_without_manifest_capability(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator.settings, "STORAGE_DIR", tmp_path / "storage")
    path = generate_clustering_notebook(
        session_id="session-1",
        dataset_name="observations",
        configuration=_configuration("clustering.dbscan", ["income", "age"], {"eps": 0.5, "min_samples": 5}),
        model_manifest={
            "estimator_id": "clustering.dbscan",
            "task_type": "clustering",
            "new_row_operations": [],
            "dependency_versions": {
                "python": "3.12.0",
                "scikit_learn": "1.7.0",
                "numpy": "2.0.0",
                "scipy": "1.14.0",
                "joblib": "1.4.0",
            },
        },
        source_row_scope="full_source",
        source_row_count=10,
        processed_row_count=10,
        source_row_mapping_sha256="b" * 64,
        metric_sample_rows=10,
        output_dir=tmp_path / "storage" / "sessions" / "session-1" / "targetless_runs",
    )
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "estimator.predict(" not in code

