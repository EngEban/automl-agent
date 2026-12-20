"""Functional checks for bounded DR plots, reports and reproduction notebooks."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.config.settings import settings
from app.core import code_generator, model_catalog, report_generator
from app.core.artifact_manifest import build_dimensionality_reduction_manifest
from app.core.data_loader import load_from_bytes
from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.services.dimensionality_reduction_execution import execute_dimensionality_reduction
from app.services.dimensionality_reduction_visualization import (
    diagnostic_view, report_component_preview, report_scatter, sample_positions, sample_projection,
)
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.targetless_preparation import prepare_targetless_features
from app.services.targetless_report_service import source_row_mapping_sha256
from app.services.targetless_execution_service import _bounded_dimensionality_reduction_statistics


def test_bounded_sample_reads_selected_memmap_coordinates_in_source_order(tmp_path):
    path = tmp_path / "projection.npy"
    np.save(path, np.arange(30_000, dtype=np.float64).reshape(10_000, 3))
    matrix = np.load(path, mmap_mode="r")
    mapping = list(range(40_000, 30_000, -1))
    points = sample_projection(matrix, mapping, ["A", "B", "C"], 2, 0, 7)
    positions = sample_positions(len(mapping), 7).tolist()
    assert positions == sample_positions(len(mapping), 7).tolist()
    assert positions[0] == 0 and positions[-1] == 9999
    assert [point["row_index"] for point in points] == positions
    for point in points:
        index = point["row_index"]
        assert point == {"row_index": index, "source_row_id": mapping[index], "x": matrix[index, 2], "y": matrix[index, 0]}
    assert len(points) == 7
    assert sample_projection(matrix[:0], [], ["A", "B", "C"], 0, None, 1) == []


@pytest.mark.parametrize("x,y,limit", [(0, 0, 2), (-1, 0, 2), (0, 3, 2), (0, 1, 2001), (0, 1, 0)])
def test_sample_rejects_invalid_component_or_limit(x, y, limit):
    with pytest.raises(ValueError):
        sample_projection(np.zeros((4, 3)), list(range(4)), ["A", "B", "C"], x, y, limit)


def test_sample_rejects_misalignment_and_handles_single_component():
    with pytest.raises(ValueError):
        sample_projection(np.zeros((4, 1)), [1], ["A"], 0, None)
    points = sample_projection(np.array([[2.0], [5.0]]), [20, 10], ["A"], 0, None)
    assert points == [{"row_index": 0, "source_row_id": 20, "x": 2.0, "y": None},
                      {"row_index": 1, "source_row_id": 10, "x": 5.0, "y": None}]
    assert report_scatter(np.array([[2.0], [5.0]]), (20, 10), ("A",))["y_label"] is None


def test_diagnostic_totals_cover_all_components_even_when_display_is_bounded():
    ratios = [0.005] * 150
    view = diagnostic_view("dimensionality_reduction.pca", {"explained_variance_ratio_": ratios}, limit=5)
    assert len(view["explained_variance_ratio"]) == 5
    assert view["ratio_count"] == 150
    assert view["ratio_total"] == pytest.approx(0.75)
    assert view["cumulative_explained_variance"][-1] == pytest.approx(0.025)


CASES = [
    ("pca", {"n_components": 2}, None),
    ("incremental_pca", {"n_components": 2, "batch_size": 8}, None),
    ("truncated_svd", {"n_components": 2, "random_state": 7}, None),
    ("kernel_pca", {"n_components": 2, "eigen_solver": "arpack", "fit_inverse_transform": True}, None),
    ("kernel_pca", {"n_components": 2, "eigen_solver": "arpack", "fit_inverse_transform": False}, None),
    ("nmf", {"n_components": 2, "random_state": 7}, {"nonnegative_transform": "minmax"}),
    ("fast_ica", {"n_components": 2, "random_state": 7, "max_iter": 500}, None),
]


@pytest.mark.parametrize("name,parameters,preprocessing", CASES)
def test_report_and_executable_notebook_reproduce_catalog_run(tmp_path, monkeypatch, name, parameters, preprocessing):
    rng = np.random.RandomState(12)
    frame = pd.DataFrame({"b": rng.normal(size=40), "a": rng.normal(size=40), "c": rng.uniform(size=40)})
    dataset = tmp_path / "original.csv"
    frame.to_csv(dataset, index=False)
    loaded = load_from_bytes(dataset.read_bytes(), dataset.name)
    options = TargetlessExecutionOptions(
        operation_kind="targetless", task_type="dimensionality_reduction",
        estimator_id=f"dimensionality_reduction.{name}", feature_columns=["a", "b", "c"],
        estimator_parameters=parameters, preprocessing=preprocessing,
    )
    config = validate_targetless_execution_configuration("session", options, loaded)
    prepared = prepare_targetless_features(loaded, config, defer_dense_conversion=True)
    spec = model_catalog.get_estimator_spec(config.estimator_id, task_type=config.task_type)

    def make_estimator():
        return spec.factory().set_params(**config.estimator_parameters)

    outcome = execute_dimensionality_reduction(
        spec, prepared, config, prepare_estimator=make_estimator, checkpoint=lambda _stage: None,
    )
    manifest = build_dimensionality_reduction_manifest(
        spec, outcome.estimator, estimator_parameters=config.estimator_parameters,
        run_id="run", session_id="session", owner_id="owner",
        input_shape=list(outcome.input_shape), input_columns=list(prepared.resolved_input_columns),
        input_feature_schema={column: str(loaded[column].dtype) for column in prepared.resolved_input_columns},
        prepared_feature_names=list(prepared.output_feature_names), output_shape=list(outcome.output_shape),
        output_feature_names=list(outcome.output_feature_names), preprocessing={},
        estimator_statistics=_bounded_dimensionality_reduction_statistics(outcome.estimator_statistics),
    )
    diagnostics = diagnostic_view(spec.id, outcome.estimator_statistics)
    assert ("explained_variance_ratio" in diagnostics) == (name in {"pca", "incremental_pca", "truncated_svd"})
    if name == "truncated_svd":
        assert diagnostics["centered"] is False
    if name == "kernel_pca":
        assert diagnostics["kernel_eigenvalues"]
    if name == "nmf":
        assert diagnostics["reconstruction_error"] >= 0
    if name == "fast_ica":
        assert isinstance(diagnostics["converged"], bool)
    component_preview = report_component_preview(spec.id, outcome.estimator, prepared.output_feature_names)
    if name == "kernel_pca":
        assert component_preview is None
    else:
        assert len(component_preview["values"]) == 2
    if name == "fast_ica":
        assert "mixing_values" in component_preview

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path / "storage" / "reports")
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda _html, path, **_kwargs: path.write_bytes(b"%PDF-test"),
    )
    pdf, html = report_generator.generate_dimensionality_reduction_report("run", {
        "dataset_name": "original.csv", "overview": {"fitted_rows": 40, "source_row_scope": outcome.source_row_scope},
        "estimator": {"display_name": spec.display_name, "estimator_id": spec.id, "parameters": config.estimator_parameters},
        "input_features": list(prepared.resolved_input_columns), "prepared_features": list(prepared.output_feature_names),
        "preprocessing": {}, "diagnostic": diagnostics, "component_preview": component_preview, "resources": {},
        "plot": report_scatter(outcome.transformed_values, outcome.source_row_mapping, outcome.output_feature_names),
    })
    assert pdf.read_bytes().startswith(b"%PDF-")
    content = html.read_text(encoding="utf-8")
    assert "Fitted component projection" in content
    assert ("Explained variance ratio by component" in content) == (name in {"pca", "incremental_pca", "truncated_svd"})

    notebook_path = code_generator.generate_dimensionality_reduction_notebook(
        session_id="session", dataset_name="original.csv", configuration=config, model_manifest=manifest,
        source_row_scope=outcome.source_row_scope, source_row_count=prepared.original_source_row_count,
        processed_row_count=outcome.fitted_row_count,
        source_row_mapping_sha256=source_row_mapping_sha256(prepared.source_row_mapping),
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len([cell for cell in notebook["cells"] if cell["cell_type"] == "markdown"]) >= 10
    monkeypatch.chdir(tmp_path)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: None)
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"]).replace('Path("replace/with/dataset.csv")', f"Path({str(dataset)!r})")
            exec(compile(code, "generated_dr_notebook", "exec"), namespace)
    assert namespace["projection"].shape == outcome.output_shape
    exported = pd.read_csv(tmp_path / "dimensionality_reduction_fitted_rows.csv")
    assert exported["source_row_id"].tolist() == list(prepared.source_row_mapping)
