"""Portable Colab/Kaggle notebook export: generation, execution, security."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException

from app.api.routes import artifacts as artifacts_route
from app.core.portable_notebook import PortableNotebookError, build_portable_notebook
from app.services import notebook_export
from app.services.notebook_export import _model_record, recorded_configuration


def _dataset(tmp_path):
    path = tmp_path / "data.csv"
    rows = [
        {"a": float(i), "b": float(i % 7), "cat": "x" if i % 3 else "z", "y": int(i % 5 > 2)}
        for i in range(80)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _execute(notebook, dataset_path, monkeypatch):
    monkeypatch.setenv("MELYRON_DATASET_PATH", str(dataset_path))
    namespace: dict = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "<notebook-cell>", "exec"), namespace)
    return namespace


def _supervised(task="classification"):
    return {
        "task_type": task,
        "target_column": "y" if task == "classification" else "a",
        "feature_columns": ["a", "b", "cat"] if task == "classification" else ["b", "cat"],
        "preprocessing_config": {"scaling": "standard"},
        "feature_selection_config": {"method": "mutual_information", "top_k": 2, "min_features": 1},
        "feature_selection": {
            "enabled": True,
            "method": "mutual_information",
            "source": "manual",
            "api_key": "should-never-appear",
        },
        "model": _model_record("RandomForest", task, {}),
        "split": {"test_size": 0.25, "random_state": 42},
        "seed": 42,
    }


def _targetless(task, estimator_id, params=None):
    return {
        "task_type": task,
        "feature_columns": ["a", "b", "cat"],
        "preprocessing_config": {"scaling": "standard"},
        "feature_selection_config": {
            "method": "variance_filter",
            "threshold": 0.0,
            "min_features": 1,
        },
        "feature_selection": {"enabled": True, "method": "variance_filter"},
        "model": _model_record(estimator_id, task, params or {}),
        "seed": 42,
    }


@pytest.mark.parametrize("environment", ["download", "colab", "kaggle"])
def test_notebook_structure_and_privacy(environment):
    notebook = build_portable_notebook(
        environment=environment,
        run_id="run-123",
        dataset_filename="data.csv",
        recorded=_supervised(),
    )
    assert notebook["nbformat"] == 4
    text = json.dumps(notebook)
    assert "should-never-appear" not in text
    assert "from app." not in text and "import app" not in text
    assert "SECRET" not in text and "postgresql://" not in text
    markdown = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"
    )
    for section in ("Run information", "Dataset loading", "Data validation",
                    "Feature selection", "reproducibility"):
        assert section.lower() in markdown.lower()
    if environment == "colab":
        assert "files.upload" in text and "not** sent to" in markdown
    if environment == "kaggle":
        assert "/kaggle/input" in text and "not** sent to" in markdown


@pytest.mark.parametrize(
    "recorded",
    [
        _supervised("classification"),
        _supervised("regression"),
        _targetless("clustering", "clustering.kmeans", {"n_clusters": 3}),
        _targetless("anomaly_detection", "anomaly_detection.isolation_forest"),
        _targetless("dimensionality_reduction", "dimensionality_reduction.pca", {"n_components": 2}),
        {
            "task_type": "dr_clustering_composite",
            "feature_columns": ["a", "b", "cat"],
            "preprocessing_config": {"scaling": "standard"},
            "seed": 42,
            "stages": [
                {"stage": "dimensionality_reduction",
                 "model": _model_record("dimensionality_reduction.pca", "dimensionality_reduction", {"n_components": 2})},
                {"stage": "clustering",
                 "model": _model_record("clustering.kmeans", "clustering", {"n_clusters": 3})},
            ],
        },
    ],
    ids=["classification", "regression", "clustering", "anomaly", "dr", "composite"],
)
def test_notebook_executes_for_all_pipelines(recorded, tmp_path, monkeypatch):
    notebook = build_portable_notebook(
        environment="download",
        run_id="run-123",
        dataset_filename="data.csv",
        recorded=recorded,
    )
    _execute(notebook, _dataset(tmp_path), monkeypatch)


def test_recorded_selected_features_are_applied_and_verified(tmp_path, monkeypatch):
    recorded = _supervised()
    recorded["feature_selection"]["selected_feature_names"] = ["num__a", "num__b"]
    notebook = build_portable_notebook(
        environment="colab", run_id="r", dataset_filename="data.csv", recorded=recorded
    )
    namespace = _execute(notebook, _dataset(tmp_path), monkeypatch)
    assert namespace["selected_names"] == ["num__a", "num__b"]


def test_missing_metadata_is_explicit_error():
    with pytest.raises(PortableNotebookError) as exc:
        build_portable_notebook(
            environment="colab", run_id="r", dataset_filename="data.csv", recorded={}
        )
    assert exc.value.code == "missing_reproducibility_metadata"
    recorded = _supervised()
    del recorded["split"]
    with pytest.raises(PortableNotebookError):
        build_portable_notebook(
            environment="kaggle", run_id="r", dataset_filename="data.csv", recorded=recorded
        )


def test_recorded_configuration_uses_run_snapshot_not_session(monkeypatch):
    session = SimpleNamespace(
        id="s1", target_column="current_ui_target", task_type="regression",
        dataset_meta={}, source_path="/x/data.csv",
    )
    run = SimpleNamespace(id="r1", config_json={})
    monkeypatch.setattr(
        notebook_export,
        "load_report_training_state",
        lambda _s, _r: {
            "task_type": "classification",
            "target_column": "recorded_target",
            "best_model": "RandomForest",
            "preprocessing_config": {"scaling": "standard"},
            "feature_selection_config": {"method": "chi2", "top_k": 2},
            "feature_selection": {"enabled": True, "method": "chi2"},
            "feature_selection_execution": {
                "source": "auto",
                "policy": {"policy_version": "v3", "decision_reason": "wide data"},
                "benchmark_provenance": {"benchmark_id": "b1", "benchmark_fingerprint": "fp"},
            },
            "evaluation": {"test_size": 0.2, "random_state": 7},
        },
    )
    recorded = recorded_configuration(session, run)
    assert recorded["target_column"] == "recorded_target"
    assert recorded["task_type"] == "classification"
    assert recorded["feature_selection"]["policy_version"] == "v3"
    assert recorded["feature_selection"]["benchmark_fingerprint"] == "fp"


def test_legacy_run_without_snapshot_is_explicit(monkeypatch):
    session = SimpleNamespace(id="s1", dataset_meta={}, source_path="/x/data.csv")
    run = SimpleNamespace(id="r1", config_json={})
    monkeypatch.setattr(notebook_export, "load_report_training_state", lambda _s, _r: None)
    with pytest.raises(PortableNotebookError) as exc:
        recorded_configuration(session, run)
    assert exc.value.code == "missing_reproducibility_metadata"


def _route_fixture(monkeypatch, *, owner="user-1", status="succeeded", config=None):
    session = SimpleNamespace(
        id="s1", user_id=owner, dataset_meta={"original_filename": "data.csv"},
        source_path="/x/data.csv", name="Data",
    )
    run = SimpleNamespace(
        id="r1", session_id="s1", requested_by=owner, status=status,
        config_json=config if config is not None else {
            "execution_configuration": {
                "operation_kind": "targetless",
                "task_type": "clustering",
                "estimator_id": "clustering.kmeans",
                "estimator_parameters": {"n_clusters": 3},
                "feature_columns": ["a", "b"],
                "preprocessing": {"scaling": "standard"},
            }
        },
    )
    monkeypatch.setattr(artifacts_route.crud, "get_session", lambda _db, _id: session)
    monkeypatch.setattr(artifacts_route.crud, "get_run", lambda _db, _id: run)
    return session, run


def test_export_endpoint_owner_success(monkeypatch):
    _route_fixture(monkeypatch)
    response = artifacts_route.export_portable_notebook(
        "s1", "r1", db=None, current_user=SimpleNamespace(id="user-1"),
        environment="kaggle",
    )
    notebook = json.loads(response.body)
    assert notebook["nbformat"] == 4
    assert "kaggle" in response.headers["content-disposition"]


def test_export_endpoint_rejects_other_user_and_unfinished(monkeypatch):
    _route_fixture(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        artifacts_route.export_portable_notebook(
            "s1", "r1", db=None, current_user=SimpleNamespace(id="intruder"),
            environment="colab",
        )
    assert exc.value.status_code == 404
    _route_fixture(monkeypatch, status="running")
    with pytest.raises(HTTPException) as exc:
        artifacts_route.export_portable_notebook(
            "s1", "r1", db=None, current_user=SimpleNamespace(id="user-1"),
            environment="colab",
        )
    assert exc.value.status_code == 409


def test_export_endpoint_missing_metadata_422(monkeypatch):
    _route_fixture(monkeypatch, config={})
    monkeypatch.setattr(notebook_export, "load_report_training_state", lambda _s, _r: None)
    with pytest.raises(HTTPException) as exc:
        artifacts_route.export_portable_notebook(
            "s1", "r1", db=None, current_user=SimpleNamespace(id="user-1"),
            environment="download",
        )
    assert exc.value.status_code == 422
    assert exc.value.detail["code"] == "missing_reproducibility_metadata"
