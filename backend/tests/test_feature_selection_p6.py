"""P6 Unsupervised Feature Selection Polish coverage.

Per-task execution (clustering / anomaly / DR / composite) with label-free
feature selection, supervised-method rejection, selector limits, stored
session-target leakage, recorded baseline fallback, determinism, and
unified tracking in metadata / provenance / report / notebook.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.pipeline_agent.tools import (
    ToolValidationError,
    get_tool_schemas,
    validate_tool_arguments,
)
from app.config.settings import settings
from app.core import report_generator
from app.core.feature_selection import FeatureSelectionError, TargetlessFeatureSelector
from app.db.base import Base
from app.db.models import AnalysisRun, Artifact, Session as DatasetSession, User
from app.schemas.execution_configuration import (
    TargetlessExecutionOptions,
    TargetlessFeatureSelectionConfig,
)
from app.schemas.targetless_composition import TargetlessCompositionConfiguration
from app.services import core_execution_service
from app.services.execution_configuration import (
    _targetless_resource_limits,
    validate_targetless_execution_configuration,
)
from app.services.targetless_composition_execution import (
    exclude_stored_target_from_composition,
    resolve_composition,
)
from app.services.targetless_execution_service import execute_targetless_configuration
from app.services.targetless_preparation import (
    FeaturePreparationError,
    prepare_targetless_features,
)

SUPERVISED_METHODS = [
    "mutual_information",
    "univariate_test",
    "chi2",
    "extra_trees",
    "l1_model",
    "rfe",
    "sfs",
]


def _frame(rows: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    a = rng.normal(0, 1, rows)
    frame = pd.DataFrame(
        {
            "a": a,
            "b": a * 1.001 + rng.normal(0, 0.001, rows),
            "c": rng.normal(5, 2, rows),
            "city": ["x", "y", "z"] * (rows // 3),
            "label": [0, 1] * (rows // 2),
        }
    )
    frame.attrs["_source_row_ids"] = list(range(rows))
    frame.attrs["_source_row_id_kind"] = "source_row_position"
    frame.attrs["_source_row_scope"] = "full_source"
    return frame


def _options(task_type: str, estimator_id: str, **overrides) -> dict:
    return {
        "operation_kind": "targetless",
        "task_type": task_type,
        "estimator_id": estimator_id,
        **overrides,
    }


# --------------------------------------------------------------------------
# Contract: only the two label-free methods are executable
# --------------------------------------------------------------------------


@pytest.mark.parametrize("method", SUPERVISED_METHODS)
def test_supervised_methods_rejected_everywhere(method):
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(method=method)
    with pytest.raises(ValidationError):
        TargetlessExecutionOptions.model_validate(
            _options(
                "clustering",
                "clustering.kmeans",
                feature_selection={"method": method, "top_k": 2},
            )
        )
    with pytest.raises(ValidationError):
        TargetlessCompositionConfiguration.model_validate(
            {
                "operation_kind": "targetless_composition",
                "session_id": "session-1",
                "feature_columns": ["a", "b"],
                "feature_selection": {"method": method},
                "resource_limits": _targetless_resource_limits().model_dump(),
                "stages": [
                    {
                        "stage": "dimensionality_reduction",
                        "estimator_id": "dimensionality_reduction.pca",
                        "output_component_count": 2,
                    },
                    {
                        "stage": "clustering",
                        "estimator_id": "clustering.kmeans",
                    },
                ],
            }
        )
    with pytest.raises(FeatureSelectionError):
        TargetlessFeatureSelector(method, threshold=0.0).fit(np.ones((4, 3)))


def test_targetless_config_bounds():
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(method="correlation_filter", threshold=1.5)
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(method="variance_filter", threshold=-1)
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(method="variance_filter", top_k=0)
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(method="variance_filter", top_k=301)
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig(
            method="variance_filter", top_k=2, min_features=3
        )
    with pytest.raises(ValidationError):
        TargetlessFeatureSelectionConfig.model_validate(
            {"method": "variance_filter", "alpha": 0.1}
        )
    config = TargetlessFeatureSelectionConfig(method="correlation_filter")
    assert config.threshold == 0.95 and config.min_features == 1


# --------------------------------------------------------------------------
# Selector limits, scores, determinism
# --------------------------------------------------------------------------


def test_selector_scores_determinism_and_limits():
    rng = np.random.default_rng(3)
    values = rng.normal(0, 1, (30, 5))
    values[:, 4] = values[:, 0] * 2
    first = TargetlessFeatureSelector("correlation_filter", threshold=0.95).fit(values)
    second = TargetlessFeatureSelector("correlation_filter", threshold=0.95).fit(values)
    assert first.get_support(indices=True).tolist() == second.get_support(
        indices=True
    ).tolist()
    np.testing.assert_allclose(first.scores_, second.scores_)
    assert first.score_kind_ == "variance"
    assert len(first.scores_) == 5
    assert len({0, 4} & set(first.get_support(indices=True).tolist())) == 1

    variance = TargetlessFeatureSelector(
        "variance_filter", threshold=0.0, top_k=2
    ).fit(values)
    assert variance.n_features_selected_ == 2
    assert any(
        "top_k" in reason for reason in variance.excluded_reasons_.values()
    )

    with pytest.raises(FeatureSelectionError, match="below min_features"):
        TargetlessFeatureSelector(
            "variance_filter", threshold=1e9, min_features=1
        ).fit(values)
    with pytest.raises(FeatureSelectionError, match="limited to 300"):
        TargetlessFeatureSelector("correlation_filter", threshold=0.95).fit(
            rng.normal(0, 1, (10, 301))
        )
    with pytest.raises(FeatureSelectionError, match="does not accept target"):
        TargetlessFeatureSelector("variance_filter", threshold=0.0).fit(
            values, y=np.zeros(30)
        )


# --------------------------------------------------------------------------
# Leakage: stored session target exclusion in every path
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_type,estimator_id",
    [
        ("clustering", "clustering.kmeans"),
        ("anomaly_detection", "anomaly_detection.isolation_forest"),
        ("dimensionality_reduction", "dimensionality_reduction.pca"),
    ],
)
@pytest.mark.parametrize("feature_columns", [None, "all", ["a", "label", "c"]])
def test_stored_session_target_never_enters_features(
    task_type, estimator_id, feature_columns
):
    frame = _frame()
    config = validate_targetless_execution_configuration(
        "session-1",
        _options(task_type, estimator_id, feature_columns=feature_columns),
        frame,
        stored_target_column="label",
    )
    assert "label" not in config.feature_columns
    assert config.excluded_session_target_column == "label"
    prepared = prepare_targetless_features(
        frame, config, stored_target_column="label"
    )
    assert "label" not in prepared.resolved_input_columns
    assert all("label" not in name for name in prepared.output_feature_names)
    tracking = prepared.feature_selection_tracking
    assert tracking["excluded_session_target"]["column"] == "label"
    assert "leakage" in tracking["excluded_session_target"]["reason"]
    assert any("automatically excluded" in w for w in prepared.warnings)


def test_composition_stored_target_excluded_and_recorded():
    frame = _frame()
    configuration = TargetlessCompositionConfiguration.model_validate(
        {
            "operation_kind": "targetless_composition",
            "session_id": "session-1",
            "feature_columns": ["a", "b", "c", "label"],
            "feature_selection": {"method": "variance_filter", "threshold": 0},
            "resource_limits": _targetless_resource_limits().model_dump(),
            "stages": [
                {
                    "stage": "dimensionality_reduction",
                    "estimator_id": "dimensionality_reduction.pca",
                    "output_component_count": 2,
                },
                {"stage": "clustering", "estimator_id": "clustering.kmeans"},
            ],
        }
    )
    stripped = exclude_stored_target_from_composition(configuration, "label")
    assert "label" not in stripped.feature_columns
    assert stripped.excluded_session_target_column == "label"
    resolved, _ = resolve_composition(
        configuration, "session-1", frame, stored_target_column="label"
    )
    assert "label" not in resolved.feature_columns
    assert resolved.excluded_session_target_column == "label"


# --------------------------------------------------------------------------
# Fallback / pre-validation
# --------------------------------------------------------------------------


def _clustering_config(frame, feature_selection):
    return validate_targetless_execution_configuration(
        "session-1",
        _options(
            "clustering",
            "clustering.kmeans",
            feature_columns=["a", "b", "c"],
            feature_selection=feature_selection,
        ),
        frame,
    )


def test_selector_failure_falls_back_to_recorded_baseline():
    frame = _frame()
    config = _clustering_config(
        frame, {"method": "variance_filter", "threshold": 1e9}
    )
    prepared = prepare_targetless_features(frame, config)
    tracking = prepared.feature_selection_tracking
    assert tracking["status"] == "fallback_baseline"
    assert tracking["fallback"]["applied"] is True
    assert "below min_features" in tracking["fallback"]["reason"]
    assert tracking["effective_config"] is None
    assert prepared.output_feature_count == tracking["transformed_feature_count"]
    assert any("fallback" in w.lower() for w in prepared.warnings)
    assert "feature_selection" not in prepared.fitted_pipeline.named_steps


def test_correlation_width_limit_falls_back_before_fitting():
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        rng.normal(0, 1, (12, 305)),
        columns=[f"f{index}" for index in range(305)],
    )
    config = validate_targetless_execution_configuration(
        "session-1",
        _options(
            "clustering",
            "clustering.kmeans",
            feature_selection={"method": "correlation_filter", "threshold": 0.95},
        ),
        frame,
    )
    prepared = prepare_targetless_features(frame, config)
    tracking = prepared.feature_selection_tracking
    assert tracking["status"] == "fallback_baseline"
    assert "300" in tracking["fallback"]["reason"]
    assert prepared.output_feature_count == 305


def test_unsatisfiable_min_features_rejected_explicitly():
    frame = _frame()
    config = _clustering_config(
        frame,
        {"method": "variance_filter", "threshold": 0, "min_features": 50},
    )
    with pytest.raises(FeaturePreparationError, match="min_features=50"):
        prepare_targetless_features(frame, config)


def test_unsafe_baseline_fallback_rejected_explicitly():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        rng.normal(0, 1, (16, 251)),
        columns=[f"f{index}" for index in range(251)],
    )
    config = validate_targetless_execution_configuration(
        "session-1",
        _options(
            "anomaly_detection",
            "anomaly_detection.elliptic_envelope",
            feature_selection={"method": "variance_filter", "threshold": 1e9},
        ),
        frame,
    )
    with pytest.raises(FeaturePreparationError, match="baseline fallback is unsafe"):
        prepare_targetless_features(frame, config)


def test_tracking_truncation_counts_are_explicit():
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(
        rng.normal(0, 1, (20, 150)),
        columns=[f"f{index}" for index in range(150)],
    )
    config = validate_targetless_execution_configuration(
        "session-1",
        _options(
            "clustering",
            "clustering.kmeans",
            feature_selection={"method": "variance_filter", "threshold": 0},
        ),
        frame,
    )
    tracking = prepare_targetless_features(frame, config).feature_selection_tracking
    assert tracking["status"] == "applied"
    assert tracking["selected_count"] == 150
    assert len(tracking["selected"]) == 100
    assert tracking["selected_truncated_count"] == 50
    assert tracking["original_feature_mapping_total_count"] == 150
    assert tracking["original_feature_mapping_truncated_count"] == 50
    assert all(item["score"] is not None for item in tracking["selected"])
    assert all(item["original_feature"] for item in tracking["selected"])


# --------------------------------------------------------------------------
# Agent tools strict contract
# --------------------------------------------------------------------------


def test_agent_targetless_tools_accept_only_label_free_selection():
    schemas = {tool["function"]["name"]: tool for tool in get_tool_schemas()}
    for name in (
        "run_clustering",
        "run_anomaly_detection",
        "run_dimensionality_reduction",
        "propose_dimensionality_reduction_plan",
        "propose_composition_plan",
    ):
        properties = schemas[name]["function"]["parameters"]["properties"]
        assert "feature_selection" in properties, name
        assert properties["feature_selection"]["properties"]["method"]["enum"] == [
            "variance_filter",
            "correlation_filter",
        ]
    accepted = validate_tool_arguments(
        "run_clustering",
        {
            "estimator_id": "clustering.kmeans",
            "feature_columns": ["a", "b"],
            "feature_selection": {"method": "correlation_filter", "threshold": 0.9},
        },
    )
    assert accepted["feature_selection"]["method"] == "correlation_filter"
    for method in SUPERVISED_METHODS:
        with pytest.raises(ToolValidationError):
            validate_tool_arguments(
                "run_clustering",
                {
                    "estimator_id": "clustering.kmeans",
                    "feature_columns": ["a"],
                    "feature_selection": {"method": method, "top_k": 1},
                },
            )
    with pytest.raises(ToolValidationError):
        validate_tool_arguments(
            "propose_composition_plan",
            {
                "feature_columns": ["a", "b"],
                "preprocessing": {},
                "dr_estimator_id": "dimensionality_reduction.pca",
                "output_component_count": 2,
                "clustering_estimator_id": "clustering.kmeans",
                "feature_selection": {"method": "variance_filter", "alpha": 0.1},
            },
        )


# --------------------------------------------------------------------------
# Per-task execution with tracking, report, notebook
# --------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        user = User(email="p6@example.test", hashed_password="x")
        db.add(user)
        db.flush()
        session = DatasetSession(
            user_id=user.id,
            name="p6 dataset",
            source_type="upload",
            source_path="p6.csv",
            target_column="label",
        )
        db.add(session)
        db.commit()
        ids = SimpleNamespace(
            factory=factory, owner_id=user.id, session_id=session.id
        )
    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(
        report_generator, "_render_pdf_in_worker", lambda *_a, **_k: None
    )
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_a: _frame())
    yield ids
    engine.dispose()


def _execute(store, configuration):
    with store.factory() as db:
        run = AnalysisRun(
            session_id=store.session_id,
            requested_by=store.owner_id,
            status="running",
            config_json={
                "execution_kind": "targetless",
                "execution_configuration": configuration.model_dump(mode="json"),
            },
        )
        db.add(run)
        db.commit()
        run_id = run.id
    with store.factory() as db:
        result = execute_targetless_configuration(
            configuration,
            db,
            run_id=str(run_id),
            user_id=str(store.owner_id),
            cancellation_requested=lambda: False,
        )
    with store.factory() as db:
        artifacts = db.scalars(
            select(Artifact).where(Artifact.session_id == store.session_id)
        ).all()
        run = db.get(AnalysisRun, run_id)
        config_json = dict(run.config_json or {})
    return result, artifacts, config_json


def _assert_tracking(result, *, status="applied"):
    tracking = result["execution_metadata"]["feature_selection"]
    assert tracking["status"] == status
    assert tracking["config"]["method"] in {
        "variance_filter",
        "correlation_filter",
    }
    assert tracking["excluded_session_target"]["column"] == "label"
    assert tracking["selected_count"] >= 1
    assert "selected_truncated_count" in tracking
    assert "dropped_truncated_count" in tracking
    assert tracking["original_feature_mapping"]
    assert all(
        item["original_feature"] != "label"
        for item in tracking["original_feature_mapping"]
    )
    if status == "applied":
        assert tracking["score_kind"] == "variance"
        assert all(item["reason"] for item in tracking["selected"])
        assert all(item["score"] is not None for item in tracking["selected"])
    assert any("automatically excluded" in w for w in result["warnings"])
    return tracking


def _assert_deliverables(artifacts, *, report_kind, notebook_kind):
    by_kind = {
        (artifact.meta or {}).get("artifact_kind"): artifact
        for artifact in artifacts
    }
    assert report_kind in by_kind, sorted(by_kind)
    assert notebook_kind in by_kind, sorted(by_kind)
    report = by_kind[report_kind]
    html_path = (report.meta or {}).get("html_path") or report.file_path
    html = open(html_path, encoding="utf-8").read()
    assert "Feature Selection (targetless)" in html
    assert "label" in html  # excluded stored target is disclosed
    notebook = json.loads(open(by_kind[notebook_kind].file_path, encoding="utf-8").read())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )
    assert "RECORDED_FEATURE_SELECTION" in source
    assert "correlation_filter" in source or "variance_filter" in source
    # artifact metadata carries the same tracking record
    tracking_meta = [
        (artifact.meta or {}).get("feature_selection_tracking")
        or ((artifact.meta or {}).get("targetless_metadata") or {}).get(
            "feature_selection_tracking"
        )
        for artifact in artifacts
    ]
    assert any(isinstance(item, dict) and item.get("status") for item in tracking_meta)


@pytest.mark.parametrize(
    "task_type,estimator_id,parameters,report_kind,notebook_kind",
    [
        (
            "clustering",
            "clustering.kmeans",
            {"n_clusters": 2, "random_state": 3},
            "clustering_report",
            "clustering_reproduction_notebook",
        ),
        (
            "anomaly_detection",
            "anomaly_detection.isolation_forest",
            {"n_estimators": 20, "random_state": 3},
            "anomaly_report",
            "anomaly_reproduction_notebook",
        ),
        (
            "dimensionality_reduction",
            "dimensionality_reduction.pca",
            {"n_components": 2, "svd_solver": "arpack"},
            "dimensionality_reduction_report",
            "dimensionality_reduction_reproduction_notebook",
        ),
    ],
)
def test_per_task_execution_with_feature_selection(
    store, task_type, estimator_id, parameters, report_kind, notebook_kind
):
    frame = _frame()
    configuration = validate_targetless_execution_configuration(
        str(store.session_id),
        _options(
            task_type,
            estimator_id,
            feature_columns=None,
            estimator_parameters=parameters,
            feature_selection={"method": "correlation_filter", "threshold": 0.99},
        ),
        frame,
        stored_target_column="label",
    )
    assert "label" not in configuration.feature_columns
    result, artifacts, _ = _execute(store, configuration)
    tracking = _assert_tracking(result)
    assert tracking["task_type"] == task_type
    assert any("one-hot" in w for w in tracking["warnings"])
    _assert_deliverables(
        artifacts, report_kind=report_kind, notebook_kind=notebook_kind
    )


def test_composite_execution_with_feature_selection(store):
    configuration = TargetlessCompositionConfiguration.model_validate(
        {
            "operation_kind": "targetless_composition",
            "session_id": str(store.session_id),
            "feature_columns": ["a", "b", "c", "city", "label"],
            "feature_selection": {"method": "correlation_filter", "threshold": 0.99},
            "resource_limits": _targetless_resource_limits().model_dump(),
            "stages": [
                {
                    "stage": "dimensionality_reduction",
                    "estimator_id": "dimensionality_reduction.pca",
                    "output_component_count": 2,
                    "estimator_parameters": {"svd_solver": "arpack"},
                },
                {
                    "stage": "clustering",
                    "estimator_id": "clustering.kmeans",
                    "estimator_parameters": {"n_clusters": 2, "random_state": 3},
                },
            ],
        }
    )
    result, artifacts, config_json = _execute(store, configuration)
    tracking = _assert_tracking(result)
    assert tracking["task_type"] == "dimensionality_reduction"
    provenance = config_json["composition_provenance"]
    assert provenance["status"] == "completed"
    assert provenance["feature_selection"]["status"] == "applied"
    assert provenance["feature_selection"]["excluded_session_target"]["column"] == "label"
    assert result["execution_metadata"]["report_artifact_id"]
    assert result["execution_metadata"]["notebook_artifact_id"]
    _assert_deliverables(
        artifacts,
        report_kind="composition_report",
        notebook_kind="composition_reproduction_notebook",
    )


def test_fallback_execution_is_visible_in_result_and_report(store):
    frame = _frame()
    configuration = validate_targetless_execution_configuration(
        str(store.session_id),
        _options(
            "clustering",
            "clustering.kmeans",
            feature_columns=None,
            estimator_parameters={"n_clusters": 2, "random_state": 3},
            feature_selection={"method": "variance_filter", "threshold": 1e9},
        ),
        frame,
        stored_target_column="label",
    )
    result, artifacts, _ = _execute(store, configuration)
    tracking = _assert_tracking(result, status="fallback_baseline")
    assert tracking["fallback"]["applied"] is True
    assert any("fallback" in w.lower() for w in result["warnings"])
    by_kind = {
        (artifact.meta or {}).get("artifact_kind"): artifact
        for artifact in artifacts
    }
    report = by_kind["clustering_report"]
    html = open(
        (report.meta or {}).get("html_path") or report.file_path, encoding="utf-8"
    ).read()
    assert "fallback" in html.lower()
