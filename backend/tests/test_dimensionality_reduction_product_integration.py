"""Focused Pipeline Agent, History, and Registry integration for DR runs."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.agents.pipeline_agent import executor
from app.agents.pipeline_agent.planning import prepare_request_plan
from app.agents.pipeline_agent.tools import ToolValidationError, get_tool_schemas, validate_tool_arguments
from app.api.routes import artifacts, runs
from app.config.settings import settings
from app.core import model_catalog, report_generator
from app.db.models import AnalysisRun, Artifact
from app.services.agent_response import build_agent_user_response
from app.services.run_history import list_run_history
from tests.test_targetless_execution import _dimensionality_reduction_frame, targetless_store as _targetless_store
from app.services.targetless_artifacts import load_dimensionality_reduction_result_artifact


@pytest.fixture
def dr_store():
    yield from _targetless_store.__wrapped__()


def _options(**overrides):
    return {
        "task_type": "dimensionality_reduction",
        "estimator_id": "dimensionality_reduction.pca",
        "feature_columns": ["signal", "aux", "third"],
        "estimator_parameters": {"n_components": 1, "svd_solver": "arpack"},
        **overrides,
    }


@pytest.mark.parametrize(("message", "intent"), [
    ("Run dimensionality reduction on these features.", "run_dimensionality_reduction"),
    ("Run PCA on this dataset.", "run_dimensionality_reduction"),
    ("Plan dimensionality reduction for this dataset.", "plan_dimensionality_reduction"),
    ("Explain PCA", "answer_or_retrieve"),
    ("Analyze this dataset without a target", "run_full_analysis"),
    ("Cluster these records", "run_clustering"),
    ("Use PCA results to cluster these records", "run_clustering"),
    ("Detect anomalies in these records", "run_anomaly_detection"),
])
def test_explicit_selection_and_existing_intents(message, intent):
    plan = prepare_request_plan(session_id="session", user_message=message)
    assert plan.intent == intent
    if intent not in {"run_dimensionality_reduction", "plan_dimensionality_reduction"}:
        assert "run_dimensionality_reduction" not in plan.allowed_tools


def test_catalog_tool_contract_and_parameter_validation():
    plan = prepare_request_plan(session_id="session", user_message="Run dimensionality reduction.")
    tool = next(item["function"] for item in get_tool_schemas(set(plan.allowed_tools))
                if item["function"]["name"] == "run_dimensionality_reduction")
    assert tool["parameters"]["properties"]["estimator_id"]["enum"] == [
        spec.id for spec in model_catalog.list_estimators("dimensionality_reduction")
    ]
    assert validate_tool_arguments("run_dimensionality_reduction", _options()) == _options()
    with pytest.raises(ToolValidationError, match="Unsupported estimator parameter"):
        validate_tool_arguments("run_dimensionality_reduction", _options(estimator_parameters={"eps": 2}))
    with pytest.raises(ToolValidationError):
        validate_tool_arguments("run_dimensionality_reduction", _options(task_type="clustering"))
    with pytest.raises(ToolValidationError):
        validate_tool_arguments("run_dimensionality_reduction", _options(feature_columns=[]))


def test_existing_clustering_agent_dispatch(dr_store, monkeypatch):
    frame = _dimensionality_reduction_frame()
    run_id = str(uuid.uuid4())
    monkeypatch.setattr(executor.core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(executor, "_check_run_cancellation", lambda *_args: None)
    monkeypatch.setattr(executor, "record_effective_configuration", lambda *_args, **_kwargs: "execution")
    calls = []
    monkeypatch.setattr(executor, "execute_targetless_configuration", lambda config, *_args, **_kwargs: calls.append(config) or {
        "estimator_id": config.estimator_id, "estimator_name": "K-Means", "processed_row_count": len(frame),
        "input_feature_count": 2, "clustering_summary": {"cluster_count": 2}, "warnings": [],
        "model_artifact_id": "model", "result_artifact_id": "result",
    })
    with dr_store.factory() as db:
        db.add(AnalysisRun(id=run_id, session_id=dr_store.session_id, requested_by=dr_store.owner_id,
                           status="running", task_id=run_id, config_json={"execution_kind": "agent"}))
        db.commit()
        outcome = executor.execute_tool(str(dr_store.session_id), "run_clustering", {
            "estimator_id": "clustering.kmeans", "feature_columns": ["signal", "aux"],
            "estimator_parameters": {"n_clusters": 2},
        }, db, run_id=run_id, user_id=str(dr_store.owner_id))
        assert outcome["ok"] and calls[0].task_type == "clustering"
        assert db.get(AnalysisRun, run_id).config_json["agent_targetless_execution"]["task_type"] == "clustering"


def test_history_filters_keep_legacy_records_readable(dr_store):
    with dr_store.factory() as db:
        for config in (
            {"execution_kind": "targetless", "execution_configuration": {"task_type": "clustering"}},
            {"execution_kind": "targetless", "execution_configuration": {"task_type": "anomaly_detection"}},
            {"execution_kind": "standard_automl", "execution_configuration": {"task_type": "regression"}},
        ):
            run_id = str(uuid.uuid4())
            db.add(AnalysisRun(id=run_id, session_id=dr_store.session_id, requested_by=dr_store.owner_id,
                               status="succeeded", task_id=run_id, config_json=config))
        db.commit()
        for task in ("clustering", "anomaly_detection", "regression"):
            page = list_run_history(db, owner_id=str(dr_store.owner_id), task_type=task)
            assert page["total"] == 1 and page["items"][0]["dimensionality_reduction_summary"] is None


def test_approved_plan_and_run_artifact_surfaces(dr_store, monkeypatch, tmp_path):
    store = dr_store
    frame = _dimensionality_reduction_frame()
    frame.attrs["_source_row_ids"] = [float(value) for value in frame.attrs["_source_row_ids"]]
    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(
        report_generator,
        "_render_pdf_in_worker",
        lambda _html, path, **_kwargs: path.write_bytes(b"%PDF-test"),
    )
    monkeypatch.setattr(executor.core_execution_service, "load_dataset", lambda *_args: frame)
    monkeypatch.setattr(executor, "_check_run_cancellation", lambda *_args: None)
    monkeypatch.setattr(executor, "is_cancellation_requested", lambda *_args: False)
    monkeypatch.setattr(runs.run_agent_task, "apply_async", lambda **_kwargs: None)
    run_id = str(uuid.uuid4())
    with store.factory() as db:
        db.add(AnalysisRun(id=run_id, session_id=store.session_id, requested_by=store.owner_id,
                           status="running", task_id=run_id, config_json={"execution_kind": "agent"}))
        db.commit()
        proposed = executor.execute_tool(str(store.session_id), "propose_dimensionality_reduction_plan",
                                         _options(), db, run_id=run_id, user_id=str(store.owner_id))
        assert proposed["ok"] and proposed["status"] == "awaiting_approval"
        pending = runs.get_run_status(run_id, db, SimpleNamespace(id=store.owner_id)).pending_dimensionality_reduction_plan
        assert pending and pending.plan_id == proposed["plan_id"]
        runs.approve_plan(run_id, runs.PlanApprovalRequest(plan_id=pending.plan_id), db, SimpleNamespace(id=store.owner_id))
        db.get(AnalysisRun, run_id).status = "running"
        db.commit()
        changed = executor.execute_tool(str(store.session_id), "run_dimensionality_reduction",
                                        _options(estimator_parameters={"n_components": 2, "svd_solver": "arpack"}),
                                        db, run_id=run_id, user_id=str(store.owner_id))
        assert not changed["ok"] and "approved plan" in changed["error"]
        outcome = executor.execute_tool(str(store.session_id), "run_dimensionality_reduction", _options(),
                                        db, run_id=run_id, user_id=str(store.owner_id))
        assert outcome["ok"], outcome
        db.get(AnalysisRun, run_id).status = "succeeded"
        db.commit()
        response = build_agent_user_response(run_status="completed", session_id=str(store.session_id), run_id=run_id,
            tool_results=[{"name": "run_dimensionality_reduction", "success": True, "result": outcome}])
        assert response.dimensionality_reduction.run_id == run_id
        assert response.dimensionality_reduction.model_artifact_id == outcome["model_artifact_id"]
        assert response.dimensionality_reduction.report_available and response.dimensionality_reduction.notebook_available
        assert "transformed_values" not in response.model_dump_json()
        assert response.results[0].href.endswith(f"run_id={run_id}")
        second_id = str(uuid.uuid4())
        db.add(AnalysisRun(id=second_id, session_id=store.session_id, requested_by=store.owner_id,
                           status="running", task_id=second_id, config_json={"execution_kind": "agent"}))
        db.commit()
        second = executor.execute_tool(str(store.session_id), "run_dimensionality_reduction",
                                       _options(estimator_id="dimensionality_reduction.truncated_svd",
                                                estimator_parameters={"n_components": 1, "random_state": 3}),
                                       db, run_id=second_id, user_id=str(store.owner_id))
        assert second["ok"], second
        db.get(AnalysisRun, second_id).status = "succeeded"
        db.commit()
        history = list_run_history(db, owner_id=str(store.owner_id), task_type="dimensionality_reduction",
                                   has_targetless_model=True, page_size=1)
        assert history["total"] == 2 and history["has_next"]
        scoped = list_run_history(db, owner_id=str(store.owner_id), task_type="dimensionality_reduction",
                                  run_id=run_id, session_id=str(store.session_id))
        entry = scoped["items"][0]
        assert entry["id"] == run_id and entry["operation_kind"] == "agent_targetless"
        summary = entry["dimensionality_reduction_summary"]
        assert summary["model_artifact_id"] == outcome["model_artifact_id"]
        assert summary["result_artifact_id"] == outcome["result_artifact_id"]
        assert summary["report_artifact_id"] and summary["notebook_artifact_id"]
        listing = artifacts.list_artifacts(str(store.session_id), db, SimpleNamespace(id=store.owner_id))
        model = next(item for item in listing if item.id == summary["model_artifact_id"])
        assert model.run_id == run_id and model.manifest_schema_version == 3
        assert model.capabilities["transform"] and model.prepared_feature_count == 3
        assert model.output_feature_names == summary["output_component_names"]
        loaded = load_dimensionality_reduction_result_artifact(
            db, session_id=str(store.session_id), artifact_id=summary["result_artifact_id"], user_id=str(store.owner_id),
        )
        assert loaded["source_row_mapping"][0] == 2000.0
        assert {item.id for item in listing if item.run_id == run_id} >= {
            summary["report_artifact_id"], summary["notebook_artifact_id"], summary["result_artifact_id"],
        }
        second_history = list_run_history(db, owner_id=str(store.owner_id), run_id=second_id)["items"][0]
        second_summary = second_history["dimensionality_reduction_summary"]
        assert second_summary["model_artifact_id"] == second["model_artifact_id"]
        assert second_summary["report_artifact_id"] != summary["report_artifact_id"]
        assert second_summary["notebook_artifact_id"] != summary["notebook_artifact_id"]
        assert len(db.scalars(select(Artifact)).all()) == 8
