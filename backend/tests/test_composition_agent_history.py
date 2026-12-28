"""Focused integration coverage for composite planning and history."""
from types import SimpleNamespace

import pytest

from tests import test_targetless_composition_execution as composition_tests
from app.agents.pipeline_agent import executor
from app.agents.pipeline_agent.planning import prepare_request_plan
from app.agents.pipeline_agent.tools import get_tool_schemas, validate_tool_arguments
from app.db.models import AnalysisRun, Artifact
from app.services.composition_history import composition_summary
from app.services.run_history import list_run_history

frame = composition_tests.frame
targetless_store = composition_tests.targetless_store


def proposal():
    return {
        "feature_columns": ["a", "b", "c"], "preprocessing": {},
        "dr_estimator_id": "dimensionality_reduction.pca", "dr_parameters": {"svd_solver": "full"},
        "output_component_count": 2, "clustering_estimator_id": "clustering.kmeans",
        "clustering_parameters": {"n_clusters": 2, "random_state": 17},
        "max_metric_rows": 20,
    }


def test_explicit_composite_intent_and_independent_tools():
    def plan(message):
        return prepare_request_plan(session_id="session", user_message=message)

    assert plan("Run PCA then clustering").allowed_tools >= {"propose_composition_plan"}
    assert "run_composition" not in plan("Run PCA then clustering").allowed_tools
    assert "run_composition" not in plan("Run analysis without a target").allowed_tools
    assert "propose_composition_plan" not in plan("Explain PCA then clustering").allowed_tools
    assert "run_dimensionality_reduction" in plan("Run PCA").allowed_tools
    assert "run_clustering" in plan("Run clustering").allowed_tools
    assert {item["function"]["name"] for item in get_tool_schemas()} >= {
        "propose_composition_plan", "run_composition",
    }
    validate_tool_arguments("propose_composition_plan", proposal())
    assert prepare_request_plan(session_id="session", user_message="resume",
                                approved_composition={"operation_kind": "targetless_composition"}).intent == "run_composition"


def test_approved_composition_and_history(targetless_store, frame, monkeypatch, tmp_path):
    from app.config.settings import settings
    from app.services import core_execution_service

    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(core_execution_service, "load_dataset", lambda *_: frame)
    monkeypatch.setattr(executor, "_check_run_cancellation", lambda *_: None)
    monkeypatch.setattr(executor, "is_cancellation_requested", lambda *_: False)
    store = targetless_store
    with store.factory() as db:
        run = AnalysisRun(session_id=store.session_id, requested_by=store.owner_id, status="running")
        db.add(run)
        db.commit()
        rid = str(run.id)
        with pytest.raises(ValueError, match="approve"):
            executor._tool_run_composition(str(store.session_id), {}, db, run_id=rid, user_id=str(store.owner_id))
        pending = executor._tool_propose_composition_plan(str(store.session_id), proposal(), db,
                                                          run_id=rid, user_id=str(store.owner_id))
        plan = executor.get_latest_plan_for_run(db, rid)
        assert pending["plan_id"] == str(plan.id)
        assert plan.plan_json["execution_configuration"]["stages"][1]["evaluation"]["max_metric_rows"] == 20
        plan.approval_status = "approved"
        db.commit()
        result = executor._tool_run_composition(str(store.session_id), {}, db, run_id=rid, user_id=str(store.owner_id))
        assert result["run_id"] == rid and result["fitted_row_count"] == len(frame)
        assert "matrix" not in result
        from app.services.agent_response import build_agent_user_response
        response = build_agent_user_response(
            run_status="completed", session_id=str(store.session_id), run_id=rid,
            tool_results=[{"name": "run_composition", "success": True, "result": result}],
        )
        assert response.composition.run_id == rid
        assert response.results[0].href.endswith(f"run_id={rid}")
        run.status = "succeeded"
        db.commit()
        page = list_run_history(db, owner_id=str(store.owner_id), task_type="targetless_composition", page_size=1)
        assert page["total"] == 1
        item = page["items"][0]
        summary = item["composition_summary"]
        assert summary["prediction_available"]
        assert [s["status"] for s in summary["stages"]] == ["completed", "completed"]
        assert all(s["artifacts_available"] for s in summary["stages"])
        # P6: composition execution itself registers report + notebook deliverables.
        linked = list_run_history(db, owner_id=str(store.owner_id), run_id=rid)["items"][0]["composition_summary"]
        assert linked["report_artifact_id"] and linked["notebook_artifact_id"]
        deliverables = {str(a.id): a for a in db.query(Artifact).all()
                        if a.artifact_type in {"report", "notebook"}}
        assert deliverables[linked["report_artifact_id"]].meta["artifact_kind"] == "composition_report"
        assert deliverables[linked["notebook_artifact_id"]].meta["artifact_kind"] == \
            "composition_reproduction_notebook"
        artifacts = {str(a.id): a for a in db.query(Artifact).all()}
        refs = summary["stages"][1]["artifacts"]
        del artifacts[refs["model_artifact_id"]]
        missing = composition_summary(run.config_json, rid, store.session_id, run.status, artifacts, {})
        assert not missing["prediction_available"]
        assert not missing["stages"][1]["artifacts_available"]
        from app.services import composition_history
        project = composition_history.project_targetless_metadata
        def incompatible(artifact):
            metadata = project(artifact)
            return {**metadata, "dependency_compatibility": "incompatible"} if metadata else metadata
        monkeypatch.setattr(composition_history, "project_targetless_metadata", incompatible)
        incompatible_summary = composition_summary(run.config_json, rid, store.session_id, run.status,
                                                   {str(a.id): a for a in db.query(Artifact).all()}, {})
        assert not incompatible_summary["prediction_available"]
        assert list_run_history(db, owner_id=str(store.owner_id), task_type="clustering")["total"] == 0


def test_partial_and_cancelled_history_states():
    from datetime import datetime, timezone
    from app.schemas.targetless_composition import CompositionProvenance
    from tests.test_targetless_composition_execution import configuration

    config = configuration(SimpleNamespace(session_id="session"))
    snapshot = CompositionProvenance.from_configuration(config, "run")
    now = datetime.now(timezone.utc)
    running = snapshot.transition("dimensionality_reduction", "running", now)
    failed = running.transition("dimensionality_reduction", "failed", now)
    cancelled = running.transition("dimensionality_reduction", "cancelled", now)
    for state in (failed, cancelled):
        summary = composition_summary({"composition_provenance": state.model_dump(mode="json")},
                                      "run", "session", state.status, {}, {})
        assert summary["stages"][1]["status"] == "skipped"
        assert not summary["prediction_available"]
