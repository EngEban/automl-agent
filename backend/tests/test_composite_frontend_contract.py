"""Focused contracts used by the composite frontend."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests import test_targetless_composite_inference as inference_tests
from tests import test_targetless_composition_execution as composition_tests
from app.services.dimensionality_reduction_visualization import sample_composite_projection

frame = composition_tests.frame
queued = composition_tests.queued
targetless_store = composition_tests.targetless_store
completed = inference_tests.completed


def test_composition_request_uses_server_limits(targetless_store):
    from app.api.routes.runs import TargetlessRunRequest

    config = composition_tests.configuration(targetless_store).model_dump(mode="json")
    limits = config.pop("resource_limits")
    request = TargetlessRunRequest(session_id=str(targetless_store.session_id), execution_configuration=config)
    assert request.execution_configuration.resource_limits.model_dump() == limits


def test_composite_status_and_visualization(targetless_store, completed, monkeypatch):
    from app.api.routes import artifacts, runs, visualizations

    monkeypatch.setattr(runs, "reconcile_run_task_state", lambda *_: None)
    user = SimpleNamespace(id=targetless_store.owner_id)
    with targetless_store.factory() as db:
        status = runs.get_run_status(completed, db, user)
        provenance = status.composition_provenance
        assert provenance and provenance.status == "completed"
        view = visualizations.get_composite_visualization(
            str(targetless_store.session_id), db, user, run_id=completed, x=0, y=1, limit=5)
        assert view.result_artifact_id == provenance.stages[0].artifacts.result_artifact_id
        assert view.clustering_result_artifact_id == provenance.stages[1].artifacts.result_artifact_id
        assert view.sample_count == 5 and view.row_count == 16
        assert all(isinstance(point["cluster_id"], int) for point in view.data)
        listed = artifacts.list_artifacts(str(targetless_store.session_id), db, user)
        models = [item for item in listed if item.run_id == completed and item.artifact_kind == "fitted_model"]
        assert {item.composition_stage for item in models} == {"dimensionality_reduction", "clustering"}
        cluster = next(item for item in models if item.composition_stage == "clustering")
        assert "predict" in cluster.new_row_operations and cluster.dependency_compatibility == "verified"


def test_composite_sample_rejects_mismatched_mapping():
    matrix = np.arange(6).reshape(3, 2)
    with pytest.raises(ValueError, match="mappings"):
        sample_composite_projection(matrix, [1, 2, 3], [1, 3, 2], [0, 1, -1], ["PC1", "PC2"], 0, 1, 2)
    with pytest.raises(ValueError, match="mappings"):
        sample_composite_projection(matrix, [1, 2, 3], [1, 2, 3], [0], ["PC1", "PC2"], 0, 1, 2)
    points = sample_composite_projection(matrix, [1, 2, 3], [1, 2, 3], [0, 1, -1], ["PC1", "PC2"], 0, 1, 2)
    assert [point["cluster_id"] for point in points] == [0, -1]
