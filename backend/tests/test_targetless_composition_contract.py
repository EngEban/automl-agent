"""Focused contracts for explicitly selected DR and clustering composition."""
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.core import model_catalog
from app.schemas.targetless_composition import (
    CompositionProvenance,
    RowAlignmentProvenance,
    TargetlessCompositionConfiguration,
)
from app.services.execution_configuration import _targetless_resource_limits
from app.services.targetless_composition_validation import (
    composition_capability_requirements,
    composition_stage_parameters,
)


@pytest.fixture
def composition():
    return {
        "operation_kind": "targetless_composition",
        "session_id": "session-1",
        "feature_columns": ["a", "b"],
        "resource_limits": _targetless_resource_limits().model_dump(),
        "stages": [
            {"stage": "dimensionality_reduction", "estimator_id": "dimensionality_reduction.pca",
             "output_component_count": 3},
            {"stage": "clustering", "estimator_id": "clustering.kmeans"},
        ],
    }


def test_explicit_configuration_uses_catalog_defaults_and_declared_dimensions(composition):
    config = TargetlessCompositionConfiguration.model_validate(composition)
    dr, clustering = composition_stage_parameters(config)
    assert dr["n_components"] == 3  # Raw columns do not determine prepared width.
    assert clustering["n_clusters"] == 3
    assert TargetlessCompositionConfiguration.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize("change", ["operation", "dr", "clustering", "order", "extra"])
def test_both_ordered_stages_and_explicit_operation_are_required(composition, change):
    if change == "operation":
        del composition["operation_kind"]
    elif change == "dr":
        composition["stages"].pop(0)
    elif change == "clustering":
        composition["stages"].pop()
    elif change == "order":
        composition["stages"].reverse()
    else:
        composition["target_column"] = None
    with pytest.raises(ValidationError):
        TargetlessCompositionConfiguration.model_validate(composition)


@pytest.mark.parametrize(("index", "estimator"), [
    (0, "dimensionality_reduction.unknown"), (1, "clustering.unknown"),
    (0, "clustering.kmeans"), (1, "dimensionality_reduction.pca"),
])
def test_unknown_and_wrong_task_estimators_are_rejected(composition, index, estimator):
    composition["stages"][index]["estimator_id"] = estimator
    with pytest.raises(ValidationError, match="stage"):
        TargetlessCompositionConfiguration.model_validate(composition)


@pytest.mark.parametrize(("index", "parameters"), [
    (0, {"unknown": 1}), (0, {"n_components": 2}), (0, {"n_components": True}),
    (1, {"n_clusters": 1}), (1, {"n_clusters": "3"}), (1, {"unknown": 1}),
])
def test_stage_parameter_validation(composition, index, parameters):
    composition["stages"][index]["estimator_parameters"] = parameters
    with pytest.raises(ValidationError, match="stage"):
        TargetlessCompositionConfiguration.model_validate(composition)


@pytest.mark.parametrize("count", [0, -1, 10_001, 1.5, True])
def test_invalid_component_counts(composition, count):
    composition["stages"][0]["output_component_count"] = count
    with pytest.raises(ValidationError):
        TargetlessCompositionConfiguration.model_validate(composition)


def test_preprocessing_and_cluster_parameter_combinations(composition):
    composition["stages"][0]["estimator_id"] = "dimensionality_reduction.nmf"
    with pytest.raises(ValidationError, match="minmax"):
        TargetlessCompositionConfiguration.model_validate(composition)
    composition["preprocessing"] = {"nonnegative_transform": "minmax"}
    composition["stages"][1].update(estimator_id="clustering.agglomerative",
                                     estimator_parameters={"linkage": "ward", "metric": "cosine"})
    with pytest.raises(ValidationError, match="Ward"):
        TargetlessCompositionConfiguration.model_validate(composition)


def test_required_catalog_capability_is_checked(composition, monkeypatch):
    original = model_catalog.supported_methods_for

    def without_transform(spec, parameters=None):
        return tuple(method for method in original(spec, parameters) if method != "transform")

    monkeypatch.setattr(model_catalog, "supported_methods_for", without_transform)
    with pytest.raises(ValidationError, match="fit_transform and transform"):
        TargetlessCompositionConfiguration.model_validate(composition)


@pytest.mark.parametrize(("estimator", "predict"), [
    ("kmeans", True), ("minibatch_kmeans", True), ("birch", True),
    ("dbscan", False), ("agglomerative", False),
])
def test_capabilities_require_runtime_facts(composition, estimator, predict):
    composition["stages"][1]["estimator_id"] = f"clustering.{estimator}"
    requirements = composition_capability_requirements(TargetlessCompositionConfiguration.model_validate(composition))
    assert requirements.clustering_predict_declared is predict
    assert not requirements.new_row_assignment_available
    confirmed = type(requirements).model_validate({**requirements.model_dump(), "preprocessing_available": True,
                                                  "artifacts_compatible": True, "resources_permit_request": True})
    assert confirmed.new_row_assignment_available is predict


def test_ordered_state_transitions_and_failure(composition):
    config = TargetlessCompositionConfiguration.model_validate(composition)
    initial = CompositionProvenance.from_configuration(config, "run-1")
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError, match="Clustering requires"):
        initial.transition("clustering", "running", now)
    running = initial.transition("dimensionality_reduction", "running", now)
    failed = running.transition("dimensionality_reduction", "failed", now + timedelta(seconds=1))
    assert failed.status == "failed" and failed.stages[1].status == "skipped"
    with pytest.raises(ValueError, match="terminal"):
        failed.transition("clustering", "running", now)
    completed = running.transition("dimensionality_reduction", "completed", now)
    completed = completed.transition("clustering", "running", now).transition("clustering", "completed", now)
    assert completed.status == "completed"
    cancelled = completed.model_dump()
    cancelled["stages"][1]["status"] = "failed"
    with pytest.raises(ValidationError, match="Invalid composition status"):
        CompositionProvenance.model_validate(cancelled)


def test_cancellation_and_bounded_row_provenance(composition):
    initial = CompositionProvenance.from_configuration(TargetlessCompositionConfiguration.model_validate(composition), "run-1")
    now = datetime.now(timezone.utc)
    cancelled = initial.transition("dimensionality_reduction", "cancelled", now)
    assert cancelled.status == "cancelled" and cancelled.stages[1].status == "skipped"
    for scope in ("full_source", "loaded_sample", "provided_frame"):
        alignment = RowAlignmentProvenance(scope=scope, id_kind="loaded_row_position", row_count=4,
                                           mapping_sha256="a" * 64)
        snapshot = CompositionProvenance.model_validate({**initial.model_dump(), "row_alignment": alignment})
        assert snapshot.row_alignment.scope == scope
    with pytest.raises(ValidationError):
        RowAlignmentProvenance(scope="full_source", id_kind="source_row_position", row_count=4, mapping=[1, 2])


def test_provenance_rejects_misaligned_shapes_and_large_payloads(composition):
    initial = CompositionProvenance.from_configuration(TargetlessCompositionConfiguration.model_validate(composition), "run-1")
    data = initial.model_dump()
    data["stages"][0]["output_dimensions"] = {"rows": 10, "columns": 3}
    data["stages"][1]["input_dimensions"] = {"rows": 10, "columns": 2}
    with pytest.raises(ValidationError, match="dimensions must match"):
        CompositionProvenance.model_validate(data)
    data = initial.model_dump()
    data["stages"][0]["approved_parameters"]["matrix"] = [[1, 2]]
    with pytest.raises(ValidationError):
        CompositionProvenance.model_validate(data)
