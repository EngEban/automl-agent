"""Targetless configuration validation for production clustering models."""
from __future__ import annotations

import pandas as pd
import pytest

from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.config.settings import settings
from app.core.model_catalog import get_estimator_spec
from app.services.execution_configuration import validate_targetless_execution_configuration


def options(estimator_id: str, **parameters):
    return TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="clustering",
        estimator_id=estimator_id,
        feature_columns=["x", "y"],
        evaluation_target_column="reference",
        estimator_parameters=parameters,
    )


@pytest.fixture
def frame():
    return pd.DataFrame(
        {"x": [0.0, 0.1, 0.2, 8.0, 8.1, 8.2], "y": [0.0, 0.1, 0.2, 8.0, 8.1, 8.2],
         "reference": ["a", "a", "a", "b", "b", "b"]}
    )


@pytest.mark.parametrize(
    "estimator_id",
    [
        "clustering.kmeans",
        "clustering.minibatch_kmeans",
        "clustering.dbscan",
        "clustering.agglomerative",
        "clustering.birch",
    ],
)
def test_each_production_clusterer_validates_without_using_evaluation_target(frame, estimator_id):
    configuration = validate_targetless_execution_configuration(
        "session-cluster", options(estimator_id), frame
    )

    assert configuration.estimator_id == estimator_id
    assert configuration.feature_columns == ["x", "y"]
    assert configuration.evaluation_target_column == "reference"
    from app.core.model_catalog import effective_estimator_parameters

    assert configuration.estimator_parameters == effective_estimator_parameters(
        get_estimator_spec(estimator_id)
    )


@pytest.mark.parametrize(
    ("estimator_id", "parameters", "message"),
    [
        ("clustering.kmeans", {"n_clusters": 7}, "cannot exceed the number of rows"),
        ("clustering.kmeans", {"tol": 0.1}, "Unsupported estimator parameter"),
        ("clustering.dbscan", {"eps": 0}, "must be at least"),
        ("clustering.agglomerative", {"linkage": "ward", "metric": "manhattan"}, "Ward linkage requires"),
        ("clustering.agglomerative", {"distance_threshold": 1.0}, "set n_clusters to null"),
    ],
)
def test_invalid_parameters_and_cross_parameter_constraints_are_rejected(
    frame, estimator_id, parameters, message
):
    with pytest.raises(ValueError, match=message):
        validate_targetless_execution_configuration(
            "session-cluster", options(estimator_id, **parameters), frame
        )


def test_agglomerative_threshold_requires_null_cluster_count(frame):
    configuration = validate_targetless_execution_configuration(
        "session-cluster",
        options("clustering.agglomerative", n_clusters=None, distance_threshold=2.0),
        frame,
    )
    assert configuration.estimator_parameters == {
        "linkage": "ward",
        "metric": "euclidean",
        "n_clusters": None,
        "distance_threshold": 2.0,
    }


def test_estimator_specific_row_and_pairwise_memory_limits_apply_before_queueing(monkeypatch):
    too_many_dbscan_rows = pd.DataFrame(
        {"x": range(10_001), "y": range(10_001), "reference": ["label"] * 10_001}
    )
    with pytest.raises(ValueError, match="limited to 10,000 rows"):
        validate_targetless_execution_configuration(
            "session-cluster",
            options("clustering.dbscan"),
            too_many_dbscan_rows,
        )

    monkeypatch.setattr(settings, "TARGETLESS_MAX_MEMORY_MB", 1)
    large_pairwise = pd.DataFrame(
        {"x": range(400), "y": range(400), "reference": ["label"] * 400}
    )
    with pytest.raises(ValueError, match="pairwise work"):
        validate_targetless_execution_configuration(
            "session-cluster",
            options("clustering.agglomerative"),
            large_pairwise,
        )
