"""Focused in-memory clustering and DR handoff contracts."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from app.schemas.execution_configuration import TargetlessResourceLimits
from app.services import clustering_core
from app.services.clustering_core import (
    ClusteringEvaluationError,
    ClusteringFitConfiguration,
    ClusteringFitError,
    ClusteringFitInput,
    ClusteringInputError,
    ClusteringOutputError,
    ClusteringParameterError,
    ClusteringResourceError,
    ClusteringRowAlignment,
    clustering_input_from_dr,
    fit_clustering,
)
from app.services.dimensionality_reduction_execution import (
    execute_dimensionality_reduction,
)
from app.services.execution_configuration import (
    validate_targetless_execution_configuration,
)
from app.services.targetless_preparation import prepare_targetless_features


@pytest.fixture
def limits():
    return TargetlessResourceLimits(
        max_rows=1000, max_features=100, max_memory_mb=128, max_execution_seconds=60
    )


@pytest.fixture
def request_factory(limits):
    def make(estimator="clustering.kmeans", parameters=None, matrix=None):
        if matrix is None:
            matrix = np.array(
                [[0.0, 0.0], [0.1, 0.1], [0.2, 0.1], [8.0, 8.0], [8.1, 8.0], [8.2, 8.1]]
            )
        rows, columns = matrix.shape
        return ClusteringFitInput(
            matrix=matrix,
            row_count=rows,
            feature_count=columns,
            feature_names=tuple(f"f{i}" for i in range(columns)),
            row_alignment=ClusteringRowAlignment(
                "loaded_sample", "source_row_position", tuple(range(rows))
            ),
            configuration=ClusteringFitConfiguration(
                estimator, parameters or {}, limits
            ),
        )

    return make


@pytest.mark.parametrize(
    ("estimator", "parameters"),
    [
        ("clustering.kmeans", {"n_clusters": 2, "random_state": 7}),
        ("clustering.minibatch_kmeans", {"n_clusters": 2, "random_state": 7}),
        ("clustering.dbscan", {"eps": 0.5, "min_samples": 2}),
        ("clustering.agglomerative", {"n_clusters": 2}),
        ("clustering.birch", {"n_clusters": 2}),
    ],
)
def test_all_catalog_clusterers_fit_and_evaluate(
    request_factory, estimator, parameters
):
    request = request_factory(estimator, parameters)
    with threadpool_limits(limits=1):
        outcome = fit_clustering(request)
    assert outcome.estimator_id == estimator
    assert outcome.input_shape == (6, 2)
    assert outcome.assignments.shape == (6,)
    assert outcome.row_alignment is request.row_alignment
    assert outcome.feature_names == request.feature_names
    assert outcome.evaluation["cluster_count"] == 2
    assert "silhouette_score" in outcome.evaluation["metrics"]
    if "random_state" in parameters:
        assert outcome.estimator.get_params()["random_state"] == 7


def test_noise_and_degenerate_evaluation(request_factory):
    request = request_factory("clustering.dbscan", {"eps": 0.01, "min_samples": 3})
    outcome = fit_clustering(request)
    assert outcome.evaluation["noise_count"] == 6
    assert outcome.evaluation["cluster_count"] == 0
    assert outcome.warnings


@pytest.mark.parametrize(
    "change", ["rows", "columns", "names", "mapping", "nan", "inf", "dtype", "rank"]
)
def test_invalid_matrix_contract(request_factory, change):
    request = request_factory()
    if change == "rows":
        request = replace(request, row_count=7)
    elif change == "columns":
        request = replace(request, feature_count=3)
    elif change == "names":
        request = replace(request, feature_names=("one",))
    elif change == "mapping":
        request = replace(
            request, row_alignment=replace(request.row_alignment, mapping=(1,))
        )
    else:
        matrix = request.matrix.copy()
        if change == "rank":
            matrix = matrix.reshape(-1)
        elif change == "dtype":
            matrix = matrix.astype(str)
        else:
            matrix[0, 0] = np.nan if change == "nan" else np.inf
        request = replace(request, matrix=matrix)
    with pytest.raises(ClusteringInputError):
        fit_clustering(request)


def test_sparse_contract_and_resource_limits(request_factory):
    request = request_factory("clustering.agglomerative", {"n_clusters": 2})
    with pytest.raises(ClusteringInputError, match="sparse"):
        fit_clustering(replace(request, matrix=sparse.csr_matrix(request.matrix)))
    sparse_request = request_factory(
        "clustering.kmeans", {"n_clusters": 2}, sparse.csr_matrix(request.matrix)
    )
    with threadpool_limits(limits=1):
        assert fit_clustering(sparse_request).assignments.shape == (6,)
    large = request_factory("clustering.dbscan", matrix=np.zeros((500, 2)))
    small_budget = large.configuration.resource_limits.model_copy(
        update={"max_memory_mb": 1}
    )
    large = replace(
        large, configuration=replace(large.configuration, resource_limits=small_budget)
    )
    with pytest.raises(ClusteringResourceError, match="pairwise"):
        fit_clustering(large)


def test_parameter_fit_output_and_evaluation_failures(request_factory, monkeypatch):
    request = request_factory(parameters={"n_clusters": 1})
    with pytest.raises(ClusteringParameterError):
        fit_clustering(request)
    request = request_factory()

    class Broken:
        def fit_predict(self, _matrix):
            raise RuntimeError("fit failure")

    with pytest.raises(ClusteringFitError):
        fit_clustering(request, prepare_estimator=lambda *_: Broken())

    class Malformed:
        def fit_predict(self, _matrix):
            return np.array([0])

    with pytest.raises(ClusteringOutputError):
        fit_clustering(request, prepare_estimator=lambda *_: Malformed())

    def failed_evaluation(*_args, **_kwargs):
        raise ValueError("evaluation failure")

    monkeypatch.setattr(clustering_core, "evaluate_clustering", failed_evaluation)
    with threadpool_limits(limits=1), pytest.raises(ClusteringEvaluationError):
        fit_clustering(request)


def test_actual_dr_handoff_uses_projection_and_preserves_rows(monkeypatch, limits):
    frame = pd.DataFrame(
        {
            "a": [0.0, 0.1, 0.2, 8.0, 8.1, 8.2],
            "b": [1.0, 2.0, 1.0, 8.0, 9.0, 8.0],
            "c": [3.0, 1.0, 2.0, 5.0, 6.0, 4.0],
        }
    )
    frame.attrs["_source_row_ids"] = [10, 12, 14, 21, 22, 30]
    frame.attrs["_source_row_id_kind"] = "source_row_position"
    frame.attrs["_source_row_scope"] = "loaded_sample"
    config = validate_targetless_execution_configuration(
        "session",
        {
            "operation_kind": "targetless",
            "task_type": "dimensionality_reduction",
            "estimator_id": "dimensionality_reduction.pca",
            "feature_columns": ["a", "b", "c"],
            "estimator_parameters": {"n_components": 2, "svd_solver": "full"},
        },
        frame,
    )
    prepared = prepare_targetless_features(frame, config, defer_dense_conversion=True)
    from app.core import model_catalog

    spec = model_catalog.get_estimator_spec(config.estimator_id)

    def make_dr():
        return spec.factory().set_params(**config.estimator_parameters)

    with threadpool_limits(limits=1):
        dr = execute_dimensionality_reduction(
            spec, prepared, config, prepare_estimator=make_dr, checkpoint=lambda _: None
        )
    request = clustering_input_from_dr(
        dr, ClusteringFitConfiguration("clustering.kmeans", {"n_clusters": 2}, limits)
    )
    assert (
        request.matrix is dr.transformed_values
        and request.matrix is not prepared.matrix
    )
    assert request.feature_names == dr.output_feature_names
    assert request.row_alignment.mapping is dr.source_row_mapping
    assert request.row_alignment.scope == "loaded_sample"
    assert request.row_alignment.mapping == (10, 12, 14, 21, 22, 30)
    received = []
    original = KMeans.fit_predict

    def observe(estimator, matrix, *args, **kwargs):
        received.append(matrix)
        return original(estimator, matrix, *args, **kwargs)

    monkeypatch.setattr(KMeans, "fit_predict", observe)
    with threadpool_limits(limits=1):
        result = fit_clustering(request)
    assert received[0] is dr.transformed_values
    assert result.row_alignment is request.row_alignment
    for malformed in (
        replace(dr, output_shape=(6, 3)),
        replace(dr, source_row_mapping_sha256="0" * 64),
        replace(dr, output_feature_names=("one",)),
    ):
        with pytest.raises(ClusteringInputError):
            clustering_input_from_dr(malformed, request.configuration)
