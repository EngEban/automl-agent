"""Focused catalog and sklearn 1.5.1 contracts for clustering estimators."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from app.core import model_catalog
from app.services.model_catalog import list_model_catalog


EXPECTED_CLUSTERING_IDS = {
    "clustering.kmeans",
    "clustering.minibatch_kmeans",
    "clustering.dbscan",
    "clustering.agglomerative",
    "clustering.birch",
}


def test_catalog_and_api_declare_exactly_the_five_supported_clusterers():
    entries = model_catalog.list_estimators("clustering")
    assert {entry.id for entry in entries} == EXPECTED_CLUSTERING_IDS
    assert len(entries) == 5

    public = {entry.id: entry for entry in list_model_catalog("clustering")}
    assert set(public) == EXPECTED_CLUSTERING_IDS
    for entry in entries:
        capabilities = model_catalog.operation_capabilities(entry)
        assert entry.requires_target is False
        assert entry.task_type == "clustering"
        assert "fit_predict" in entry.supported_methods
        assert capabilities["fitted_dataset_outputs"] == ["fit_predict"]
        assert capabilities["output_semantics"]["fit_predict"] == "fitted_row_cluster_assignment"
        assert public[entry.id].requires_target is False
        assert public[entry.id].output_semantics == capabilities["output_semantics"]
        assert entry.max_training_rows is not None
        assert entry.parameter_schemas


@pytest.mark.parametrize(
    ("estimator_id", "supports_new_rows", "supports_sparse"),
    [
        ("clustering.kmeans", True, True),
        ("clustering.minibatch_kmeans", True, True),
        ("clustering.dbscan", False, True),
        ("clustering.agglomerative", False, False),
        ("clustering.birch", True, True),
    ],
)
def test_capabilities_match_installed_sklearn_methods_and_input_support(
    estimator_id, supports_new_rows, supports_sparse
):
    spec = model_catalog.get_estimator_spec(estimator_id, task_type="clustering")
    estimator = spec.factory()
    assert ("predict" in spec.supported_methods) is supports_new_rows
    assert callable(getattr(estimator, "fit_predict", None))
    assert callable(getattr(estimator, "predict", None)) is supports_new_rows
    assert spec.supports_sparse_input is supports_sparse

    dense = np.array(
        [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]],
        dtype=float,
    )
    matrix = sparse.csr_matrix(dense) if supports_sparse else dense
    fitted_labels = estimator.fit_predict(matrix)
    assert fitted_labels.shape == (len(dense),)
    if supports_new_rows:
        assert estimator.predict(matrix[:2]).shape == (2,)


def test_clustering_is_excluded_from_supervised_selection_contracts():
    from app.agents.pipeline_agent.tools import _MODEL_SELECTION_ITEMS
    from app.core.model_selector import MODEL_REGISTRY

    assert len(model_catalog.list_estimators("classification")) == 17
    assert len(model_catalog.list_estimators("regression")) == 16
    assert len(MODEL_REGISTRY["classification"]) == 17
    assert len(MODEL_REGISTRY["regression"]) == 16
    assert not any(identifier.startswith("clustering.") for identifier in _MODEL_SELECTION_ITEMS)


def test_parameter_defaults_are_safe_and_catalog_construction_is_lazy(monkeypatch):
    import sklearn.cluster

    names = (
        "KMeans",
        "MiniBatchKMeans",
        "DBSCAN",
        "AgglomerativeClustering",
        "Birch",
    )
    calls = []
    originals = {name: getattr(sklearn.cluster, name) for name in names}

    def tracked(name):
        def construct(*args, **kwargs):
            calls.append(name)
            return originals[name](*args, **kwargs)
        return construct

    for name in names:
        monkeypatch.setattr(sklearn.cluster, name, tracked(name))
    for spec in model_catalog.list_estimators("clustering"):
        assert spec.default_parameters
        assert callable(spec.factory)
    assert calls == []
    assert model_catalog.list_estimators("clustering")
    assert calls == []
