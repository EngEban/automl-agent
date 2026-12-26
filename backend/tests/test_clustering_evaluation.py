"""Edge cases for bounded, noise-aware clustering evaluation."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from app.services.clustering_evaluation import evaluate_clustering


def test_separated_clusters_receive_internal_metrics_and_cluster_sizes():
    matrix = np.array(
        [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [8.0, 8.0], [8.1, 8.0], [8.0, 8.1]]
    )
    labels = np.array([0, 0, 0, 1, 1, 1])
    result = evaluate_clustering("clustering.kmeans", matrix, labels)

    assert result["cluster_count"] == 2
    assert result["cluster_size_distribution"] == {"0": 3, "1": 3}
    assert result["metrics"]["silhouette_score"] > 0.9
    assert result["metrics"]["calinski_harabasz_index"] > 0
    assert result["metrics"]["davies_bouldin_index"] >= 0
    assert result["warnings"] == []


def test_dbscan_noise_is_reported_and_excluded_from_quality_metrics():
    matrix = np.array(
        [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [8.0, 8.0], [8.1, 8.0], [30.0, 30.0]]
    )
    labels = np.array([0, 0, 0, 1, 1, -1])
    result = evaluate_clustering("clustering.dbscan", sparse.csr_matrix(matrix), labels)

    assert result["cluster_count"] == 2
    assert result["noise_count"] == 1
    assert result["noise_ratio"] == 1 / 6
    assert result["cluster_size_distribution"] == {"0": 3, "1": 2, "-1": 1}
    assert result["evaluation_scope"] == "non_noise_rows"
    assert "silhouette_score" in result["metrics"]


def test_degenerate_single_cluster_and_all_singletons_skip_invalid_metrics():
    matrix = np.arange(12, dtype=float).reshape(6, 2)
    single = evaluate_clustering("clustering.kmeans", matrix, np.zeros(6, dtype=int))
    singletons = evaluate_clustering("clustering.kmeans", matrix, np.arange(6))

    assert "silhouette_score" not in single["metrics"]
    assert any("at least two" in warning for warning in single["warnings"])
    assert "silhouette_score" not in singletons["metrics"]
    assert any("one cluster per row" in warning for warning in singletons["warnings"])


def test_all_noise_and_malformed_labels_return_warnings_without_failing():
    matrix = np.arange(12, dtype=float).reshape(6, 2)
    all_noise = evaluate_clustering("clustering.dbscan", matrix, np.full(6, -1))

    assert all_noise["cluster_count"] == 0
    assert all_noise["noise_count"] == 6
    assert all_noise["noise_ratio"] == 1.0
    assert all_noise["metrics"] == {}
    assert any("no non-noise clusters" in warning for warning in all_noise["warnings"])


def test_metric_evaluation_is_deterministically_sample_bounded(monkeypatch):
    from app.services import clustering_evaluation

    monkeypatch.setattr(clustering_evaluation, "MAX_METRIC_ROWS", 10)
    matrix = np.arange(120, dtype=float).reshape(60, 2)
    labels = np.repeat([0, 1, 2], 20)
    first = evaluate_clustering("clustering.kmeans", matrix, labels)
    second = evaluate_clustering("clustering.kmeans", matrix, labels)

    assert first["metric_sample_rows"] == 10
    assert first["metrics"] == second["metrics"]
    assert any("deterministic cluster-stratified sample" in warning for warning in first["warnings"])


def test_metric_failure_is_recorded_and_does_not_discard_other_metrics(monkeypatch):
    from sklearn import metrics

    monkeypatch.setattr(
        metrics,
        "silhouette_score",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("metric unavailable")),
    )
    matrix = np.array(
        [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [8.0, 8.0], [8.1, 8.0], [8.0, 8.1]]
    )
    result = evaluate_clustering("clustering.kmeans", matrix, [0, 0, 0, 1, 1, 1])

    assert "silhouette_score" not in result["metrics"]
    assert "calinski_harabasz_index" in result["metrics"]
    assert any("silhouette_score could not be computed" in item for item in result["warnings"])
