"""Contracts for the canonical, lazy estimator catalog."""
from __future__ import annotations

import json
from importlib import reload
from unittest.mock import Mock

import numpy as np
import pytest

from app.core import model_catalog, model_selector


EXPECTED_IDS = {
    "classification.logistic_regression",
    "classification.decision_tree",
    "classification.random_forest",
    "classification.hist_gradient_boosting",
    "classification.gradient_boosting",
    "classification.extra_trees",
    "classification.ridge_classifier",
    "classification.linear_svc",
    "classification.svc",
    "classification.k_nearest_neighbors",
    "classification.sgd",
    "classification.gaussian_naive_bayes",
    "classification.linear_discriminant_analysis",
    "classification.quadratic_discriminant_analysis",
    "classification.adaboost",
    "classification.mlp",
    "classification.complement_naive_bayes",
    "regression.linear_regression",
    "regression.ridge",
    "regression.decision_tree",
    "regression.random_forest",
    "regression.hist_gradient_boosting",
    "regression.gradient_boosting",
    "regression.extra_trees",
    "regression.lasso",
    "regression.elastic_net",
    "regression.bayesian_ridge",
    "regression.k_nearest_neighbors",
    "regression.svr",
    "regression.linear_svr",
    "regression.adaboost",
    "regression.mlp",
    "regression.sgd",
    "clustering.kmeans",
    "clustering.minibatch_kmeans",
    "clustering.dbscan",
    "clustering.agglomerative",
    "clustering.birch",
    "anomaly_detection.isolation_forest",
    "anomaly_detection.local_outlier_factor",
    "anomaly_detection.one_class_svm",
    "anomaly_detection.elliptic_envelope",
    "dimensionality_reduction.pca",
    "dimensionality_reduction.incremental_pca",
    "dimensionality_reduction.truncated_svd",
    "dimensionality_reduction.kernel_pca",
    "dimensionality_reduction.nmf",
    "dimensionality_reduction.fast_ica",
}


def test_catalog_has_unique_stable_ids_and_only_currently_supported_estimators():
    entries = model_catalog.list_estimators()
    ids = [entry.id for entry in entries]

    assert len(ids) == len(set(ids))
    assert set(ids) == EXPECTED_IDS
    assert {entry.task_type for entry in entries} == {
        "classification", "regression", "clustering", "anomaly_detection",
        "dimensionality_reduction",
    }
    assert all(entry.requires_target for entry in entries if entry.task_type in {"classification", "regression"})
    assert all(not entry.requires_target for entry in entries if entry.task_type in {
        "clustering", "anomaly_detection", "dimensionality_reduction"
    })
    assert all(callable(entry.factory) for entry in entries)
    assert {entry.id for entry in entries} == EXPECTED_IDS


def test_phase_two_catalog_declares_requested_models_and_core_capabilities():
    entries = model_catalog.list_estimators()
    supervised_entries = [
        entry for entry in entries if entry.task_type in {"classification", "regression"}
    ]
    assert len(supervised_entries) == 33
    assert len(model_catalog.list_estimators("clustering")) == 5
    assert len(model_catalog.list_estimators("anomaly_detection")) == 4
    assert len(model_catalog.list_estimators("dimensionality_reduction")) == 6
    assert all(entry.resource_units > 0 for entry in entries)
    assert all("fit" in entry.supported_methods and "predict" in entry.supported_methods for entry in supervised_entries)
    assert model_catalog.get_estimator_spec(
        "classification.complement_naive_bayes"
    ).requires_nonnegative_input is True
    assert model_catalog.get_estimator_spec(
        "classification.extra_trees"
    ).supports_missing_values is False
    assert model_catalog.get_estimator_spec(
        "classification.random_forest"
    ).supports_missing_values is True
    assert model_catalog.get_estimator_spec(
        "classification.decision_tree"
    ).supports_missing_values is True
    assert model_catalog.get_estimator_spec(
        "classification.mlp"
    ).max_training_iterations == 250
    mlp_parameters = model_catalog.get_estimator_spec(
        "classification.mlp"
    ).factory().get_params(deep=False)
    assert mlp_parameters["tol"] == pytest.approx(0.001)
    assert mlp_parameters["n_iter_no_change"] == 10
    assert model_catalog.get_estimator_spec(
        "classification.svc"
    ).max_training_iterations == 10_000
    assert model_catalog.get_estimator_spec(
        "classification.svc"
    ).factory().probability is False
    for identifier in ("classification.svc", "classification.linear_svc", "classification.ridge_classifier"):
        spec = model_catalog.get_estimator_spec(identifier)
        assert spec.supports_probability is False
        assert "predict_proba" not in spec.supported_methods


def test_every_catalog_estimator_fits_and_matches_declared_probability_support():
    import numpy as np
    from scipy import sparse

    features = np.arange(120, dtype=float).reshape(30, 4) + 1
    classification_target = np.array([0, 1] * 15)
    regression_target = np.linspace(0.0, 10.0, len(features))

    for spec in model_catalog.list_estimators():
        estimator = spec.factory()
        X = sparse.csr_matrix(features) if spec.supports_sparse_input else features
        if spec.task_type == "clustering":
            labels = estimator.fit_predict(X)
            assert labels.shape == (len(features),), spec.id
            if "predict" in spec.supported_methods:
                assert estimator.predict(X[:3]).shape == (3,), spec.id
            continue

        if spec.task_type == "anomaly_detection":
            if spec.id == "anomaly_detection.local_outlier_factor":
                labels = estimator.fit_predict(X)
                scores = estimator.negative_outlier_factor_
                assert not callable(getattr(estimator, "score_samples", None)), spec.id
            else:
                labels = estimator.fit_predict(X)
                scores = estimator.score_samples(X)
            assert len(labels) == len(scores) == len(features), spec.id
            assert set(np.unique(labels)) <= {-1, 1}, spec.id
            assert np.isfinite(scores).all(), spec.id
            assert not callable(getattr(estimator, "predict_proba", None)), spec.id
            continue

        if spec.task_type == "dimensionality_reduction":
            transformed = estimator.fit_transform(X)
            assert transformed.shape == (len(features), 2), spec.id
            assert np.isfinite(transformed).all(), spec.id
            assert estimator.transform(X[:3]).shape == (3, 2), spec.id
            if "inverse_transform" in model_catalog.supported_methods_for(spec):
                assert estimator.inverse_transform(transformed[:3]).shape == (3, features.shape[1]), spec.id
            continue

        y = classification_target if spec.task_type == "classification" else regression_target
        estimator.fit(X, y)
        predictions = estimator.predict(X[:3])

        assert len(predictions) == 3, spec.id
        if spec.supports_probability:
            assert callable(getattr(estimator, "predict_proba", None)), spec.id
            probabilities = estimator.predict_proba(X[:3])
            assert probabilities.shape == (3, len(estimator.classes_)), spec.id
            assert np.isfinite(probabilities).all(), spec.id


@pytest.mark.parametrize(
    ("estimator_id", "task_type"),
    [
        ("classification.decision_tree", "classification"),
        ("classification.random_forest", "classification"),
        ("classification.hist_gradient_boosting", "classification"),
        ("regression.decision_tree", "regression"),
        ("regression.random_forest", "regression"),
        ("regression.hist_gradient_boosting", "regression"),
    ],
)
def test_native_missing_value_capabilities_match_estimators(estimator_id, task_type):
    features = np.array([
        [0.0, 1.0], [1.0, np.nan], [2.0, 3.0],
        [3.0, 4.0], [4.0, 5.0], [5.0, 6.0],
    ])
    target = np.array([0, 1, 0, 1, 0, 1]) if task_type == "classification" else np.arange(6.0)
    spec = model_catalog.get_estimator_spec(estimator_id)
    estimator = spec.factory()
    if "n_estimators" in estimator.get_params(deep=False):
        estimator.set_params(n_estimators=2, n_jobs=1)
    if "max_iter" in estimator.get_params(deep=False):
        estimator.set_params(max_iter=2)

    assert spec.supports_missing_values is True
    estimator.fit(features, target)


@pytest.mark.parametrize(
    ("task_type", "legacy_name", "estimator_id"),
    [
        ("classification", "LogisticRegression", "classification.logistic_regression"),
        ("classification", "DecisionTree", "classification.decision_tree"),
        ("regression", "LinearRegression", "regression.linear_regression"),
        ("regression", "Ridge", "regression.ridge"),
    ],
)
def test_stable_ids_and_legacy_names_resolve_to_the_same_current_estimator(
    task_type, legacy_name, estimator_id
):
    assert model_catalog.get_estimator_spec(estimator_id, task_type=task_type).legacy_name == legacy_name
    assert model_catalog.get_estimator_spec(legacy_name, task_type=task_type).id == estimator_id
    assert model_catalog.resolve_legacy_name(estimator_id) == legacy_name


def test_all_catalog_ids_round_trip_through_legacy_configuration_values():
    for entry in model_catalog.list_estimators():
        assert model_catalog.get_estimator_spec(entry.id, task_type=entry.task_type) is entry
        assert model_catalog.get_estimator_spec(
            entry.legacy_name, task_type=entry.task_type
        ) is entry
        if entry.task_type in {"classification", "regression"}:
            assert model_selector.normalize_model_selection(
                [entry.id], task_type=entry.task_type
            ) == [entry.legacy_name]


def test_task_filtering_rejects_models_from_the_other_task():
    with pytest.raises(ValueError, match="incompatible with classification"):
        model_catalog.get_estimator_spec("LinearRegression", task_type="classification")
    with pytest.raises(ValueError, match="incompatible with regression"):
        model_selector.normalize_model_selection(
            ["classification.decision_tree"], task_type="regression"
        )

    assert {entry.task_type for entry in model_catalog.list_estimators("regression")} == {"regression"}


def test_factories_construct_estimator_only_when_selected():
    spec = model_catalog.get_estimator_spec(
        "classification.logistic_regression", task_type="classification"
    )

    estimator = spec.factory()

    assert type(estimator).__name__ == "LogisticRegression"
    assert spec.supported_methods == ("fit", "predict", "predict_proba")
    assert spec.supports_probability is True


def test_central_compatibility_validation_uses_declared_capabilities():
    with pytest.raises(ValueError, match="requires a target"):
        model_catalog.validate_estimator_compatibility(
            "classification.logistic_regression",
            "classification",
            has_target=False,
            required_methods=("fit", "predict"),
        )
    with pytest.raises(ValueError, match="does not support sparse input"):
        model_catalog.validate_estimator_compatibility(
            "classification.hist_gradient_boosting",
            "classification",
            has_target=True,
            input_format="sparse",
        )
    with pytest.raises(ValueError, match="does not support required method"):
        model_catalog.validate_estimator_compatibility(
            "classification.logistic_regression",
            "classification",
            has_target=True,
            required_methods=("fit_predict",),
        )


def test_catalog_import_and_reload_do_not_construct_estimators(monkeypatch):
    import sklearn.cluster
    import sklearn.decomposition
    import sklearn.discriminant_analysis
    import sklearn.ensemble
    import sklearn.linear_model
    import sklearn.naive_bayes
    import sklearn.neighbors
    import sklearn.neural_network
    import sklearn.svm
    import sklearn.tree

    constructors = [
        (sklearn.cluster, "KMeans"),
        (sklearn.cluster, "MiniBatchKMeans"),
        (sklearn.cluster, "DBSCAN"),
        (sklearn.cluster, "AgglomerativeClustering"),
        (sklearn.cluster, "Birch"),
        (sklearn.ensemble, "GradientBoostingClassifier"),
        (sklearn.ensemble, "GradientBoostingRegressor"),
        (sklearn.ensemble, "HistGradientBoostingClassifier"),
        (sklearn.ensemble, "HistGradientBoostingRegressor"),
        (sklearn.ensemble, "RandomForestClassifier"),
        (sklearn.ensemble, "RandomForestRegressor"),
        (sklearn.linear_model, "LinearRegression"),
        (sklearn.linear_model, "LogisticRegression"),
        (sklearn.linear_model, "Ridge"),
        (sklearn.tree, "DecisionTreeClassifier"),
        (sklearn.tree, "DecisionTreeRegressor"),
        (sklearn.ensemble, "ExtraTreesClassifier"),
        (sklearn.ensemble, "ExtraTreesRegressor"),
        (sklearn.ensemble, "AdaBoostClassifier"),
        (sklearn.ensemble, "AdaBoostRegressor"),
        (sklearn.linear_model, "RidgeClassifier"),
        (sklearn.linear_model, "Lasso"),
        (sklearn.linear_model, "ElasticNet"),
        (sklearn.linear_model, "BayesianRidge"),
        (sklearn.linear_model, "SGDClassifier"),
        (sklearn.linear_model, "SGDRegressor"),
        (sklearn.naive_bayes, "GaussianNB"),
        (sklearn.naive_bayes, "ComplementNB"),
        (sklearn.neighbors, "KNeighborsClassifier"),
        (sklearn.neighbors, "KNeighborsRegressor"),
        (sklearn.discriminant_analysis, "LinearDiscriminantAnalysis"),
        (sklearn.discriminant_analysis, "QuadraticDiscriminantAnalysis"),
        (sklearn.decomposition, "PCA"),
        (sklearn.decomposition, "IncrementalPCA"),
        (sklearn.decomposition, "TruncatedSVD"),
        (sklearn.decomposition, "KernelPCA"),
        (sklearn.decomposition, "NMF"),
        (sklearn.decomposition, "FastICA"),
        (sklearn.neural_network, "MLPClassifier"),
        (sklearn.neural_network, "MLPRegressor"),
        (sklearn.svm, "LinearSVC"),
        (sklearn.svm, "SVC"),
        (sklearn.svm, "SVR"),
        (sklearn.svm, "LinearSVR"),
    ]
    spies = []
    for module, name in constructors:
        spy = Mock(side_effect=AssertionError(f"constructed {name} during import"))
        monkeypatch.setattr(module, name, spy)
        spies.append(spy)

    reload(model_catalog)
    reload(model_selector)
    import app.main
    reload(app.main)

    assert all(spy.call_count == 0 for spy in spies)


def test_automatic_selection_uses_an_explicit_shortlist_and_explicit_selection_keeps_full_catalog():
    automatic = model_selector.get_candidate_models("regression")
    explicit = model_selector.get_candidate_models(
        "regression",
        requested_models=["GradientBoosting", "LinearRegression", "Ridge"],
    )

    assert [name for name, _ in automatic] == [
        "LinearRegression",
        "Ridge",
        "DecisionTree",
        "RandomForest",
        "HistGradientBoosting",
    ]
    assert [name for name, _ in explicit] == [
        "GradientBoosting",
        "LinearRegression",
        "Ridge",
    ]


def test_explicit_selection_can_exceed_the_automatic_shortlist_size():
    selected = model_selector.get_candidate_models(
        "classification",
        requested_models=[
            "LogisticRegression",
            "DecisionTree",
            "RidgeClassifier",
            "LinearSVC",
            "SGDClassifier",
            "ComplementNB",
        ],
    )

    assert len(selected) == 6


def test_resource_limits_reject_manual_selection_before_factory_instantiation(monkeypatch):
    import sklearn.svm

    constructor = Mock(side_effect=AssertionError("SVC constructed before resource validation"))
    monkeypatch.setattr(sklearn.svm, "SVC", constructor)

    with pytest.raises(ValueError, match="limited to 10,000 training rows"):
        model_selector.get_candidate_models(
            "classification",
            n_samples=20_001,
            requested_models=["SVC"],
        )

    constructor.assert_not_called()


def test_weighted_resource_budget_bounds_expensive_manual_combinations():
    with pytest.raises(ValueError, match="exceeds the safe resource budget"):
        model_selector.get_candidate_models(
            "classification",
            n_samples=1_000,
            requested_models=[
                "SVC",
                "QuadraticDiscriminantAnalysis",
                "MLPClassifier",
                "ExtraTreesClassifier",
                "RandomForest",
                "AdaBoostClassifier",
                "LinearSVC",
            ],
        )


def test_legacy_model_registry_is_derived_from_canonical_catalog():
    for task_type in ("classification", "regression"):
        assert [spec.id for spec in model_selector.MODEL_REGISTRY[task_type]] == [
            entry.id for entry in model_catalog.list_estimators(task_type)
        ]


def test_public_catalog_contract_matches_backend_entries_without_instantiating_models():
    from app.main import app
    from app.api.routes import model_registry

    assert "/api/models/catalog" in app.openapi()["paths"]
    response = model_registry.list_available_estimators(
        current_user=object(), task_type="regression"
    )

    assert [entry.id for entry in response] == [
        entry.id for entry in model_catalog.list_estimators("regression")
    ]
    assert [entry.legacy_name for entry in response] == [
        entry.legacy_name for entry in model_catalog.list_estimators("regression")
    ]
    assert all(entry.supported_methods for entry in response)
    assert all(entry.resource_units > 0 for entry in response)
    assert all(hasattr(entry, "max_training_rows") for entry in response)
    assert all(hasattr(entry, "max_training_iterations") for entry in response)

    clustering_response = model_registry.list_available_estimators(
        current_user=object(), task_type="clustering"
    )
    assert {entry.id for entry in clustering_response} == {
        "clustering.kmeans",
        "clustering.minibatch_kmeans",
        "clustering.dbscan",
        "clustering.agglomerative",
        "clustering.birch",
    }
    dbscan = next(entry for entry in clustering_response if entry.id == "clustering.dbscan")
    assert dbscan.requires_target is False
    assert dbscan.new_row_operations == []
    assert "fit_predict" in dbscan.fitted_dataset_outputs
    assert dbscan.default_parameters["eps"] == 0.5
    assert {schema.name for schema in dbscan.parameter_schemas} == {
        "eps", "min_samples", "metric", "algorithm"
    }


def test_agent_tool_model_options_are_derived_from_catalog_ids_and_legacy_aliases():
    from app.agents.pipeline_agent.tools import _MODEL_SELECTION_ITEMS

    expected = {
        identifier
        for entry in model_catalog.list_estimators()
        if entry.task_type in {"classification", "regression"}
        for identifier in (entry.id, entry.legacy_name, *entry.aliases)
    }
    assert set(_MODEL_SELECTION_ITEMS) == expected


def test_notebook_model_mapping_uses_catalog_for_ids_and_legacy_names():
    # CR36: dead _model_code removed; the live spec resolver is the contract.
    from app.core.code_generator import _notebook_estimator_spec

    for entry in model_catalog.list_estimators("classification") + model_catalog.list_estimators("regression"):
        assert _notebook_estimator_spec(entry.task_type, entry.id).id == entry.id
        assert _notebook_estimator_spec(entry.task_type, entry.legacy_name).id == entry.id

    with pytest.raises(ValueError, match="Notebook generation supports supervised tasks"):
        _notebook_estimator_spec("clustering", "clustering.kmeans")


def test_notebook_generation_uses_recorded_model_and_no_fallback(monkeypatch, tmp_path):
    from app.config.settings import settings
    from app.core.code_generator import generate_notebook

    storage = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    session_dir = storage / "sessions" / "session-1"
    recorded = {
        "preprocessing_config": {},
        "evaluation": {"test_size": 0.2, "random_state": 42,
                       "split_method": "holdout"},
    }

    complement_path = generate_notebook(
        "session-1", "sample.csv", "target", "classification",
        "classification.complement_naive_bayes", output_dir=session_dir,
        dataset_name="complement", **recorded,
    )
    complement = json.loads(complement_path.read_text(encoding="utf-8"))
    complement_source = "\n".join(
        "".join(cell["source"])
        for cell in complement["cells"]
        if cell["cell_type"] == "code"
    )
    # The recorded estimator is rebuilt through the catalog factory and the
    # production pipeline builder (which owns scaling/dense-input guards);
    # no hardcoded scaler or fallback estimator is embedded.
    assert "classification.complement_naive_bayes" in complement_source
    assert "build_training_pipeline" in complement_source
    assert "MinMaxScaler" not in complement_source
    assert "LogisticRegression" not in complement_source

    qda_path = generate_notebook(
        "session-1", "sample.csv", "target", "classification",
        "classification.quadratic_discriminant_analysis", output_dir=session_dir,
        dataset_name="qda", **recorded,
    )
    qda = json.loads(qda_path.read_text(encoding="utf-8"))
    qda_source = "\n".join(
        "".join(cell["source"])
        for cell in qda["cells"]
        if cell["cell_type"] == "code"
    )
    assert "classification.quadratic_discriminant_analysis" in qda_source

    with pytest.raises(ValueError, match="No fallback model"):
        generate_notebook(
            "session-1", "sample.csv", "target", "classification",
            "classification.no_such_model", output_dir=session_dir,
            dataset_name="unknown", **recorded,
        )


def test_execution_configuration_accepts_stable_ids_and_serializes_legacy_values():
    from pydantic import ValidationError

    from app.schemas.execution_configuration import ExecutionOptions

    options = ExecutionOptions.model_validate({
        "task_type": "classification",
        "model_selection": ["classification.logistic_regression"],
    })

    assert options.model_selection == ["LogisticRegression"]
    inferred_task_options = ExecutionOptions.model_validate({
        "model_selection": ["classification.decision_tree"],
    })
    assert inferred_task_options.model_selection == ["classification.decision_tree"]
    with pytest.raises(ValidationError, match="incompatible with regression"):
        ExecutionOptions.model_validate({
            "task_type": "regression",
            "model_selection": ["classification.decision_tree"],
        })

