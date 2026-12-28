"""Canonical metadata and lazy factories for implemented ML estimators.

This catalog describes the algorithms the current training and inference paths
support. It does not instantiate estimators or import scikit-learn estimator
classes until a selected factory is called.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import math
from typing import Any, Callable, Literal, Mapping

from app.config.settings import settings


TaskType = Literal[
    "classification",
    "regression",
    "clustering",
    "anomaly_detection",
    "dimensionality_reduction",
]
ResourceClass = Literal["low", "medium", "high"]
DimensionalityReductionComponentMetadata = Literal[
    "feature_loadings",
    "right_singular_vectors",
    "kernel_sample_eigenvectors",
    "nonnegative_basis",
    "ica_mixing_and_unmixing",
]
DimensionalityReductionResourceProfile = Literal[
    "feature_factorization",
    "incremental_dense_batches",
    "sparse_low_rank_factorization",
    "kernel_matrix_quadratic",
    "nonnegative_factor_matrices",
    "dense_whitening",
]
ParameterValueType = Literal[
    "integer",
    "number",
    "boolean",
    "string",
    "number_or_auto",
    "number_or_mode",
    "integer_or_fraction",
    "integer_fraction_or_auto",
]
SUPPORTED_TASK_TYPES = frozenset({
    "classification",
    "regression",
    "clustering",
    "anomaly_detection",
    "dimensionality_reduction",
})


@dataclass(frozen=True)
class EstimatorParameterSpec:
    """Validation metadata for a user-configurable estimator parameter."""

    name: str
    value_type: ParameterValueType
    minimum: float | None = None
    maximum: float | None = None
    allowed_values: tuple[str | int | float | bool, ...] = ()
    allow_none: bool = False


@dataclass(frozen=True)
class DimensionalityReductionCapabilities:
    """Estimator-specific output, input, and resource semantics for reducers."""

    supports_fit_transform: bool
    supports_transform: bool
    supports_inverse_transform: bool
    inverse_transform_requires: tuple[str, ...]
    supports_partial_fit: bool
    supports_explained_variance: bool
    explained_variance_attributes: tuple[str, ...]
    explained_variance_semantics: str | None
    supports_reconstruction_error: bool
    reconstruction_error_attribute: str | None
    component_metadata_type: DimensionalityReductionComponentMetadata
    component_metadata_attributes: tuple[str, ...]
    supports_random_state: bool
    sparse_input_restrictions: tuple[str, ...]
    resource_profile: DimensionalityReductionResourceProfile
    resource_notes: tuple[str, ...]
    output_representation: Literal["dense"] = "dense"
    output_size_estimate: Literal["rows_times_components"] = "rows_times_components"


@dataclass(frozen=True)
class EstimatorSpec:
    """Stable catalog entry with backward-compatible request aliases."""

    id: str
    display_name: str
    task_type: TaskType
    family: str
    legacy_name: str
    aliases: tuple[str, ...]
    factory: Callable[[], Any]
    requires_scaling: bool
    supports_sparse_input: bool
    supports_dense_input: bool
    supports_missing_values: bool
    requires_nonnegative_input: bool
    requires_target: bool
    supported_methods: tuple[str, ...]
    supports_probability: bool
    supports_multiclass: bool
    resource_class: ResourceClass
    is_fast: bool
    resource_units: int
    max_training_iterations: int | None
    max_training_rows: int | None
    max_dense_features: int | None
    tuning_parameters: tuple[str, ...]
    optional_dependency: str | None
    sklearn_module: str
    estimator_class: str
    notebook_parameters: tuple[tuple[str, Any], ...]
    parameter_schemas: tuple[EstimatorParameterSpec, ...] = ()
    default_parameters: tuple[tuple[str, Any], ...] = ()
    description: str = ""
    raw_score_methods: tuple[str, ...] = ()
    raw_score_direction: str | None = None
    raw_score_directions: tuple[tuple[str, str], ...] = ()
    output_label_semantics: tuple[tuple[str, int], ...] = ()
    threshold_semantics: str | None = None
    threshold_source_attribute: str | None = None
    capability_mode_parameter: str | None = None
    mode_true_excluded_methods: tuple[str, ...] = ()
    mode_false_excluded_methods: tuple[str, ...] = ()
    dimensionality_reduction: DimensionalityReductionCapabilities | None = None

    @property
    def name(self) -> str:
        """Compatibility alias for callers that used ModelSpec.name."""
        return self.legacy_name


def _factory(
    module_name: str,
    class_name: str,
    parameters: Mapping[str, Any],
) -> Callable[[], Any]:
    """Create an estimator on demand, resolving application settings at use time."""
    frozen_parameters = dict(parameters)

    def create() -> Any:
        estimator_class = getattr(import_module(module_name), class_name)
        kwargs = {
            key: settings.RANDOM_STATE if value == "__RANDOM_STATE__" else value
            for key, value in frozen_parameters.items()
        }
        # Estimator parallelism ceiling (P-09): catalog defaults use
        # n_jobs=-1 (all cores); with concurrent Celery training
        # tasks that oversubscribes the host. Rewrite to the server
        # ceiling at execution time. Recorded/notebook parameters
        # keep their historical values.
        n_jobs = kwargs.get("n_jobs")
        if isinstance(n_jobs, int) and (
            n_jobs < 0 or n_jobs > settings.ESTIMATOR_MAX_JOBS
        ):
            kwargs["n_jobs"] = settings.ESTIMATOR_MAX_JOBS
        return estimator_class(**kwargs)

    return create


def _entry(
    *,
    estimator_id: str,
    display_name: str,
    task_type: TaskType,
    family: str,
    legacy_name: str,
    module: str,
    estimator_class: str,
    parameters: Mapping[str, Any] | None = None,
    notebook_parameters: tuple[tuple[str, Any], ...] = (),
    requires_scaling: bool = False,
    supports_sparse_input: bool = True,
    supports_missing_values: bool = False,
    resource_class: ResourceClass = "medium",
    is_fast: bool = True,
    resource_units: int | None = None,
    max_training_rows: int | None = None,
    max_dense_features: int | None = None,
    tuning_parameters: tuple[str, ...] = (),
    supports_probability: bool = False,
    supports_multiclass: bool | None = None,
    requires_nonnegative_input: bool = False,
    extra_methods: tuple[str, ...] = (),
) -> EstimatorSpec:
    methods = ("fit", "predict")
    methods += extra_methods
    if supports_probability:
        methods += ("predict_proba",)
    if supports_multiclass is None:
        supports_multiclass = task_type == "classification"
    return EstimatorSpec(
        id=estimator_id,
        display_name=display_name,
        task_type=task_type,
        family=family,
        legacy_name=legacy_name,
        aliases=(),
        factory=_factory(module, estimator_class, parameters or {}),
        requires_scaling=requires_scaling,
        supports_sparse_input=supports_sparse_input,
        supports_dense_input=True,
        supports_missing_values=supports_missing_values,
        requires_nonnegative_input=requires_nonnegative_input,
        requires_target=True,
        supported_methods=methods,
        supports_probability=supports_probability,
        supports_multiclass=supports_multiclass,
        resource_class=resource_class,
        is_fast=is_fast,
        resource_units=resource_units or {"low": 1, "medium": 2, "high": 3}[resource_class],
        max_training_iterations=(
            int(parameters["max_iter"])
            if parameters is not None and isinstance(parameters.get("max_iter"), int)
            else None
        ),
        max_training_rows=max_training_rows,
        max_dense_features=max_dense_features,
        tuning_parameters=tuning_parameters,
        optional_dependency=None,
        sklearn_module=module,
        estimator_class=estimator_class,
        notebook_parameters=notebook_parameters,
    )


def _targetless_entry(
    *,
    estimator_id: str,
    display_name: str,
    legacy_name: str,
    estimator_class: str,
    methods: tuple[str, ...],
    defaults: Mapping[str, Any],
    schemas: tuple[EstimatorParameterSpec, ...],
    supports_sparse_input: bool,
    requires_scaling: bool,
    resource_class: ResourceClass,
    max_training_rows: int,
    max_dense_features: int | None = None,
    description: str = "",
    task_type: TaskType = "clustering",
    module: str = "sklearn.cluster",
    family: str | None = None,
    supports_dense_input: bool = True,
    raw_score_methods: tuple[str, ...] = (),
    raw_score_direction: str | None = None,
    raw_score_directions: tuple[tuple[str, str], ...] = (),
    output_label_semantics: tuple[tuple[str, int], ...] = (),
    threshold_semantics: str | None = None,
    threshold_source_attribute: str | None = None,
    capability_mode_parameter: str | None = None,
    mode_true_excluded_methods: tuple[str, ...] = (),
    mode_false_excluded_methods: tuple[str, ...] = (),
    requires_nonnegative_input: bool = False,
    dimensionality_reduction: DimensionalityReductionCapabilities | None = None,
) -> EstimatorSpec:
    return EstimatorSpec(
        id=estimator_id,
        display_name=display_name,
        task_type=task_type,
        family=family or task_type,
        legacy_name=legacy_name,
        aliases=(),
        factory=_factory(
            module,
            estimator_class,
            defaults,
        ),
        requires_scaling=requires_scaling,
        supports_sparse_input=supports_sparse_input,
        supports_dense_input=supports_dense_input,
        supports_missing_values=False,
        requires_nonnegative_input=requires_nonnegative_input,
        requires_target=False,
        supported_methods=methods,
        supports_probability=False,
        supports_multiclass=False,
        resource_class=resource_class,
        is_fast=resource_class == "low",
        resource_units={"low": 1, "medium": 2, "high": 3}[resource_class],
        max_training_iterations=None,
        max_training_rows=max_training_rows,
        max_dense_features=max_dense_features,
        # Targetless estimators are never sent through the supervised Optuna tuner.
        # Their explicitly selected values are validated through parameter_schemas.
        tuning_parameters=(),
        optional_dependency=None,
        sklearn_module=module,
        estimator_class=estimator_class,
        notebook_parameters=(),
        parameter_schemas=schemas,
        # Keep the seed placeholder unresolved; effective parameters
        # resolve it from settings at use time (CR31).
        default_parameters=tuple(defaults.items()),
        description=description,
        raw_score_methods=raw_score_methods,
        raw_score_direction=raw_score_direction,
        raw_score_directions=raw_score_directions,
        output_label_semantics=output_label_semantics,
        threshold_semantics=threshold_semantics,
        threshold_source_attribute=threshold_source_attribute,
        capability_mode_parameter=capability_mode_parameter,
        mode_true_excluded_methods=mode_true_excluded_methods,
        mode_false_excluded_methods=mode_false_excluded_methods,
        dimensionality_reduction=dimensionality_reduction,
    )


# Catalog availability is separate from candidate policy below. The clustering
# entries are used only by explicit targetless execution, never automatic runs.
ESTIMATOR_CATALOG: tuple[EstimatorSpec, ...] = (
    _entry(
        estimator_id="classification.logistic_regression",
        display_name="Logistic Regression",
        task_type="classification",
        family="linear",
        legacy_name="LogisticRegression",
        module="sklearn.linear_model",
        estimator_class="LogisticRegression",
        parameters={"max_iter": 1000, "random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("max_iter", 1000),),
        requires_scaling=True,
        resource_class="low",
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.decision_tree",
        display_name="Decision Tree",
        task_type="classification",
        family="tree",
        legacy_name="DecisionTree",
        module="sklearn.tree",
        estimator_class="DecisionTreeClassifier",
        parameters={"random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("random_state", "__RANDOM_STATE__"),),
        supports_missing_values=True,
        resource_class="low",
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.random_forest",
        display_name="Random Forest",
        task_type="classification",
        family="ensemble",
        legacy_name="RandomForest",
        module="sklearn.ensemble",
        estimator_class="RandomForestClassifier",
        parameters={"n_estimators": 100, "random_state": "__RANDOM_STATE__", "n_jobs": -1},
        notebook_parameters=(("n_estimators", 100), ("n_jobs", -1), ("random_state", "__RANDOM_STATE__")),
        supports_missing_values=True,
        resource_class="high",
        is_fast=False,
        tuning_parameters=("n_estimators", "max_depth", "min_samples_split"),
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.hist_gradient_boosting",
        display_name="Histogram Gradient Boosting",
        task_type="classification",
        family="boosting",
        legacy_name="HistGradientBoosting",
        module="sklearn.ensemble",
        estimator_class="HistGradientBoostingClassifier",
        parameters={"random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("random_state", "__RANDOM_STATE__"),),
        supports_sparse_input=False,
        supports_missing_values=True,
        resource_class="medium",
        tuning_parameters=("max_iter", "learning_rate", "max_depth"),
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.gradient_boosting",
        display_name="Gradient Boosting",
        task_type="classification",
        family="boosting",
        legacy_name="GradientBoosting",
        module="sklearn.ensemble",
        estimator_class="GradientBoostingClassifier",
        parameters={"random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("random_state", "__RANDOM_STATE__"),),
        resource_class="high",
        is_fast=False,
        supports_probability=True,
    ),
    _entry(
        estimator_id="regression.linear_regression",
        display_name="Linear Regression",
        task_type="regression",
        family="linear",
        legacy_name="LinearRegression",
        module="sklearn.linear_model",
        estimator_class="LinearRegression",
        requires_scaling=True,
        resource_class="low",
    ),
    _entry(
        estimator_id="regression.ridge",
        display_name="Ridge Regression",
        task_type="regression",
        family="linear",
        legacy_name="Ridge",
        module="sklearn.linear_model",
        estimator_class="Ridge",
        parameters={"random_state": "__RANDOM_STATE__"},
        requires_scaling=True,
        resource_class="low",
    ),
    _entry(
        estimator_id="regression.decision_tree",
        display_name="Decision Tree Regressor",
        task_type="regression",
        family="tree",
        legacy_name="DecisionTree",
        module="sklearn.tree",
        estimator_class="DecisionTreeRegressor",
        parameters={"random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("random_state", "__RANDOM_STATE__"),),
        supports_missing_values=True,
        resource_class="low",
    ),
    _entry(
        estimator_id="regression.random_forest",
        display_name="Random Forest Regressor",
        task_type="regression",
        family="ensemble",
        legacy_name="RandomForest",
        module="sklearn.ensemble",
        estimator_class="RandomForestRegressor",
        parameters={"n_estimators": 100, "random_state": "__RANDOM_STATE__", "n_jobs": -1},
        notebook_parameters=(("n_estimators", 100), ("n_jobs", -1), ("random_state", "__RANDOM_STATE__")),
        supports_missing_values=True,
        resource_class="high",
        is_fast=False,
        tuning_parameters=("n_estimators", "max_depth", "min_samples_split"),
    ),
    _entry(
        estimator_id="regression.hist_gradient_boosting",
        display_name="Histogram Gradient Boosting Regressor",
        task_type="regression",
        family="boosting",
        legacy_name="HistGradientBoosting",
        module="sklearn.ensemble",
        estimator_class="HistGradientBoostingRegressor",
        parameters={"random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("random_state", "__RANDOM_STATE__"),),
        supports_sparse_input=False,
        supports_missing_values=True,
        resource_class="medium",
        tuning_parameters=("max_iter", "learning_rate", "max_depth"),
    ),
    _entry(
        estimator_id="regression.gradient_boosting",
        display_name="Gradient Boosting Regressor",
        task_type="regression",
        family="boosting",
        legacy_name="GradientBoosting",
        module="sklearn.ensemble",
        estimator_class="GradientBoostingRegressor",
        parameters={"random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("random_state", "__RANDOM_STATE__"),),
        resource_class="high",
        is_fast=False,
    ),
    _entry(
        estimator_id="classification.extra_trees",
        display_name="Extra Trees Classifier",
        task_type="classification",
        family="ensemble",
        legacy_name="ExtraTreesClassifier",
        module="sklearn.ensemble",
        estimator_class="ExtraTreesClassifier",
        parameters={"n_estimators": 100, "random_state": "__RANDOM_STATE__", "n_jobs": -1},
        notebook_parameters=(("n_estimators", 100), ("n_jobs", -1), ("random_state", "__RANDOM_STATE__")),
        resource_class="high",
        is_fast=False,
        tuning_parameters=("n_estimators", "max_depth", "min_samples_split"),
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.ridge_classifier",
        display_name="Ridge Classifier",
        task_type="classification",
        family="linear",
        legacy_name="RidgeClassifier",
        module="sklearn.linear_model",
        estimator_class="RidgeClassifier",
        parameters={"alpha": 1.0},
        requires_scaling=True,
        resource_class="low",
        tuning_parameters=("alpha",),
        extra_methods=("decision_function",),
    ),
    _entry(
        estimator_id="classification.linear_svc",
        display_name="Linear SVC",
        task_type="classification",
        family="linear_svm",
        legacy_name="LinearSVC",
        module="sklearn.svm",
        estimator_class="LinearSVC",
        parameters={"max_iter": 5000, "random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("max_iter", 5000), ("random_state", "__RANDOM_STATE__")),
        requires_scaling=True,
        resource_class="medium",
        tuning_parameters=("C",),
        extra_methods=("decision_function",),
    ),
    _entry(
        estimator_id="classification.svc",
        display_name="Support Vector Classifier (SVC)",
        task_type="classification",
        family="kernel_svm",
        legacy_name="SVC",
        module="sklearn.svm",
        estimator_class="SVC",
        parameters={"probability": False, "max_iter": 10000, "cache_size": 100},
        notebook_parameters=(("probability", False), ("max_iter", 10000), ("cache_size", 100)),
        requires_scaling=True,
        resource_class="high",
        resource_units=4,
        is_fast=False,
        max_training_rows=10_000,
        extra_methods=("decision_function",),
    ),
    _entry(
        estimator_id="classification.k_nearest_neighbors",
        display_name="K-Nearest Neighbors Classifier",
        task_type="classification",
        family="neighbors",
        legacy_name="KNeighborsClassifier",
        module="sklearn.neighbors",
        estimator_class="KNeighborsClassifier",
        parameters={"n_neighbors": 5, "n_jobs": -1},
        notebook_parameters=(("n_neighbors", 5), ("n_jobs", -1)),
        requires_scaling=True,
        resource_class="medium",
        max_training_rows=100_000,
        tuning_parameters=("n_neighbors", "weights"),
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.sgd",
        display_name="SGD Classifier",
        task_type="classification",
        family="linear",
        legacy_name="SGDClassifier",
        module="sklearn.linear_model",
        estimator_class="SGDClassifier",
        parameters={"max_iter": 1000, "tol": 0.001, "random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("max_iter", 1000), ("tol", 0.001), ("random_state", "__RANDOM_STATE__")),
        requires_scaling=True,
        resource_class="low",
        tuning_parameters=("alpha",),
        extra_methods=("decision_function",),
    ),
    _entry(
        estimator_id="classification.gaussian_naive_bayes",
        display_name="Gaussian Naive Bayes",
        task_type="classification",
        family="naive_bayes",
        legacy_name="GaussianNB",
        module="sklearn.naive_bayes",
        estimator_class="GaussianNB",
        supports_sparse_input=False,
        resource_class="low",
        tuning_parameters=("var_smoothing",),
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.linear_discriminant_analysis",
        display_name="Linear Discriminant Analysis",
        task_type="classification",
        family="discriminant_analysis",
        legacy_name="LinearDiscriminantAnalysis",
        module="sklearn.discriminant_analysis",
        estimator_class="LinearDiscriminantAnalysis",
        parameters={"solver": "lsqr"},
        notebook_parameters=(("solver", "lsqr"),),
        requires_scaling=True,
        supports_sparse_input=False,
        resource_class="medium",
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.quadratic_discriminant_analysis",
        display_name="Quadratic Discriminant Analysis",
        task_type="classification",
        family="discriminant_analysis",
        legacy_name="QuadraticDiscriminantAnalysis",
        module="sklearn.discriminant_analysis",
        estimator_class="QuadraticDiscriminantAnalysis",
        parameters={"reg_param": 0.1},
        notebook_parameters=(("reg_param", 0.1),),
        requires_scaling=True,
        supports_sparse_input=False,
        resource_class="high",
        resource_units=4,
        max_training_rows=50_000,
        max_dense_features=2000,
        tuning_parameters=("reg_param",),
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.adaboost",
        display_name="AdaBoost Classifier",
        task_type="classification",
        family="boosting",
        legacy_name="AdaBoostClassifier",
        module="sklearn.ensemble",
        estimator_class="AdaBoostClassifier",
        parameters={"n_estimators": 50, "random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("n_estimators", 50), ("random_state", "__RANDOM_STATE__")),
        resource_class="medium",
        tuning_parameters=("n_estimators", "learning_rate"),
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.mlp",
        display_name="MLP Classifier",
        task_type="classification",
        family="neural_network",
        legacy_name="MLPClassifier",
        module="sklearn.neural_network",
        estimator_class="MLPClassifier",
        parameters={
            "hidden_layer_sizes": (32,), "max_iter": 250, "tol": 0.001,
            "n_iter_no_change": 10, "random_state": "__RANDOM_STATE__",
        },
        notebook_parameters=(
            ("hidden_layer_sizes", (32,)), ("max_iter", 250), ("tol", 0.001),
            ("n_iter_no_change", 10), ("random_state", "__RANDOM_STATE__"),
        ),
        requires_scaling=True,
        resource_class="high",
        resource_units=4,
        max_training_rows=10_000,
        is_fast=False,
        supports_probability=True,
    ),
    _entry(
        estimator_id="classification.complement_naive_bayes",
        display_name="Complement Naive Bayes",
        task_type="classification",
        family="naive_bayes",
        legacy_name="ComplementNB",
        module="sklearn.naive_bayes",
        estimator_class="ComplementNB",
        parameters={"alpha": 1.0},
        requires_nonnegative_input=True,
        resource_class="low",
        tuning_parameters=("alpha",),
        supports_probability=True,
    ),
    _entry(
        estimator_id="regression.extra_trees",
        display_name="Extra Trees Regressor",
        task_type="regression",
        family="ensemble",
        legacy_name="ExtraTreesRegressor",
        module="sklearn.ensemble",
        estimator_class="ExtraTreesRegressor",
        parameters={"n_estimators": 100, "random_state": "__RANDOM_STATE__", "n_jobs": -1},
        notebook_parameters=(("n_estimators", 100), ("n_jobs", -1), ("random_state", "__RANDOM_STATE__")),
        resource_class="high",
        is_fast=False,
        tuning_parameters=("n_estimators", "max_depth", "min_samples_split"),
    ),
    _entry(
        estimator_id="regression.lasso",
        display_name="Lasso Regression",
        task_type="regression",
        family="linear",
        legacy_name="Lasso",
        module="sklearn.linear_model",
        estimator_class="Lasso",
        parameters={"max_iter": 5000},
        notebook_parameters=(("max_iter", 5000),),
        requires_scaling=True,
        resource_class="low",
        tuning_parameters=("alpha",),
    ),
    _entry(
        estimator_id="regression.elastic_net",
        display_name="Elastic Net Regression",
        task_type="regression",
        family="linear",
        legacy_name="ElasticNet",
        module="sklearn.linear_model",
        estimator_class="ElasticNet",
        parameters={"alpha": 1.0, "l1_ratio": 0.5, "max_iter": 5000},
        notebook_parameters=(("alpha", 1.0), ("l1_ratio", 0.5), ("max_iter", 5000)),
        requires_scaling=True,
        resource_class="low",
        tuning_parameters=("alpha", "l1_ratio"),
    ),
    _entry(
        estimator_id="regression.bayesian_ridge",
        display_name="Bayesian Ridge Regression",
        task_type="regression",
        family="linear",
        legacy_name="BayesianRidge",
        module="sklearn.linear_model",
        estimator_class="BayesianRidge",
        requires_scaling=True,
        supports_sparse_input=False,
        resource_class="medium",
    ),
    _entry(
        estimator_id="regression.k_nearest_neighbors",
        display_name="K-Nearest Neighbors Regressor",
        task_type="regression",
        family="neighbors",
        legacy_name="KNeighborsRegressor",
        module="sklearn.neighbors",
        estimator_class="KNeighborsRegressor",
        parameters={"n_neighbors": 5, "n_jobs": -1},
        notebook_parameters=(("n_neighbors", 5), ("n_jobs", -1)),
        requires_scaling=True,
        resource_class="medium",
        max_training_rows=100_000,
        tuning_parameters=("n_neighbors", "weights"),
    ),
    _entry(
        estimator_id="regression.svr",
        display_name="Support Vector Regressor (SVR)",
        task_type="regression",
        family="kernel_svm",
        legacy_name="SVR",
        module="sklearn.svm",
        estimator_class="SVR",
        parameters={"max_iter": 10000, "cache_size": 100},
        notebook_parameters=(("max_iter", 10000), ("cache_size", 100)),
        requires_scaling=True,
        resource_class="high",
        resource_units=4,
        is_fast=False,
        max_training_rows=10_000,
    ),
    _entry(
        estimator_id="regression.linear_svr",
        display_name="Linear SVR",
        task_type="regression",
        family="linear_svm",
        legacy_name="LinearSVR",
        module="sklearn.svm",
        estimator_class="LinearSVR",
        parameters={"max_iter": 5000, "random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("max_iter", 5000), ("random_state", "__RANDOM_STATE__")),
        requires_scaling=True,
        resource_class="medium",
        tuning_parameters=("C",),
    ),
    _entry(
        estimator_id="regression.adaboost",
        display_name="AdaBoost Regressor",
        task_type="regression",
        family="boosting",
        legacy_name="AdaBoostRegressor",
        module="sklearn.ensemble",
        estimator_class="AdaBoostRegressor",
        parameters={"n_estimators": 50, "random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("n_estimators", 50), ("random_state", "__RANDOM_STATE__")),
        resource_class="medium",
        tuning_parameters=("n_estimators", "learning_rate"),
    ),
    _entry(
        estimator_id="regression.mlp",
        display_name="MLP Regressor",
        task_type="regression",
        family="neural_network",
        legacy_name="MLPRegressor",
        module="sklearn.neural_network",
        estimator_class="MLPRegressor",
        parameters={
            "hidden_layer_sizes": (32,), "max_iter": 250, "tol": 0.001,
            "n_iter_no_change": 10, "random_state": "__RANDOM_STATE__",
        },
        notebook_parameters=(
            ("hidden_layer_sizes", (32,)), ("max_iter", 250), ("tol", 0.001),
            ("n_iter_no_change", 10), ("random_state", "__RANDOM_STATE__"),
        ),
        requires_scaling=True,
        resource_class="high",
        resource_units=4,
        max_training_rows=10_000,
        is_fast=False,
    ),
    _entry(
        estimator_id="regression.sgd",
        display_name="SGD Regressor",
        task_type="regression",
        family="linear",
        legacy_name="SGDRegressor",
        module="sklearn.linear_model",
        estimator_class="SGDRegressor",
        parameters={"max_iter": 1000, "tol": 0.001, "random_state": "__RANDOM_STATE__"},
        notebook_parameters=(("max_iter", 1000), ("tol", 0.001), ("random_state", "__RANDOM_STATE__")),
        requires_scaling=True,
        resource_class="low",
        tuning_parameters=("alpha",),
    ),
    _targetless_entry(
        estimator_id="clustering.kmeans",
        display_name="K-Means",
        description="Partitions observations into a configured number of compact clusters around learned centroids.",
        legacy_name="KMeans",
        estimator_class="KMeans",
        methods=("fit", "fit_predict", "predict"),
        defaults={
            "n_clusters": 3,
            "init": "k-means++",
            "n_init": 10,
            "max_iter": 300,
            "random_state": "__RANDOM_STATE__",
        },
        schemas=(
            EstimatorParameterSpec("n_clusters", "integer", 2, 1000),
            EstimatorParameterSpec("init", "string", allowed_values=("k-means++", "random")),
            EstimatorParameterSpec("n_init", "integer", 1, 50),
            EstimatorParameterSpec("max_iter", "integer", 1, 500),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="medium",
        max_training_rows=100_000,
    ),
    _targetless_entry(
        estimator_id="clustering.minibatch_kmeans",
        display_name="MiniBatch K-Means",
        description="Learns centroid-based clusters using bounded mini-batches for faster fitting on larger samples.",
        legacy_name="MiniBatchKMeans",
        estimator_class="MiniBatchKMeans",
        methods=("fit", "fit_predict", "predict"),
        defaults={
            "n_clusters": 3,
            "batch_size": 256,
            "max_iter": 100,
            "n_init": 3,
            "random_state": "__RANDOM_STATE__",
        },
        schemas=(
            EstimatorParameterSpec("n_clusters", "integer", 2, 1000),
            EstimatorParameterSpec("batch_size", "integer", 16, 10_000),
            EstimatorParameterSpec("max_iter", "integer", 1, 500),
            EstimatorParameterSpec("n_init", "integer", 1, 50),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="medium",
        max_training_rows=100_000,
    ),
    _targetless_entry(
        estimator_id="clustering.dbscan",
        display_name="DBSCAN",
        description="Finds density-connected groups and marks observations outside dense regions as noise.",
        legacy_name="DBSCAN",
        estimator_class="DBSCAN",
        methods=("fit", "fit_predict"),
        defaults={"eps": 0.5, "min_samples": 5, "metric": "euclidean", "algorithm": "auto"},
        schemas=(
            EstimatorParameterSpec("eps", "number", 0.000001, 1_000_000),
            EstimatorParameterSpec("min_samples", "integer", 1, 10_000),
            EstimatorParameterSpec(
                "metric", "string", allowed_values=("euclidean", "manhattan", "chebyshev")
            ),
            EstimatorParameterSpec(
                "algorithm", "string", allowed_values=("auto", "ball_tree", "kd_tree", "brute")
            ),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=10_000,
    ),
    _targetless_entry(
        estimator_id="clustering.agglomerative",
        display_name="Agglomerative Clustering",
        description="Builds a hierarchy of clusters by repeatedly merging nearby groups; outputs apply to fitted rows only.",
        legacy_name="AgglomerativeClustering",
        estimator_class="AgglomerativeClustering",
        methods=("fit", "fit_predict"),
        defaults={"n_clusters": 3, "linkage": "ward", "metric": "euclidean"},
        schemas=(
            EstimatorParameterSpec("n_clusters", "integer", 2, 1000, allow_none=True),
            EstimatorParameterSpec(
                "linkage", "string", allowed_values=("ward", "complete", "average", "single")
            ),
            EstimatorParameterSpec(
                "metric", "string", allowed_values=("euclidean", "manhattan", "cosine")
            ),
            EstimatorParameterSpec("distance_threshold", "number", 0, 1_000_000),
        ),
        supports_sparse_input=False,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=7_000,
        max_dense_features=500,
    ),
    _targetless_entry(
        estimator_id="clustering.birch",
        display_name="Birch",
        description="Builds compact subclusters incrementally and can assign new records when the fitted model supports predict.",
        legacy_name="Birch",
        estimator_class="Birch",
        methods=("fit", "fit_predict", "predict"),
        defaults={"threshold": 0.5, "branching_factor": 50, "n_clusters": 3},
        schemas=(
            EstimatorParameterSpec("threshold", "number", 0.00000001, 1_000_000),
            EstimatorParameterSpec("branching_factor", "integer", 2, 1000),
            EstimatorParameterSpec("n_clusters", "integer", 2, 1000),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="medium",
        max_training_rows=100_000,
    ),
    _targetless_entry(
        estimator_id="anomaly_detection.isolation_forest",
        display_name="Isolation Forest",
        description="Detects unusual observations through random partition path lengths.",
        legacy_name="IsolationForest",
        estimator_class="IsolationForest",
        methods=("fit", "fit_predict", "predict", "decision_function", "score_samples"),
        defaults={
            "n_estimators": 100,
            "max_samples": "auto",
            "contamination": "auto",
            "max_features": 1.0,
            "bootstrap": False,
            "random_state": "__RANDOM_STATE__",
            "n_jobs": 1,
        },
        schemas=(
            EstimatorParameterSpec("n_estimators", "integer", 10, 1000),
            EstimatorParameterSpec(
                "max_samples", "integer_fraction_or_auto", 0.000001, 100_000, allowed_values=("auto",)
            ),
            EstimatorParameterSpec(
                "contamination", "number_or_auto", 0.000001, 0.5, allowed_values=("auto",)
            ),
            EstimatorParameterSpec("max_features", "integer_or_fraction", 0.000001, 100_000),
            EstimatorParameterSpec("bootstrap", "boolean"),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647),
            EstimatorParameterSpec("n_jobs", "integer", 1, 8),
        ),
        supports_sparse_input=True,
        requires_scaling=False,
        resource_class="medium",
        max_training_rows=100_000,
        task_type="anomaly_detection",
        module="sklearn.ensemble",
        raw_score_methods=("score_samples", "decision_function"),
        raw_score_direction="lower_is_more_anomalous",
        raw_score_directions=(
            ("score_samples", "lower_is_more_anomalous"),
            ("decision_function", "lower_is_more_anomalous"),
        ),
        output_label_semantics=(("inlier", 1), ("anomaly", -1)),
        threshold_semantics="raw_score < fitted offset; decision_function < 0",
        threshold_source_attribute="offset_",
    ),
    _targetless_entry(
        estimator_id="anomaly_detection.local_outlier_factor",
        display_name="Local Outlier Factor",
        description="Compares local sample density with the density of nearby observations.",
        legacy_name="LocalOutlierFactor",
        estimator_class="LocalOutlierFactor",
        methods=("fit", "fit_predict", "predict", "decision_function", "score_samples"),
        defaults={
            "n_neighbors": 20,
            "algorithm": "auto",
            "leaf_size": 30,
            "metric": "minkowski",
            "p": 2,
            "contamination": "auto",
            "novelty": False,
            "n_jobs": 1,
        },
        schemas=(
            EstimatorParameterSpec("n_neighbors", "integer", 1, 5000),
            EstimatorParameterSpec(
                "algorithm", "string", allowed_values=("auto", "ball_tree", "kd_tree", "brute")
            ),
            EstimatorParameterSpec("leaf_size", "integer", 2, 1000),
            EstimatorParameterSpec(
                "metric", "string", allowed_values=("euclidean", "manhattan", "minkowski", "chebyshev", "cosine")
            ),
            EstimatorParameterSpec("p", "number", 1, 10),
            EstimatorParameterSpec(
                "contamination", "number_or_auto", 0.000001, 0.5, allowed_values=("auto",)
            ),
            EstimatorParameterSpec("novelty", "boolean"),
            EstimatorParameterSpec("n_jobs", "integer", 1, 8),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=5_000,
        task_type="anomaly_detection",
        module="sklearn.neighbors",
        raw_score_methods=("negative_outlier_factor_", "score_samples", "decision_function"),
        raw_score_direction="lower_is_more_anomalous",
        raw_score_directions=(
            ("negative_outlier_factor_", "lower_is_more_anomalous"),
            ("score_samples", "lower_is_more_anomalous"),
            ("decision_function", "lower_is_more_anomalous"),
        ),
        output_label_semantics=(("inlier", 1), ("anomaly", -1)),
        threshold_semantics="training score < fitted offset; decision_function < 0",
        threshold_source_attribute="offset_",
        capability_mode_parameter="novelty",
        mode_true_excluded_methods=("fit_predict",),
        mode_false_excluded_methods=("predict", "decision_function", "score_samples"),
    ),
    _targetless_entry(
        estimator_id="anomaly_detection.one_class_svm",
        display_name="One-Class SVM",
        description="Estimates the support boundary of the feature distribution with a one-class kernel model.",
        legacy_name="OneClassSVM",
        estimator_class="OneClassSVM",
        methods=("fit", "fit_predict", "predict", "decision_function", "score_samples"),
        defaults={
            "kernel": "rbf",
            "nu": 0.1,
            "gamma": "scale",
            "degree": 3,
            "coef0": 0.0,
            "tol": 0.001,
            "cache_size": 128.0,
            "max_iter": 10_000,
        },
        schemas=(
            EstimatorParameterSpec("kernel", "string", allowed_values=("linear", "poly", "rbf", "sigmoid")),
            EstimatorParameterSpec("nu", "number", 0.000001, 1),
            EstimatorParameterSpec("gamma", "number_or_mode", 0.000001, 1_000_000, allowed_values=("scale", "auto")),
            EstimatorParameterSpec("degree", "integer", 1, 10),
            EstimatorParameterSpec("coef0", "number", -1_000_000, 1_000_000),
            EstimatorParameterSpec("tol", "number", 0.000000001, 1),
            EstimatorParameterSpec("cache_size", "number", 32, 256),
            EstimatorParameterSpec("max_iter", "integer", 100, 50_000),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=5_000,
        task_type="anomaly_detection",
        module="sklearn.svm",
        raw_score_methods=("score_samples", "decision_function"),
        raw_score_direction="higher_is_more_normal",
        raw_score_directions=(
            ("score_samples", "higher_is_more_normal"),
            ("decision_function", "lower_is_more_anomalous"),
        ),
        output_label_semantics=(("inlier", 1), ("anomaly", -1)),
        threshold_semantics="raw score < fitted offset; decision_function < 0; nu bounds training errors",
        threshold_source_attribute="offset_",
    ),
    _targetless_entry(
        estimator_id="anomaly_detection.elliptic_envelope",
        display_name="Elliptic Envelope",
        description="Fits a robust covariance envelope for approximately Gaussian feature distributions.",
        legacy_name="EllipticEnvelope",
        estimator_class="EllipticEnvelope",
        methods=("fit", "fit_predict", "predict", "decision_function", "score_samples"),
        defaults={
            "contamination": 0.1,
            "support_fraction": None,
            "assume_centered": False,
            "store_precision": True,
            "random_state": "__RANDOM_STATE__",
        },
        schemas=(
            EstimatorParameterSpec("contamination", "number", 0.000001, 0.5),
            EstimatorParameterSpec("support_fraction", "number", 0.000001, 0.999999, allow_none=True),
            EstimatorParameterSpec("assume_centered", "boolean"),
            EstimatorParameterSpec("store_precision", "boolean"),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647),
        ),
        supports_sparse_input=False,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=10_000,
        max_dense_features=250,
        task_type="anomaly_detection",
        module="sklearn.covariance",
        raw_score_methods=("score_samples", "decision_function"),
        raw_score_direction="higher_is_more_normal",
        raw_score_directions=(
            ("score_samples", "higher_is_more_normal"),
            ("decision_function", "lower_is_more_anomalous"),
        ),
        output_label_semantics=(("inlier", 1), ("anomaly", -1)),
        threshold_semantics="raw score < fitted offset; decision_function < 0",
        threshold_source_attribute="offset_",
    ),
    _targetless_entry(
        estimator_id="dimensionality_reduction.pca",
        display_name="Principal Component Analysis (PCA)",
        description="Projects features onto orthogonal directions ordered by centered-data variance.",
        legacy_name="PCA",
        estimator_class="PCA",
        module="sklearn.decomposition",
        task_type="dimensionality_reduction",
        family="linear_projection",
        methods=("fit", "fit_transform", "transform", "inverse_transform"),
        defaults={
            "n_components": 2,
            "whiten": False,
            "svd_solver": "arpack",
            "tol": 0.0,
            "random_state": None,
        },
        schemas=(
            EstimatorParameterSpec("n_components", "integer", 1, 10_000),
            EstimatorParameterSpec("whiten", "boolean"),
            EstimatorParameterSpec(
                "svd_solver", "string",
                allowed_values=("auto", "full", "arpack", "randomized", "covariance_eigh"),
            ),
            EstimatorParameterSpec("tol", "number", 0, 1),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647, allow_none=True),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=100_000,
        max_dense_features=2_000,
        dimensionality_reduction=DimensionalityReductionCapabilities(
            supports_fit_transform=True,
            supports_transform=True,
            supports_inverse_transform=True,
            inverse_transform_requires=(),
            supports_partial_fit=False,
            supports_explained_variance=True,
            explained_variance_attributes=("explained_variance_", "explained_variance_ratio_"),
            explained_variance_semantics="variance_of_centered_features",
            supports_reconstruction_error=False,
            reconstruction_error_attribute=None,
            component_metadata_type="feature_loadings",
            component_metadata_attributes=("components_",),
            supports_random_state=True,
            sparse_input_restrictions=(
                "Sparse matrices require svd_solver='arpack' or 'covariance_eigh'.",
                "The full and randomized solvers are not declared sparse-compatible.",
            ),
            resource_profile="feature_factorization",
            resource_notes=(
                "Working memory grows with prepared feature count and decomposition workspace.",
                "Transformed output is dense with rows multiplied by n_components values.",
            ),
        ),
    ),
    _targetless_entry(
        estimator_id="dimensionality_reduction.incremental_pca",
        display_name="Incremental PCA",
        description="Computes centered principal components in batches with dense batch materialization.",
        legacy_name="IncrementalPCA",
        estimator_class="IncrementalPCA",
        module="sklearn.decomposition",
        task_type="dimensionality_reduction",
        family="linear_projection",
        methods=("fit", "fit_transform", "transform", "inverse_transform", "partial_fit"),
        defaults={"n_components": 2, "batch_size": None, "whiten": False},
        schemas=(
            EstimatorParameterSpec("n_components", "integer", 1, 10_000),
            EstimatorParameterSpec("batch_size", "integer", 1, 100_000, allow_none=True),
            EstimatorParameterSpec("whiten", "boolean"),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="medium",
        max_training_rows=100_000,
        max_dense_features=1_000,
        dimensionality_reduction=DimensionalityReductionCapabilities(
            supports_fit_transform=True,
            supports_transform=True,
            supports_inverse_transform=True,
            inverse_transform_requires=(),
            supports_partial_fit=True,
            supports_explained_variance=True,
            explained_variance_attributes=("explained_variance_", "explained_variance_ratio_"),
            explained_variance_semantics="variance_of_centered_features",
            supports_reconstruction_error=False,
            reconstruction_error_attribute=None,
            component_metadata_type="feature_loadings",
            component_metadata_attributes=("components_",),
            supports_random_state=False,
            sparse_input_restrictions=(
                "Sparse input is materialized as dense batches during fitting.",
                "Batch materialization must be included in execution-stage resource checks.",
            ),
            resource_profile="incremental_dense_batches",
            resource_notes=(
                "Peak input materialization is bounded by batch_size times prepared features.",
                "batch_size must be at least n_components when both are explicit.",
                "Transformed output is dense with rows multiplied by n_components values.",
            ),
        ),
    ),
    _targetless_entry(
        estimator_id="dimensionality_reduction.truncated_svd",
        display_name="Truncated SVD",
        description="Projects features using an uncentered truncated singular value decomposition; unlike PCA, it does not center the input.",
        legacy_name="TruncatedSVD",
        estimator_class="TruncatedSVD",
        module="sklearn.decomposition",
        task_type="dimensionality_reduction",
        family="linear_projection",
        methods=("fit", "fit_transform", "transform", "inverse_transform"),
        defaults={
            "n_components": 2,
            "algorithm": "randomized",
            "n_iter": 5,
            "n_oversamples": 10,
            "random_state": None,
            "tol": 0.0,
        },
        schemas=(
            EstimatorParameterSpec("n_components", "integer", 1, 10_000),
            EstimatorParameterSpec("algorithm", "string", allowed_values=("randomized", "arpack")),
            EstimatorParameterSpec("n_iter", "integer", 1, 100),
            EstimatorParameterSpec("n_oversamples", "integer", 1, 100),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647, allow_none=True),
            EstimatorParameterSpec("tol", "number", 0, 1),
        ),
        supports_sparse_input=True,
        requires_scaling=False,
        resource_class="medium",
        max_training_rows=100_000,
        max_dense_features=5_000,
        dimensionality_reduction=DimensionalityReductionCapabilities(
            supports_fit_transform=True,
            supports_transform=True,
            supports_inverse_transform=True,
            inverse_transform_requires=(),
            supports_partial_fit=False,
            supports_explained_variance=True,
            explained_variance_attributes=("explained_variance_", "explained_variance_ratio_"),
            explained_variance_semantics="variance_of_uncentered_input_projection",
            supports_reconstruction_error=False,
            reconstruction_error_attribute=None,
            component_metadata_type="right_singular_vectors",
            component_metadata_attributes=("components_",),
            supports_random_state=True,
            sparse_input_restrictions=("Sparse input is supported by the declared randomized and arpack algorithms.",),
            resource_profile="sparse_low_rank_factorization",
            resource_notes=(
                "The input is not centered; outputs and explained variance retain Truncated SVD semantics.",
                "Transformed output is dense with rows multiplied by n_components values.",
            ),
        ),
    ),
    _targetless_entry(
        estimator_id="dimensionality_reduction.kernel_pca",
        display_name="Kernel PCA",
        description="Maps samples through a configured kernel and projects them using kernel eigendecomposition.",
        legacy_name="KernelPCA",
        estimator_class="KernelPCA",
        module="sklearn.decomposition",
        task_type="dimensionality_reduction",
        family="kernel_projection",
        methods=("fit", "fit_transform", "transform", "inverse_transform"),
        defaults={
            "n_components": 2,
            "kernel": "rbf",
            "gamma": None,
            "degree": 3,
            "coef0": 1.0,
            "alpha": 1.0,
            "fit_inverse_transform": False,
            "eigen_solver": "auto",
            "tol": 0.0,
            "max_iter": None,
            "remove_zero_eig": False,
            "random_state": None,
        },
        schemas=(
            EstimatorParameterSpec("n_components", "integer", 1, 5_000),
            EstimatorParameterSpec("kernel", "string", allowed_values=("linear", "poly", "rbf", "sigmoid", "cosine")),
            EstimatorParameterSpec("gamma", "number", 0, 1_000_000, allow_none=True),
            EstimatorParameterSpec("degree", "integer", 1, 20),
            EstimatorParameterSpec("coef0", "number", -1_000_000, 1_000_000),
            EstimatorParameterSpec("alpha", "number", 0, 1_000_000),
            EstimatorParameterSpec("fit_inverse_transform", "boolean"),
            EstimatorParameterSpec("eigen_solver", "string", allowed_values=("auto", "dense", "arpack")),
            EstimatorParameterSpec("tol", "number", 0, 1),
            EstimatorParameterSpec("max_iter", "integer", 1, 100_000, allow_none=True),
            EstimatorParameterSpec("remove_zero_eig", "boolean"),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647, allow_none=True),
        ),
        supports_sparse_input=True,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=5_000,
        max_dense_features=1_000,
        capability_mode_parameter="fit_inverse_transform",
        mode_false_excluded_methods=("inverse_transform",),
        dimensionality_reduction=DimensionalityReductionCapabilities(
            supports_fit_transform=True,
            supports_transform=True,
            supports_inverse_transform=True,
            inverse_transform_requires=("fit_inverse_transform=True",),
            supports_partial_fit=False,
            supports_explained_variance=False,
            explained_variance_attributes=(),
            explained_variance_semantics=None,
            supports_reconstruction_error=False,
            reconstruction_error_attribute=None,
            component_metadata_type="kernel_sample_eigenvectors",
            component_metadata_attributes=("eigenvectors_", "eigenvalues_"),
            supports_random_state=True,
            sparse_input_restrictions=("Sparse feature input is supported; the fitted kernel matrix is dense and sample-sized.",),
            resource_profile="kernel_matrix_quadratic",
            resource_notes=(
                "Kernel matrix storage grows approximately with the square of the training sample count.",
                "The sample-count limit is metadata for a later runtime preflight; it is not enforced here.",
                "Transformed output is dense with rows multiplied by n_components values.",
            ),
        ),
    ),
    _targetless_entry(
        estimator_id="dimensionality_reduction.nmf",
        display_name="Non-negative Matrix Factorization (NMF)",
        description="Factorizes a non-negative feature matrix into non-negative basis and sample coefficients.",
        legacy_name="NMF",
        estimator_class="NMF",
        module="sklearn.decomposition",
        task_type="dimensionality_reduction",
        family="nonnegative_factorization",
        methods=("fit", "fit_transform", "transform", "inverse_transform"),
        defaults={
            "n_components": 2,
            "init": "nndsvda",
            "solver": "cd",
            "beta_loss": "frobenius",
            "tol": 0.0001,
            "max_iter": 200,
            "random_state": None,
        },
        schemas=(
            EstimatorParameterSpec("n_components", "integer", 1, 10_000),
            EstimatorParameterSpec("init", "string", allowed_values=("random", "nndsvd", "nndsvda", "nndsvdar")),
            EstimatorParameterSpec("solver", "string", allowed_values=("cd", "mu")),
            EstimatorParameterSpec("beta_loss", "string", allowed_values=("frobenius", "kullback-leibler", "itakura-saito")),
            EstimatorParameterSpec("tol", "number", 0.000000001, 1),
            EstimatorParameterSpec("max_iter", "integer", 1, 10_000),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647, allow_none=True),
        ),
        supports_sparse_input=True,
        requires_scaling=False,
        requires_nonnegative_input=True,
        resource_class="high",
        max_training_rows=100_000,
        max_dense_features=2_000,
        dimensionality_reduction=DimensionalityReductionCapabilities(
            supports_fit_transform=True,
            supports_transform=True,
            supports_inverse_transform=True,
            inverse_transform_requires=(),
            supports_partial_fit=False,
            supports_explained_variance=False,
            explained_variance_attributes=(),
            explained_variance_semantics=None,
            supports_reconstruction_error=True,
            reconstruction_error_attribute="reconstruction_err_",
            component_metadata_type="nonnegative_basis",
            component_metadata_attributes=("components_",),
            supports_random_state=True,
            sparse_input_restrictions=("Sparse input is supported when all stored values are non-negative.",),
            resource_profile="nonnegative_factor_matrices",
            resource_notes=(
                "Memory includes the input and the learned sample and feature factor matrices.",
                "Negative values must be rejected unless an explicitly configured preprocessing step guarantees non-negative input.",
                "Transformed output is dense with rows multiplied by n_components values.",
            ),
        ),
    ),
    _targetless_entry(
        estimator_id="dimensionality_reduction.fast_ica",
        display_name="Fast Independent Component Analysis (FastICA)",
        description="Separates statistically independent signals using dense whitening and iterative optimization.",
        legacy_name="FastICA",
        estimator_class="FastICA",
        module="sklearn.decomposition",
        task_type="dimensionality_reduction",
        family="independent_component_analysis",
        methods=("fit", "fit_transform", "transform", "inverse_transform"),
        defaults={
            "n_components": 2,
            "algorithm": "parallel",
            "whiten": "unit-variance",
            "fun": "logcosh",
            "max_iter": 200,
            "tol": 0.0001,
            "whiten_solver": "svd",
            "random_state": None,
        },
        schemas=(
            EstimatorParameterSpec("n_components", "integer", 1, 10_000),
            EstimatorParameterSpec("algorithm", "string", allowed_values=("parallel", "deflation")),
            EstimatorParameterSpec("whiten", "string", allowed_values=("unit-variance", "arbitrary-variance")),
            EstimatorParameterSpec("fun", "string", allowed_values=("logcosh", "exp", "cube")),
            EstimatorParameterSpec("max_iter", "integer", 1, 10_000),
            EstimatorParameterSpec("tol", "number", 0.000000001, 1),
            EstimatorParameterSpec("whiten_solver", "string", allowed_values=("svd", "eigh")),
            EstimatorParameterSpec("random_state", "integer", 0, 2_147_483_647, allow_none=True),
        ),
        supports_sparse_input=False,
        requires_scaling=True,
        resource_class="high",
        max_training_rows=100_000,
        max_dense_features=500,
        dimensionality_reduction=DimensionalityReductionCapabilities(
            supports_fit_transform=True,
            supports_transform=True,
            supports_inverse_transform=True,
            inverse_transform_requires=(),
            supports_partial_fit=False,
            supports_explained_variance=False,
            explained_variance_attributes=(),
            explained_variance_semantics=None,
            supports_reconstruction_error=False,
            reconstruction_error_attribute=None,
            component_metadata_type="ica_mixing_and_unmixing",
            component_metadata_attributes=("components_", "mixing_"),
            supports_random_state=True,
            sparse_input_restrictions=(
                "Sparse input is unsupported.",
                "Do not densify before a bounded execution-stage allocation check.",
            ),
            resource_profile="dense_whitening",
            resource_notes=(
                "Whitening and component matrices grow with prepared feature count.",
                "The dense input and transformed output must be included in runtime memory estimates.",
                "Transformed output is dense with rows multiplied by n_components values.",
            ),
        ),
    ),
)

_BY_ID = {entry.id: entry for entry in ESTIMATOR_CATALOG}
_BY_TASK_AND_ALIAS = {
    (entry.task_type, alias): entry
    for entry in ESTIMATOR_CATALOG
    for alias in (entry.legacy_name, *entry.aliases)
}
def _build_estimator_type_index(catalog) -> dict[tuple[str, str], EstimatorSpec]:
    """Index by (module, class); duplicate keys are a catalog bug (CR32)."""
    index: dict[tuple[str, str], EstimatorSpec] = {}
    for entry in catalog:
        key = (entry.sklearn_module, entry.estimator_class)
        if key in index:
            raise ValueError(
                f"Duplicate estimator catalog key {key}: "
                f"{index[key].id} and {entry.id}."
            )
        index[key] = entry
    return index


_BY_ESTIMATOR_TYPE = _build_estimator_type_index(ESTIMATOR_CATALOG)

_OPERATION_ORDER = (
    "fit",
    "fit_transform",
    "partial_fit",
    "fit_predict",
    "predict",
    "predict_proba",
    "decision_function",
    "transform",
    "inverse_transform",
    "score_samples",
)
_OUTPUT_SEMANTICS = {
    "predict_proba": "class_probability",
    "decision_function": "decision_score",
    "fit_transform": "transformed_features",
    "transform": "transformed_features",
    "inverse_transform": "reconstructed_features",
    "score_samples": "sample_score",
}


def effective_estimator_parameters(
    spec: EstimatorSpec,
    parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return catalog defaults overlaid with explicitly supplied parameters.

    The ``__RANDOM_STATE__`` placeholder resolves from current settings at
    read time (CR31), never frozen at catalog import.
    """
    result = {
        name: settings.RANDOM_STATE if value == "__RANDOM_STATE__" else value
        for name, value in spec.default_parameters
    }
    if parameters:
        result.update(parameters)
    return result


def supported_methods_for(
    spec: EstimatorSpec,
    parameters: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Return methods available for this estimator configuration.

    Some estimators, including LocalOutlierFactor, expose mode-dependent
    operations. The catalog's base method list is the superset; the canonical
    parameters determine the operations that may be advertised or called.
    """
    methods = list(spec.supported_methods)
    if spec.capability_mode_parameter is None:
        return tuple(methods)
    effective = effective_estimator_parameters(spec, parameters)
    mode_enabled = bool(effective.get(spec.capability_mode_parameter, False))
    excluded = (
        spec.mode_true_excluded_methods if mode_enabled
        else spec.mode_false_excluded_methods
    )
    return tuple(method for method in methods if method not in excluded)


def anomaly_output_contract(
    spec: EstimatorSpec,
    parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return versioned score, label, threshold, and mode semantics for a detector."""
    if spec.task_type != "anomaly_detection" or spec.raw_score_direction is None:
        raise ValueError(f"Estimator '{spec.id}' has no anomaly output contract.")
    effective = effective_estimator_parameters(spec, parameters)
    primary_method = (
        "negative_outlier_factor_"
        if spec.id == "anomaly_detection.local_outlier_factor"
        and not bool(effective.get("novelty", False))
        else "score_samples"
    )
    directions = dict(spec.raw_score_directions)
    primary_direction = directions.get(primary_method, spec.raw_score_direction)
    return {
        "estimator_parameters": effective,
        "novelty": (
            bool(effective.get(spec.capability_mode_parameter, False))
            if spec.capability_mode_parameter is not None
            else None
        ),
        "raw_score_methods": list(spec.raw_score_methods),
        "primary_raw_score_method": primary_method,
        "raw_score_directions": directions,
        "raw_score_direction": primary_direction,
        "anomaly_score_transform": "preserve"
        if primary_direction == "higher_is_more_anomalous"
        else "negate",
        "normalized_score_direction": "higher_is_more_anomalous",
        "output_label_semantics": dict(spec.output_label_semantics),
        "threshold_semantics": spec.threshold_semantics,
        "threshold_source_attribute": spec.threshold_source_attribute,
    }


def validate_estimator_parameters(
    spec: EstimatorSpec,
    parameters: Mapping[str, Any],
) -> None:
    """Validate parameters against catalog-owned types, ranges, and choices."""
    schemas = {item.name: item for item in spec.parameter_schemas}
    if len(schemas) != len(spec.parameter_schemas):
        raise ValueError(f"Estimator '{spec.id}' has duplicate parameter schemas.")
    unsupported = sorted(set(parameters) - set(schemas))
    if unsupported:
        raise ValueError(
            f"Unsupported estimator parameter(s) for '{spec.id}': {', '.join(unsupported)}."
        )
    for name, value in parameters.items():
        schema = schemas[name]
        if value is None and schema.allow_none:
            continue
        value_type = schema.value_type
        if value_type == "integer":
            matches = type(value) is int
        elif value_type == "number":
            matches = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif value_type == "boolean":
            matches = type(value) is bool
        elif value_type == "string":
            matches = isinstance(value, str)
        elif value_type in {"number_or_auto", "number_or_mode"}:
            matches = (
                isinstance(value, (int, float)) and not isinstance(value, bool)
            ) or (isinstance(value, str) and value in schema.allowed_values)
        elif value_type == "integer_or_fraction":
            matches = (type(value) is int and value >= 1) or (
                type(value) is float and 0 < value <= 1
            )
        elif value_type == "integer_fraction_or_auto":
            matches = (type(value) is int and value >= 1) or (
                type(value) is float and 0 < value <= 1
            ) or (isinstance(value, str) and value in schema.allowed_values)
        else:
            raise ValueError(f"Estimator '{spec.id}' has invalid parameter schema for '{name}'.")
        if not matches:
            if (
                value_type in {"integer_or_fraction", "integer_fraction_or_auto"}
                and type(value) is float
                and value > 1
            ):
                raise ValueError(
                    f"Estimator parameter '{name}' for '{spec.id}' must be an integer or a fraction in (0, 1]."
                )
            raise ValueError(
                f"Estimator parameter '{name}' for '{spec.id}' must have type '{value_type}'."
            )
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # CR33: NaN comparisons are always False, so range checks alone
            # let NaN through; reject non-finite numbers for every schema.
            if not math.isfinite(value):
                raise ValueError(
                    f"Estimator parameter '{name}' for '{spec.id}' must be finite."
                )
            if value_type in {"integer_or_fraction", "integer_fraction_or_auto"}:
                if type(value) is float and value > 1:
                    raise ValueError(
                        f"Estimator parameter '{name}' for '{spec.id}' must be an integer or a fraction in (0, 1]."
                    )
            if schema.minimum is not None and value < schema.minimum:
                raise ValueError(f"Estimator parameter '{name}' for '{spec.id}' must be at least {schema.minimum}.")
            if schema.maximum is not None and value > schema.maximum:
                raise ValueError(f"Estimator parameter '{name}' for '{spec.id}' must be at most {schema.maximum}.")
        elif schema.allowed_values and isinstance(value, str) and value not in schema.allowed_values:
            raise ValueError(
                f"Estimator parameter '{name}' for '{spec.id}' must be one of {schema.allowed_values}."
            )

    if spec.task_type == "dimensionality_reduction":
        _validate_dimensionality_reduction_parameter_combinations(
            spec, effective_estimator_parameters(spec, parameters)
        )


def _validate_dimensionality_reduction_parameter_combinations(
    spec: EstimatorSpec,
    parameters: Mapping[str, Any],
) -> None:
    """Reject supported-but-incompatible combinations before sklearn is called."""
    for name, value in parameters.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
            raise ValueError(f"Estimator parameter '{name}' for '{spec.id}' must be finite.")

    if spec.id == "dimensionality_reduction.incremental_pca":
        batch_size = parameters.get("batch_size")
        n_components = parameters.get("n_components")
        if batch_size is not None and n_components is not None and batch_size < n_components:
            raise ValueError("Incremental PCA batch_size must be at least n_components.")
    elif spec.id == "dimensionality_reduction.nmf":
        if parameters.get("solver") == "cd" and parameters.get("beta_loss") != "frobenius":
            raise ValueError("NMF beta_loss values other than 'frobenius' require solver='mu'.")


def validate_dimensionality_reduction_input(
    identifier: str,
    *,
    n_samples: int,
    n_features: int,
    input_format: str,
    parameters: Mapping[str, Any] | None = None,
    contains_negative_values: bool = False,
    required_operation: str | None = None,
) -> EstimatorSpec:
    """Validate prepared-data shape and reducer-specific input restrictions.

    This is a reusable execution-stage contract. It deliberately estimates no
    allocations and does not materialize or convert input data.
    """
    spec = get_estimator_spec(identifier, task_type="dimensionality_reduction")
    supplied_parameters = parameters or {}
    validate_estimator_parameters(spec, supplied_parameters)
    effective = effective_estimator_parameters(spec, supplied_parameters)

    if type(n_samples) is not int or n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    if type(n_features) is not int or n_features < 1:
        raise ValueError("n_features must be a positive integer.")
    validate_estimator_compatibility(
        identifier,
        "dimensionality_reduction",
        has_target=False,
        input_format=input_format,
        contains_negative_values=contains_negative_values,
    )

    active_methods = supported_methods_for(spec, effective)
    if required_operation is not None and required_operation not in active_methods:
        raise ValueError(
            f"Estimator '{identifier}' is not configured for operation '{required_operation}'."
        )

    n_components = effective.get("n_components")
    if n_components is None:
        n_components = min(n_samples, n_features)
    minimum_dimension = min(n_samples, n_features)

    if spec.id == "dimensionality_reduction.pca":
        solver = effective["svd_solver"]
        if input_format == "sparse" and solver not in {"arpack", "covariance_eigh"}:
            raise ValueError(
                "PCA sparse input requires svd_solver='arpack' or 'covariance_eigh'."
            )
        if solver == "arpack" and n_components >= minimum_dimension:
            raise ValueError("PCA with svd_solver='arpack' requires n_components < min(n_samples, n_features).")
        if n_components > minimum_dimension:
            raise ValueError("PCA n_components cannot exceed min(n_samples, n_features).")
    elif spec.id == "dimensionality_reduction.incremental_pca":
        if n_components > minimum_dimension:
            raise ValueError("Incremental PCA n_components cannot exceed min(n_samples, n_features).")
    elif spec.id == "dimensionality_reduction.truncated_svd":
        if n_components > minimum_dimension:
            raise ValueError("Truncated SVD n_components cannot exceed min(n_samples, n_features).")
        if effective["algorithm"] == "arpack" and n_components >= n_features:
            raise ValueError("Truncated SVD with algorithm='arpack' requires n_components < n_features.")
    elif spec.id == "dimensionality_reduction.kernel_pca":
        if n_components > n_samples:
            raise ValueError("Kernel PCA n_components cannot exceed n_samples.")
        if effective["eigen_solver"] == "arpack" and n_components >= n_samples:
            raise ValueError("Kernel PCA with eigen_solver='arpack' requires n_components < n_samples.")
    elif spec.id in {
        "dimensionality_reduction.nmf",
        "dimensionality_reduction.fast_ica",
    } and n_components > minimum_dimension:
        raise ValueError(f"{spec.display_name} n_components cannot exceed min(n_samples, n_features).")

    return spec


def operation_capabilities(
    spec: EstimatorSpec,
    parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Group declared estimator methods by when and how they can be used.

    The catalog's method declaration remains canonical. In particular,
    ``fit_predict`` produces outputs for rows used by fitting and is never
    advertised as an operation over new rows.
    """
    configured_methods = supported_methods_for(spec, parameters)
    supported = set(configured_methods)
    training_method_names = {"fit", "fit_transform", "partial_fit", "fit_predict"}
    training_operations = [
        name for name in _OPERATION_ORDER if name in supported and name in training_method_names
    ]
    inference_operations = [
        name for name in _OPERATION_ORDER
        if name in supported and name not in training_method_names
    ]
    new_row_operations = list(inference_operations)
    fitted_dataset_outputs = [
        name for name in training_operations if name in {"fit_predict", "fit_transform"}
    ]

    semantics: dict[str, str] = {}
    if "predict" in new_row_operations:
        predict_semantics = {
            "classification": "class_label",
            "regression": "regression_value",
            "clustering": "cluster_assignment",
            "anomaly_detection": "anomaly_label",
        }
        if spec.task_type in predict_semantics:
            semantics["predict"] = predict_semantics[spec.task_type]
    for operation in new_row_operations:
        semantic = _OUTPUT_SEMANTICS.get(operation)
        if operation == "decision_function" and spec.task_type == "anomaly_detection":
            semantic = "anomaly_score"
        if operation == "score_samples" and spec.task_type == "anomaly_detection":
            semantic = "anomaly_score"
        if semantic is not None:
            semantics[operation] = semantic
    if "fit_predict" in fitted_dataset_outputs:
        fitted_semantics = {
            "classification": "fitted_row_class_label",
            "regression": "fitted_row_regression_value",
            "clustering": "fitted_row_cluster_assignment",
            "anomaly_detection": "fitted_row_anomaly_label",
        }
        semantics["fit_predict"] = fitted_semantics.get(
            spec.task_type, "fitted_row_output"
        )
    if "fit_transform" in fitted_dataset_outputs:
        semantics["fit_transform"] = "transformed_features"

    return {
        "supported_methods": list(configured_methods),
        "training_operations": training_operations,
        "inference_operations": inference_operations,
        "new_row_operations": new_row_operations,
        "fitted_dataset_outputs": fitted_dataset_outputs,
        "output_semantics": semantics,
        "supports_probability": (
            spec.supports_probability and "predict_proba" in new_row_operations
        ),
        "new_row_inference": "predict" in new_row_operations,
    }


def list_estimators(task_type: str | None = None) -> tuple[EstimatorSpec, ...]:
    """List implemented entries, optionally restricted to one supported task."""
    if task_type is None:
        return ESTIMATOR_CATALOG
    if task_type not in SUPPORTED_TASK_TYPES:
        raise ValueError(f"Unsupported task type: {task_type}")
    return tuple(entry for entry in ESTIMATOR_CATALOG if entry.task_type == task_type)


def resolve_legacy_name(identifier: str) -> str:
    """Normalize a stable ID or supported alias to its existing API value."""
    entry = _BY_ID.get(identifier)
    if entry is not None:
        return entry.legacy_name
    matches = [
        item for item in ESTIMATOR_CATALOG
        if identifier in {item.legacy_name, *item.aliases}
    ]
    if matches:
        return matches[0].legacy_name
    raise ValueError(f"Unsupported model candidate: {identifier}.")


def get_estimator_spec(identifier: str, *, task_type: str | None = None) -> EstimatorSpec:
    """Resolve an ID or legacy alias, rejecting unsupported task combinations."""
    if identifier in _BY_ID:
        entry = _BY_ID[identifier]
        if task_type is not None and entry.task_type != task_type:
            raise ValueError(
                f"Model candidate '{identifier}' is incompatible with {task_type}."
            )
        return entry
    if task_type is not None:
        entry = _BY_TASK_AND_ALIAS.get((task_type, identifier))
        if entry is not None:
            return entry
        if task_type not in SUPPORTED_TASK_TYPES:
            raise ValueError(f"Unsupported task type: {task_type}")
        if any(identifier in item.aliases or identifier == item.legacy_name for item in ESTIMATOR_CATALOG):
            raise ValueError(
                f"Model candidate '{identifier}' is incompatible with {task_type}."
            )
        raise ValueError(f"Unsupported model candidate: {identifier}.")
    matches = [
        item for item in ESTIMATOR_CATALOG
        if identifier in {item.legacy_name, *item.aliases}
    ]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Model candidate '{identifier}' requires an explicit task type.")
    raise ValueError(f"Unsupported model candidate: {identifier}.")


def get_estimator_spec_for_instance(estimator: Any) -> EstimatorSpec | None:
    """Return registered metadata without constructing another estimator."""
    estimator_type = type(estimator)
    class_name = estimator_type.__qualname__.split(".")[-1]
    # Catalog modules name the public package (sklearn.linear_model) while
    # instances report the implementation submodule (..._logistic).
    for (module, name), entry in _BY_ESTIMATOR_TYPE.items():
        if name == class_name and (
            estimator_type.__module__ == module
            or estimator_type.__module__.startswith(module + ".")
        ):
            return entry
    return None


def validate_estimator_compatibility(
    identifier: str,
    task_type: str,
    *,
    has_target: bool,
    required_methods: tuple[str, ...] = (),
    input_format: str | None = None,
    contains_negative_values: bool = False,
) -> EstimatorSpec:
    """Validate task, target, input representation, and required estimator methods."""
    spec = get_estimator_spec(identifier, task_type=task_type)
    if spec.requires_target and not has_target:
        raise ValueError(f"Model candidate '{identifier}' requires a target.")
    missing_methods = [method for method in required_methods if method not in spec.supported_methods]
    if missing_methods:
        raise ValueError(
            f"Model candidate '{identifier}' does not support required method(s): "
            f"{', '.join(missing_methods)}."
        )
    if input_format == "sparse" and not spec.supports_sparse_input:
        raise ValueError(f"Model candidate '{identifier}' does not support sparse input.")
    if input_format == "dense" and not spec.supports_dense_input:
        raise ValueError(f"Model candidate '{identifier}' does not support dense input.")
    if spec.requires_nonnegative_input and contains_negative_values:
        raise ValueError(f"Model candidate '{identifier}' requires nonnegative input values.")
    if input_format not in {None, "sparse", "dense"}:
        raise ValueError(f"Unsupported input format: {input_format}")
    return spec

