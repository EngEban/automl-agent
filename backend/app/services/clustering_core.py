"""In-memory clustering fit and DR handoff. No data loading or persistence."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
from scipy import sparse

from app.core import model_catalog
from app.schemas.execution_configuration import TargetlessResourceLimits
from app.schemas.targetless_composition import RowScope
from app.services.clustering_evaluation import MAX_METRIC_ROWS, evaluate_clustering
from app.services.dimensionality_reduction_execution import (
    DimensionalityReductionExecutionOutcome,
)


class ClusteringCoreError(ValueError):
    """Base for failures at the in-memory fitting boundary."""


class ClusteringInputError(ClusteringCoreError):
    pass


class ClusteringParameterError(ClusteringCoreError):
    pass


class ClusteringResourceError(ClusteringCoreError):
    pass


class ClusteringFitError(ClusteringCoreError):
    pass


class ClusteringEvaluationError(ClusteringCoreError):
    pass


class ClusteringOutputError(ClusteringCoreError):
    pass


@dataclass(frozen=True)
class ClusteringRowAlignment:
    scope: RowScope
    id_kind: str
    mapping: tuple[Any, ...]
    mapping_sha256: str | None = None


@dataclass(frozen=True)
class ClusteringFitConfiguration:
    estimator_id: str
    estimator_parameters: Mapping[str, Any]
    resource_limits: TargetlessResourceLimits
    max_metric_rows: int = MAX_METRIC_ROWS


@dataclass(frozen=True)
class ClusteringFitInput:
    """Borrow the matrix for the duration of fit. The core never transforms it.

    Rows are positional and must match alignment.mapping. Callers must keep the
    matrix stable until fit returns. No full-matrix copy is made by this adapter.
    """

    matrix: Any
    row_count: int
    feature_count: int
    feature_names: tuple[str, ...]
    row_alignment: ClusteringRowAlignment
    configuration: ClusteringFitConfiguration
    upstream_warnings: tuple[str, ...] = ()
    conversion_bytes: int = 0


@dataclass(frozen=True)
class ClusteringFitOutcome:
    estimator: Any
    assignments: np.ndarray
    estimator_id: str
    input_shape: tuple[int, int]
    feature_names: tuple[str, ...]
    row_alignment: ClusteringRowAlignment
    evaluation: dict[str, Any]
    warnings: tuple[str, ...]
    fitting_warnings: tuple[str, ...] = ()
    resource_estimates: dict[str, int] = field(default_factory=dict)
    executed_operations: tuple[str, ...] = ("fit_predict",)


def _validate_configuration(configuration: ClusteringFitConfiguration):
    try:
        spec = model_catalog.get_estimator_spec(
            configuration.estimator_id, task_type="clustering"
        )
        if spec.id != configuration.estimator_id:
            raise ValueError("Use a stable catalog estimator ID.")
        model_catalog.validate_estimator_parameters(
            spec, configuration.estimator_parameters
        )
        parameters = model_catalog.effective_estimator_parameters(
            spec, configuration.estimator_parameters
        )
        if "fit_predict" not in model_catalog.supported_methods_for(spec, parameters):
            raise ValueError("Clustering requires fit_predict.")
        if spec.id == "clustering.agglomerative":
            if (
                parameters.get("linkage") == "ward"
                and parameters.get("metric") != "euclidean"
            ):
                raise ValueError("Ward linkage requires metric='euclidean'.")
            if (parameters.get("distance_threshold") is None) == (
                parameters.get("n_clusters") is None
            ):
                raise ValueError(
                    "Specify either n_clusters or distance_threshold for agglomerative clustering."
                )
        if (
            type(configuration.max_metric_rows) is not int
            or not 2 <= configuration.max_metric_rows <= MAX_METRIC_ROWS
        ):
            raise ValueError(
                f"max_metric_rows must be between 2 and {MAX_METRIC_ROWS}."
            )
        return spec, parameters
    except (TypeError, ValueError) as exc:
        raise ClusteringParameterError(str(exc)) from exc


def _validate_input(
    request: ClusteringFitInput, spec: model_catalog.EstimatorSpec
) -> None:
    matrix = request.matrix
    if not isinstance(matrix, np.ndarray) and not sparse.issparse(matrix):
        raise ClusteringInputError(
            "Clustering requires a NumPy array or CSR/CSC matrix."
        )
    if sparse.issparse(matrix) and matrix.format not in {"csr", "csc"}:
        raise ClusteringInputError(
            "Sparse clustering input must be CSR or CSC; convert explicitly before fitting."
        )
    if len(matrix.shape) != 2 or tuple(matrix.shape) != (
        request.row_count,
        request.feature_count,
    ):
        raise ClusteringInputError(
            "Matrix shape must match the declared row and feature counts."
        )
    if request.row_count < 1 or request.feature_count < 1:
        raise ClusteringInputError(
            "Clustering requires at least one row and one feature."
        )
    if len(request.feature_names) != request.feature_count or any(
        not isinstance(name, str) or not name for name in request.feature_names
    ):
        raise ClusteringInputError(
            "Feature names must match the matrix columns in order."
        )
    alignment = request.row_alignment
    if (
        alignment.scope not in {"full_source", "loaded_sample", "provided_frame"}
        or not alignment.id_kind
    ):
        raise ClusteringInputError(
            "A valid source-row scope and identifier kind are required."
        )
    if len(alignment.mapping) != request.row_count:
        raise ClusteringInputError(
            "Source-row mapping must align with every input row."
        )
    if sparse.issparse(matrix) and not spec.supports_sparse_input:
        raise ClusteringInputError(
            f"Estimator '{spec.id}' does not accept sparse input."
        )
    if not sparse.issparse(matrix) and not spec.supports_dense_input:
        raise ClusteringInputError(
            f"Estimator '{spec.id}' does not accept dense input."
        )
    if not (
        np.issubdtype(matrix.dtype, np.integer)
        or np.issubdtype(matrix.dtype, np.floating)
    ):
        raise ClusteringInputError("Clustering input must have a real numeric dtype.")
    # Bound temporary boolean arrays used for finiteness checks.
    values = matrix.data if sparse.issparse(matrix) else matrix
    for chunk in np.nditer(
        values, flags=["external_loop", "buffered", "zerosize_ok"], buffersize=65536
    ):
        if not np.isfinite(chunk).all():
            raise ClusteringInputError("Clustering input contains NaN or Infinity.")


def _resource_estimates(
    request: ClusteringFitInput, spec: model_catalog.EstimatorSpec
) -> dict[str, int]:
    matrix = request.matrix
    input_bytes = (
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        if sparse.issparse(matrix)
        else matrix.nbytes
    )
    return estimate_clustering_resources(
        request.configuration, rows=request.row_count, features=request.feature_count,
        input_bytes=input_bytes, sparse_input=sparse.issparse(matrix),
        conversion_bytes=request.conversion_bytes, spec=spec,
    )


def estimate_clustering_resources(
    configuration: ClusteringFitConfiguration, *, rows: int, features: int,
    input_bytes: int, sparse_input: bool = False, conversion_bytes: int = 0,
    spec: model_catalog.EstimatorSpec | None = None,
) -> dict[str, int]:
    """Apply the same fit limits to a declared shape before allocating a matrix."""
    if spec is None:
        spec, _ = _validate_configuration(configuration)
    limits = configuration.resource_limits
    if rows > limits.max_rows or (
        spec.max_training_rows is not None and rows > spec.max_training_rows
    ):
        raise ClusteringResourceError(
            f"Estimator '{spec.id}' exceeds the permitted fitted-row limit."
        )
    clusters = model_catalog.effective_estimator_parameters(
        spec, configuration.estimator_parameters
    ).get("n_clusters")
    if clusters is not None and clusters > rows:
        raise ClusteringParameterError(
            "Clustering n_clusters cannot exceed the fitted row count."
        )
    if (
        not sparse_input
        and spec.max_dense_features is not None
        and features > spec.max_dense_features
    ):
        raise ClusteringResourceError(
            f"Estimator '{spec.id}' exceeds its dense feature limit."
        )
    if conversion_bytes < 0:
        raise ClusteringResourceError("conversion_bytes must be nonnegative.")
    estimates = {}
    budget = limits.max_memory_mb * 1024 * 1024
    if spec.id in {"clustering.dbscan", "clustering.agglomerative"}:
        pairwise = rows * rows * np.dtype(np.float64).itemsize
        if pairwise > budget // 2:
            raise ClusteringResourceError(
                f"Estimator '{spec.id}' exceeds the pairwise-memory budget."
            )
        estimates["pairwise_distance_estimate_bytes"] = pairwise
    metric_rows = min(
        rows,
        configuration.max_metric_rows,
        max(2, int(((budget // 4) / 8) ** 0.5)),
    )
    if (
        input_bytes
        + conversion_bytes
        + rows * 8
        + metric_rows * metric_rows * 8
        + sum(estimates.values())
        > budget
    ):
        raise ClusteringResourceError(
            "Clustering input, assignments and evaluation exceed the memory budget."
        )
    return estimates


def _prepare_catalog_estimator(
    spec: model_catalog.EstimatorSpec, parameters: Mapping[str, Any]
):
    estimator = spec.factory()
    estimator.set_params(**parameters)
    return estimator


def fit_clustering(
    request: ClusteringFitInput,
    *,
    prepare_estimator: Callable[..., Any] = _prepare_catalog_estimator,
    checkpoint: Callable[[str], None] = lambda _stage: None,
) -> ClusteringFitOutcome:
    """Fit and evaluate the exact supplied matrix. The caller owns persistence."""
    spec, parameters = _validate_configuration(request.configuration)
    _validate_input(request, spec)
    estimates = _resource_estimates(request, spec)
    checkpoint("clustering fitting")
    try:
        estimator = prepare_estimator(spec, parameters)
    except Exception as exc:
        raise ClusteringParameterError(f"Cannot construct '{spec.id}': {exc}") from exc
    try:
        fit_predict = getattr(estimator, "fit_predict", None)
        if not callable(fit_predict):
            raise TypeError("Estimator does not implement fit_predict.")
        with warnings.catch_warnings(record=True) as captured:
            output = fit_predict(request.matrix)
    except Exception as exc:
        raise ClusteringFitError(
            f"Clustering fit failed for '{spec.id}': {exc}"
        ) from exc
    checkpoint("clustering output validation")
    labels = np.asarray(output)
    if (
        labels.ndim != 1
        or labels.shape[0] != request.row_count
        or not np.issubdtype(labels.dtype, np.integer)
        or not np.isfinite(labels).all()
    ):
        raise ClusteringOutputError(
            "Clustering assignments must be finite integer labels aligned to input rows."
        )
    try:
        evaluation = evaluate_clustering(
            spec.id,
            request.matrix,
            labels,
            estimator=estimator,
            max_metric_rows=min(
                request.configuration.max_metric_rows,
                max(
                    2,
                    int(
                        (
                            (
                                request.configuration.resource_limits.max_memory_mb
                                * 1024
                                * 1024
                                // 4
                            )
                            / 8
                        )
                        ** 0.5
                    ),
                ),
            ),
        )
    except Exception as exc:
        raise ClusteringEvaluationError(
            f"Clustering evaluation failed for '{spec.id}': {exc}"
        ) from exc
    fitting_warnings = tuple(
        f"{item.category.__name__}: {str(item.message)[:400]}" for item in captured
    )
    return ClusteringFitOutcome(
        estimator=estimator,
        assignments=labels,
        estimator_id=spec.id,
        input_shape=tuple(request.matrix.shape),
        feature_names=request.feature_names,
        row_alignment=request.row_alignment,
        evaluation=evaluation,
        warnings=(
            *request.upstream_warnings,
            *fitting_warnings,
            *evaluation.get("warnings", ()),
        ),
        fitting_warnings=fitting_warnings,
        resource_estimates=estimates,
    )


def clustering_input_from_dr(
    outcome: DimensionalityReductionExecutionOutcome,
    configuration: ClusteringFitConfiguration,
) -> ClusteringFitInput:
    """Borrow the DR output and its ordered row mapping without copying values."""
    from app.services.targetless_report_service import source_row_mapping_sha256

    if outcome.task_type != "dimensionality_reduction":
        raise ClusteringInputError("Expected a dimensionality reduction outcome.")
    try:
        spec = model_catalog.get_estimator_spec(
            outcome.estimator_id, task_type="dimensionality_reduction"
        )
        if spec.id != outcome.estimator_id:
            raise ValueError("Expected a stable DR estimator ID.")
    except ValueError as exc:
        raise ClusteringInputError(
            "DR outcome has an incompatible estimator identity."
        ) from exc
    matrix = outcome.transformed_values
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.ndim != 2
        or tuple(matrix.shape) != outcome.output_shape
        or matrix.shape != (outcome.fitted_row_count, outcome.output_component_count)
        or len(outcome.input_shape) != 2
        or outcome.input_shape
        != (outcome.fitted_row_count, outcome.prepared_feature_count)
        or str(matrix.dtype) != outcome.output_dtype
        or len(outcome.output_feature_names) != outcome.output_component_count
        or len(set(outcome.output_feature_names)) != outcome.output_component_count
        or len(outcome.source_row_mapping) != outcome.fitted_row_count
    ):
        raise ClusteringInputError(
            "DR output shape, component schema or source-row mapping is inconsistent."
        )
    if (
        source_row_mapping_sha256(outcome.source_row_mapping)
        != outcome.source_row_mapping_sha256
    ):
        raise ClusteringInputError("DR source-row mapping fingerprint does not match.")
    request = ClusteringFitInput(
        matrix=matrix,
        row_count=outcome.fitted_row_count,
        feature_count=outcome.output_component_count,
        feature_names=outcome.output_feature_names,
        row_alignment=ClusteringRowAlignment(
            outcome.source_row_scope,
            outcome.source_row_id_kind,
            outcome.source_row_mapping,
            outcome.source_row_mapping_sha256,
        ),
        configuration=configuration,
        upstream_warnings=(*outcome.warnings, *outcome.resource_warnings),
    )
    spec, _ = _validate_configuration(configuration)
    _validate_input(request, spec)
    _resource_estimates(request, spec)
    return request
