"""Bounded execution contracts for catalogued dimensionality reducers.

This module computes and validates the in-memory projection only. It does not
serialize fitted models or component matrices; those require the Phase 4.4-C
artifact manifest contract.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy import sparse

from app.core import model_catalog
from app.schemas.execution_configuration import TargetlessExecutionConfiguration
from app.services.targetless_preparation import TargetlessFeaturePreparationResult


MAX_ESTIMATE_BYTES = (1 << 63) - 1
RESOURCE_WARNING_RATIO = 0.85


class DimensionalityReductionExecutionError(ValueError):
    """A reducer input, output, or resource estimate violated its contract."""


@dataclass(frozen=True)
class DimensionalityReductionExecutionOutcome:
    """Typed in-memory outcome; matrix, estimator, and row IDs never enter JSON."""

    task_type: Literal["dimensionality_reduction"]
    estimator_id: str
    estimator: Any
    transformed_values: np.ndarray
    fitted_row_count: int
    raw_selected_feature_count: int
    prepared_feature_count: int
    output_component_count: int
    input_shape: tuple[int, int]
    output_shape: tuple[int, int]
    output_dtype: str
    output_feature_names: tuple[str, ...]
    source_row_scope: str
    source_row_id_kind: str
    source_row_mapping: tuple[Any, ...]
    source_row_mapping_sha256: str
    execution_duration_seconds: float
    estimator_statistics: dict[str, Any]
    warnings: tuple[str, ...]
    resource_estimates: dict[str, int]
    resource_warnings: tuple[str, ...]


def _checked_product(name: str, *factors: int) -> int:
    product = 1
    for factor in factors:
        value = int(factor)
        if value < 0:
            raise DimensionalityReductionExecutionError(
                f"Cannot estimate {name}: dimensions must be non-negative."
            )
        if value and product > MAX_ESTIMATE_BYTES // value:
            raise DimensionalityReductionExecutionError(
                f"The {name} estimate exceeds the supported safe integer range. Reduce rows, features, or components."
            )
        product *= value
    return product


def _checked_sum(name: str, *values: int) -> int:
    total = 0
    for value in values:
        integer = int(value)
        if integer < 0 or total > MAX_ESTIMATE_BYTES - integer:
            raise DimensionalityReductionExecutionError(
                f"The {name} estimate exceeds the supported safe integer range. Reduce rows, features, or components."
            )
        total += integer
    return total


def _matrix_dtype(matrix: Any) -> np.dtype:
    try:
        dtype = np.dtype(matrix.dtype)
    except (AttributeError, TypeError) as exc:
        raise DimensionalityReductionExecutionError(
            "Prepared features do not have a numeric matrix dtype."
        ) from exc
    if not np.issubdtype(dtype, np.number):
        raise DimensionalityReductionExecutionError(
            "Prepared features must be numeric before dimensionality reduction."
        )
    return dtype


def _has_negative_values(matrix: Any) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return bool(values.size and np.any(values < 0))


def estimate_dimensionality_reduction_resources(
    spec: model_catalog.EstimatorSpec,
    prepared: TargetlessFeaturePreparationResult,
    configuration: TargetlessExecutionConfiguration,
) -> dict[str, int]:
    """Conservatively guard memory without allocating estimator matrices.

    These planning estimates cover the known input, solver workspace, batches,
    and dense output. BLAS/sklearn allocator behavior can vary, so the sum is not
    an exact process peak-memory prediction.
    """
    matrix = prepared.matrix
    if len(getattr(matrix, "shape", ())) != 2:
        raise DimensionalityReductionExecutionError("Prepared features must be two-dimensional.")
    rows, features = (int(matrix.shape[0]), int(matrix.shape[1]))
    parameters = configuration.estimator_parameters
    components = int(parameters.get("n_components", 2))
    dtype = _matrix_dtype(matrix)
    itemsize = max(8, int(dtype.itemsize))
    input_bytes = int(prepared.resource_usage["output_memory_bytes"])
    prepared_working_bytes = int(prepared.resource_usage["actual_working_set_estimate_bytes"])
    memory_limit_bytes = int(configuration.resource_limits.max_memory_mb) * 1024 * 1024
    dense_required_for_execution = not sparse.issparse(matrix) or spec.id in {
        "dimensionality_reduction.fast_ica",
        "dimensionality_reduction.incremental_pca",
    } or (
        spec.id == "dimensionality_reduction.pca"
        and parameters.get("svd_solver") == "covariance_eigh"
    )

    if spec.max_training_rows is not None and rows > spec.max_training_rows:
        raise DimensionalityReductionExecutionError(
            f"Estimator '{spec.id}' is limited to {spec.max_training_rows:,} prepared rows; received {rows:,}."
        )
    if spec.max_dense_features is not None and (
        dense_required_for_execution
    ) and features > spec.max_dense_features:
        raise DimensionalityReductionExecutionError(
            f"Estimator '{spec.id}' supports at most {spec.max_dense_features:,} dense prepared features; received {features:,}."
        )

    output_bytes = _checked_product("dense transformed output", rows, components, itemsize)
    dense_conversion_bytes = 0
    kernel_matrix_bytes = 0
    batch_materialization_bytes = 0
    workspace_bytes = 0

    if spec.id == "dimensionality_reduction.pca":
        solver = str(parameters.get("svd_solver", "auto"))
        if sparse.issparse(matrix) and solver == "covariance_eigh":
            dense_conversion_bytes = _checked_product(
                "PCA dense solver input", rows, features, itemsize
            )
        covariance_multiplier = 4 if solver == "covariance_eigh" else 2
        covariance_bytes = _checked_product(
            "PCA covariance workspace", features, features, itemsize, covariance_multiplier
        )
        pca_input_workspace_bytes = dense_conversion_bytes or input_bytes
        workspace_bytes = _checked_sum(
            "PCA estimator workspace",
            _checked_product("PCA input workspace", pca_input_workspace_bytes, 2),
            covariance_bytes,
        )
    elif spec.id == "dimensionality_reduction.incremental_pca":
        configured_batch = parameters.get("batch_size")
        default_batch = max(5 * features, components)
        batch_size = min(rows, int(configured_batch) if configured_batch is not None else default_batch)
        batch_materialization_bytes = _checked_product(
            "Incremental PCA dense batch", batch_size, features, itemsize
        )
        workspace_bytes = _checked_sum(
            "Incremental PCA estimator workspace",
            _checked_product("Incremental PCA component workspace", features, components, itemsize, 4),
            _checked_product(
                "Incremental PCA dense batch workspace",
                batch_size,
                features,
                itemsize,
                2,
            ),
            _checked_product("Incremental PCA batch output", batch_size, components, itemsize),
        )
    elif spec.id == "dimensionality_reduction.truncated_svd":
        workspace_bytes = _checked_sum(
            "Truncated SVD estimator workspace",
            _checked_product("Truncated SVD input workspace", input_bytes, 2),
            _checked_product("Truncated SVD factor workspace", max(rows, features), components, itemsize, 2),
        )
    elif spec.id == "dimensionality_reduction.kernel_pca":
        kernel_matrix_bytes = _checked_product("Kernel PCA matrix and eigensolver workspace", rows, rows, itemsize, 4)
        workspace_bytes = _checked_product("Kernel PCA eigenvector workspace", rows, components, itemsize, 2)
        kernel_budget_bytes = memory_limit_bytes // 2
        if kernel_matrix_bytes > kernel_budget_bytes:
            raise DimensionalityReductionExecutionError(
                f"Kernel PCA may require about {kernel_matrix_bytes / (1024 ** 2):.1f} MiB for its kernel matrix and eigensolver, above the {kernel_budget_bytes / (1024 ** 2):.1f} MiB kernel budget. Reduce rows or use a lower-memory estimator."
            )
    elif spec.id == "dimensionality_reduction.nmf":
        factor_bytes = _checked_product(
            "NMF factor matrices", _checked_sum("NMF factor dimensions", rows, features), components, itemsize
        )
        workspace_bytes = _checked_sum(
            "NMF estimator workspace",
            _checked_product("NMF input and iterative workspace", input_bytes, 2),
            _checked_product("NMF factor work buffers", factor_bytes, 3),
        )
    elif spec.id == "dimensionality_reduction.fast_ica":
        if sparse.issparse(matrix):
            dense_conversion_bytes = _checked_product(
                "FastICA dense input conversion", rows, features, itemsize
            )
        fastica_input_bytes = dense_conversion_bytes or input_bytes
        workspace_bytes = _checked_sum(
            "FastICA estimator workspace",
            _checked_product(
                "FastICA whitening and unmixing workspace",
                features,
                features,
                itemsize,
                6,
            ),
            _checked_product("FastICA input and component workspace", fastica_input_bytes, 2),
            _checked_product("FastICA batch output workspace", rows, components, itemsize),
        )

    estimates = {
        "dr_dense_conversion_estimate_bytes": int(dense_conversion_bytes),
        "dr_kernel_matrix_estimate_bytes": int(kernel_matrix_bytes),
        "dr_dense_batch_estimate_bytes": int(batch_materialization_bytes),
        "dr_estimator_workspace_estimate_bytes": int(workspace_bytes),
        "dr_transformed_output_estimate_bytes": int(output_bytes),
    }
    additional_bytes = _checked_sum("dimensionality reduction total", *estimates.values())
    total_bytes = _checked_sum("dimensionality reduction total", prepared_working_bytes, additional_bytes)
    estimates["dr_prepared_working_set_bytes"] = prepared_working_bytes
    estimates["dr_total_working_set_estimate_bytes"] = total_bytes
    estimates["dr_memory_budget_bytes"] = memory_limit_bytes
    if total_bytes > memory_limit_bytes:
        raise DimensionalityReductionExecutionError(
            f"Dimensionality Reduction preflight estimates about {total_bytes / (1024 ** 2):.1f} MiB including prepared features, above the {configuration.resource_limits.max_memory_mb} MiB targetless budget. Reduce rows, prepared features, or components."
        )
    return estimates


def _incremental_batches(rows: int, batch_size: int, n_components: int) -> tuple[tuple[int, int], ...]:
    batch_count = max(1, math.ceil(rows / batch_size))
    if batch_count > rows // n_components:
        raise DimensionalityReductionExecutionError(
            "Incremental PCA cannot divide the fitted rows into batches that are both no larger than batch_size and at least n_components rows. Increase batch_size or reduce n_components."
        )
    base, extra = divmod(rows, batch_count)
    batches: list[tuple[int, int]] = []
    start = 0
    for index in range(batch_count):
        end = start + base + (1 if index < extra else 0)
        if end - start < n_components:
            raise DimensionalityReductionExecutionError(
                "Incremental PCA produced an undersized fitting batch. Increase batch_size or reduce n_components."
            )
        batches.append((start, end))
        start = end
    return tuple(batches)


def _statistics(spec: model_catalog.EstimatorSpec, estimator: Any, output: np.ndarray, warnings_seen: tuple[Any, ...]) -> dict[str, Any]:
    capabilities = spec.dimensionality_reduction
    assert capabilities is not None
    statistics: dict[str, Any] = {}
    if capabilities.supports_explained_variance:
        for attribute in capabilities.explained_variance_attributes:
            values = getattr(estimator, attribute, None)
            if values is None:
                raise DimensionalityReductionExecutionError(
                    f"Estimator '{spec.id}' did not expose its declared {attribute} statistic."
                )
            normalized = np.asarray(values, dtype=np.float64).reshape(-1)
            if not np.isfinite(normalized).all():
                raise DimensionalityReductionExecutionError(
                    f"Estimator '{spec.id}' produced non-finite {attribute} values."
                )
            statistics[attribute] = tuple(float(value) for value in normalized)
        statistics["explained_variance_semantics"] = capabilities.explained_variance_semantics
    if spec.id == "dimensionality_reduction.kernel_pca":
        eigenvalues = getattr(estimator, "eigenvalues_", None)
        if eigenvalues is not None:
            normalized = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
            if not np.isfinite(normalized).all():
                raise DimensionalityReductionExecutionError("Kernel PCA produced non-finite eigenvalues.")
            statistics["kernel_eigenvalues"] = tuple(float(value) for value in normalized)
            statistics["kernel_eigenvalue_count"] = int(normalized.size)
    elif spec.id == "dimensionality_reduction.nmf":
        reconstruction_error = getattr(estimator, "reconstruction_err_", None)
        if reconstruction_error is None or not math.isfinite(float(reconstruction_error)):
            raise DimensionalityReductionExecutionError("NMF did not expose a finite reconstruction error.")
        statistics["reconstruction_error"] = float(reconstruction_error)
    elif spec.id == "dimensionality_reduction.fast_ica":
        components = getattr(estimator, "components_", None)
        mixing = getattr(estimator, "mixing_", None)
        if components is None or mixing is None:
            raise DimensionalityReductionExecutionError("FastICA did not expose its component and mixing matrices.")
        statistics["n_iter"] = int(getattr(estimator, "n_iter_", 0))
        statistics["converged"] = not any(
            item.category.__name__ == "ConvergenceWarning" for item in warnings_seen
        )
        statistics["components_shape"] = [int(value) for value in np.shape(components)]
        statistics["mixing_shape"] = [int(value) for value in np.shape(mixing)]
    return statistics


def execute_dimensionality_reduction(
    spec: model_catalog.EstimatorSpec,
    prepared: TargetlessFeaturePreparationResult,
    configuration: TargetlessExecutionConfiguration,
    *,
    prepare_estimator: Callable[[], Any],
    checkpoint: Callable[[str], None],
    progress: Callable[[str, int, str], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> DimensionalityReductionExecutionOutcome:
    """Preflight, fit, and validate one in-memory projection using the catalog factory."""
    if spec.task_type != "dimensionality_reduction" or spec.dimensionality_reduction is None:
        raise DimensionalityReductionExecutionError("The selected estimator has no DR execution contract.")
    started = monotonic()
    matrix = prepared.matrix
    rows, features = int(matrix.shape[0]), int(matrix.shape[1])
    actual_input_format = prepared.representation
    validation_input_format = (
        "dense"
        if spec.id == "dimensionality_reduction.fast_ica"
        else actual_input_format
    )
    try:
        model_catalog.validate_dimensionality_reduction_input(
            spec.id,
            n_samples=rows,
            n_features=features,
            input_format=validation_input_format,
            parameters=configuration.estimator_parameters,
            contains_negative_values=_has_negative_values(matrix),
            required_operation="fit_transform",
        )
    except (TypeError, ValueError) as exc:
        raise DimensionalityReductionExecutionError(str(exc)) from exc
    checkpoint("dimensionality reduction resource preflight")
    resource_estimates = estimate_dimensionality_reduction_resources(
        spec, prepared, configuration
    )
    budget = resource_estimates["dr_memory_budget_bytes"]
    total_estimate = resource_estimates["dr_total_working_set_estimate_bytes"]
    resource_warnings: list[str] = []
    if total_estimate >= int(budget * RESOURCE_WARNING_RATIO):
        resource_warnings.append(
            "The conservative dimensionality reduction memory estimate is close to the configured run budget."
        )

    checkpoint("dimensionality reduction estimator construction")
    estimator = prepare_estimator()
    transformed: Any
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        if spec.id == "dimensionality_reduction.incremental_pca":
            n_components = int(configuration.estimator_parameters["n_components"])
            configured_batch = configuration.estimator_parameters.get("batch_size")
            batch_size = int(configured_batch) if configured_batch is not None else max(5 * features, n_components)
            batches = _incremental_batches(rows, min(rows, batch_size), n_components)
            partial_fit = getattr(estimator, "partial_fit", None)
            transform = getattr(estimator, "transform", None)
            if not callable(partial_fit) or not callable(transform):
                raise DimensionalityReductionExecutionError(
                    "Incremental PCA must provide partial_fit and transform."
                )
            for index, (start, end) in enumerate(batches):
                checkpoint("Incremental PCA fitting batch")
                batch = matrix[start:end]
                if sparse.issparse(batch):
                    batch = batch.toarray()
                partial_fit(batch)
                if progress is not None:
                    percent = 50 + int(15 * (index + 1) / len(batches))
                    progress("fitting", percent, f"Fitting Incremental PCA batch {index + 1} of {len(batches)}.")

            transformed = np.empty((rows, n_components), dtype=np.result_type(
                _matrix_dtype(matrix), np.asarray(estimator.components_).dtype
            ))
            for index, (start, end) in enumerate(batches):
                checkpoint("Incremental PCA transform batch")
                batch = matrix[start:end]
                if sparse.issparse(batch):
                    batch = batch.toarray()
                batch_output = np.asarray(transform(batch))
                if batch_output.ndim != 2 or batch_output.shape[0] != end - start:
                    raise DimensionalityReductionExecutionError(
                        "Incremental PCA returned a misaligned transform batch."
                    )
                if batch_output.shape[1] != n_components:
                    raise DimensionalityReductionExecutionError(
                        "Incremental PCA returned an unexpected component count."
                    )
                transformed[start:end] = batch_output
                if progress is not None:
                    percent = 70 + int(15 * (index + 1) / len(batches))
                    progress("transform", percent, f"Transforming fitted rows {index + 1} of {len(batches)} batches.")
        else:
            fit_transform = getattr(estimator, "fit_transform", None)
            if not callable(fit_transform):
                raise DimensionalityReductionExecutionError(
                    f"Estimator '{spec.id}' declares fit_transform but does not implement it."
                )
            estimator_input = matrix
            if spec.id == "dimensionality_reduction.fast_ica" and sparse.issparse(matrix):
                checkpoint("bounded FastICA dense conversion")
                estimator_input = matrix.toarray()
            if progress is not None:
                progress("fitting", 50, f"Fitting {spec.display_name} and transforming fitted rows.")
            transformed = fit_transform(estimator_input)

    checkpoint("dimensionality reduction output validation")
    if sparse.issparse(transformed):
        raise DimensionalityReductionExecutionError(
            f"Estimator '{spec.id}' returned sparse output; the declared DR output contract is dense."
        )
    values = np.asarray(transformed)
    if values.ndim != 2 or values.shape[0] != rows or values.shape[1] < 1:
        raise DimensionalityReductionExecutionError(
            "The dimensionality reduction output shape does not match the prepared fitted rows."
        )
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise DimensionalityReductionExecutionError(
            "The dimensionality reduction output contains non-numeric or non-finite values."
        )
    output_components = int(values.shape[1])
    if int(values.nbytes) > resource_estimates["dr_transformed_output_estimate_bytes"]:
        raise DimensionalityReductionExecutionError(
            "The actual dense projection output exceeded its preflight memory estimate. Reduce components or rows."
        )
    statistics = _statistics(spec, estimator, values, tuple(captured))
    prefix = {
        "dimensionality_reduction.pca": "PC",
        "dimensionality_reduction.incremental_pca": "PC",
        "dimensionality_reduction.truncated_svd": "SVD",
        "dimensionality_reduction.kernel_pca": "KPC",
        "dimensionality_reduction.nmf": "NMF",
        "dimensionality_reduction.fast_ica": "IC",
    }[spec.id]
    feature_names = tuple(f"{prefix}{index + 1}" for index in range(output_components))
    warnings_seen = tuple(
        f"{item.category.__name__}: {str(item.message)[:400]}"
        for item in captured
    )
    from app.services.targetless_report_service import source_row_mapping_sha256

    duration = max(0.0, monotonic() - started)
    return DimensionalityReductionExecutionOutcome(
        task_type="dimensionality_reduction",
        estimator_id=spec.id,
        estimator=estimator,
        transformed_values=values,
        fitted_row_count=rows,
        raw_selected_feature_count=prepared.input_feature_count,
        prepared_feature_count=features,
        output_component_count=output_components,
        input_shape=(rows, features),
        output_shape=(int(values.shape[0]), output_components),
        output_dtype=str(values.dtype),
        output_feature_names=feature_names,
        source_row_scope=prepared.source_row_scope,
        source_row_id_kind=prepared.source_row_id_kind,
        source_row_mapping=prepared.source_row_mapping,
        source_row_mapping_sha256=source_row_mapping_sha256(prepared.source_row_mapping),
        execution_duration_seconds=duration,
        estimator_statistics=statistics,
        warnings=warnings_seen,
        resource_estimates=resource_estimates,
        resource_warnings=tuple(resource_warnings),
    )

