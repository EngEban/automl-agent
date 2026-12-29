"""Independent feature-only execution for explicit targetless runs."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.artifact_signing import sign_artifact
from app.core import model_catalog
from app.core.artifact_manifest import (
    build_dimensionality_reduction_manifest,
    build_model_manifest,
)
from app.db import crud
from app.db.models import Artifact
from app.schemas.execution_configuration import TargetlessExecutionConfiguration
from app.schemas.targetless_composition import TargetlessCompositionConfiguration
from app.services import core_execution_service
from app.services.execution_configuration import validate_targetless_execution_configuration
from app.services.targetless_preparation import (
    FeaturePreparationError,
    TargetlessFeaturePreparationResult,
    prepare_targetless_features,
)
from app.services.core_execution_service import OperationCancelled
from app.services.anomaly_evaluation import (
    build_threshold_metadata,
    evaluate_external_anomaly_labels,
    orient_anomaly_scores,
    summarize_anomaly_outputs,
)
from app.services.dimensionality_reduction_execution import (
    DimensionalityReductionExecutionError,
    execute_dimensionality_reduction,
)
from app.services.clustering_core import (
    ClusteringCoreError,
    ClusteringFitConfiguration,
    ClusteringFitInput,
    ClusteringRowAlignment,
    fit_clustering,
)

logger = logging.getLogger(__name__)


def _bounded_dimensionality_reduction_statistics(
    statistics: dict[str, Any],
) -> dict[str, Any]:
    """Project estimator diagnostics to small JSON-safe aggregates and previews."""
    bounded: dict[str, Any] = {}
    for name, value in statistics.items():
        if name.endswith("_shape") and isinstance(value, (tuple, list)):
            bounded[name] = [int(item) for item in value[:10]]
            continue
        if isinstance(value, (tuple, list)) and value and all(
            isinstance(item, (int, float)) and math.isfinite(float(item))
            for item in value
        ):
            bounded[f"{name}_count"] = len(value)
            bounded[f"{name}_sum"] = float(sum(value))
            bounded[f"{name}_preview"] = [float(item) for item in value[:5]]
        elif isinstance(value, (str, bool, int, float)) or value is None:
            bounded[name] = value
        elif isinstance(value, (tuple, list)):
            bounded[name] = [item for item in value[:10] if isinstance(item, (str, int, float, bool))]
        elif isinstance(value, dict):
            bounded[name] = {
                str(key): item
                for key, item in list(value.items())[:10]
                if isinstance(item, (str, int, float, bool)) or item is None
            }
    return bounded


class TargetlessExecutionError(RuntimeError):
    """A targetless estimator or execution contract could not be honored."""


class TargetlessExecutionDeadlineExceeded(TimeoutError):
    """A targetless run exceeded its server-controlled execution deadline."""


def _matrix_bytes(value: Any) -> int:
    if sparse.issparse(value):
        matrix = value.tocsr(copy=False)
        return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
    return int(np.asarray(value).nbytes)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact_file:
        for block in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_output(output: Any, expected_rows: int) -> tuple[Any, dict[str, Any], int]:
    if sparse.issparse(output):
        normalized = output.tocsr()
        shape = tuple(int(item) for item in normalized.shape)
        dtype = str(normalized.dtype)
    else:
        normalized = np.asarray(output)
        shape = tuple(int(item) for item in normalized.shape)
        dtype = str(normalized.dtype)
    if len(shape) not in {1, 2} or shape[0] != expected_rows:
        raise TargetlessExecutionError(
            "The estimator output is not aligned to the prepared fitted rows."
        )
    numeric_values = normalized.data if sparse.issparse(normalized) else normalized
    if np.issubdtype(np.asarray(numeric_values).dtype, np.number):
        if not np.isfinite(numeric_values).all():
            raise TargetlessExecutionError(
                "The estimator produced non-finite fitted-row outputs."
            )
    summary: dict[str, Any] = {"shape": list(shape), "dtype": dtype}
    if len(shape) == 1:
        # Only aggregate counts enter the database; row values stay in the artifact.
        try:
            summary["unique_value_count"] = int(pd.Series(normalized).nunique(dropna=False))
        except (TypeError, ValueError):
            summary["unique_value_count"] = None
    return normalized, summary, _matrix_bytes(normalized)


def _prepare_estimator(spec: model_catalog.EstimatorSpec, parameters: dict[str, Any]) -> Any:
    estimator = spec.factory()
    if parameters:
        set_params = getattr(estimator, "set_params", None)
        if not callable(set_params):
            raise TargetlessExecutionError(
                f"Estimator '{spec.id}' cannot apply the configured parameters."
            )
        set_params(**parameters)
    return estimator


def _check_anomaly_resource_limits(
    spec: model_catalog.EstimatorSpec,
    prepared: TargetlessFeaturePreparationResult,
    configuration: TargetlessExecutionConfiguration,
) -> dict[str, int]:
    rows = int(prepared.output_row_count)
    width = int(prepared.output_feature_count)
    if spec.max_training_rows is not None and rows > spec.max_training_rows:
        raise TargetlessExecutionError(
            f"Estimator '{spec.id}' is limited to {spec.max_training_rows:,} fitted rows; "
            f"this dataset has {rows}."
        )
    if spec.max_dense_features is not None and width > spec.max_dense_features:
        raise TargetlessExecutionError(
            f"Estimator '{spec.id}' supports at most {spec.max_dense_features} dense features."
        )
    if spec.id == "anomaly_detection.elliptic_envelope" and width >= rows:
        raise TargetlessExecutionError(
            "Elliptic Envelope requires fewer transformed features than fitted rows. "
            "Reduce features or use a larger dataset."
        )

    estimates: dict[str, int] = {}
    if spec.id in {
        "anomaly_detection.local_outlier_factor",
        "anomaly_detection.one_class_svm",
    }:
        pairwise_jobs = (
            min(
                int(configuration.estimator_parameters.get("n_jobs", 1)),
                settings.TARGETLESS_MAX_ESTIMATOR_JOBS,
            )
            if spec.id == "anomaly_detection.local_outlier_factor"
            else 1
        )
        pairwise_bytes = rows * rows * np.dtype(np.float64).itemsize * pairwise_jobs
        pairwise_budget = configuration.resource_limits.max_memory_mb * 1024 * 1024 // 2
        estimates["pairwise_working_set_estimate_bytes"] = pairwise_bytes
        if pairwise_bytes > pairwise_budget:
            raise TargetlessExecutionError(
                f"Estimator '{spec.id}' may require about {pairwise_bytes / (1024 * 1024):.1f} MiB "
                "for neighborhood or kernel work, above half of the targetless memory limit. "
                "Reduce rows or select a lower-memory estimator."
            )
    parameters = configuration.estimator_parameters
    if spec.id == "anomaly_detection.isolation_forest":
        max_samples = parameters.get("max_samples", "auto")
        if isinstance(max_samples, int) and max_samples > rows:
            raise TargetlessExecutionError(
                "Isolation Forest max_samples cannot exceed the fitted row count."
            )
        max_features = parameters.get("max_features", 1.0)
        if isinstance(max_features, int) and max_features > width:
            raise TargetlessExecutionError(
                "Isolation Forest max_features cannot exceed the transformed feature count."
            )
        if max_samples == "auto":
            sample_count = min(256, rows)
        elif isinstance(max_samples, float):
            sample_count = max(1, int(math.ceil(max_samples * rows)))
        else:
            sample_count = int(max_samples)
        configured_features = parameters.get("max_features", 1.0)
        feature_count = (
            max(1, int(math.ceil(configured_features * width)))
            if isinstance(configured_features, float)
            else int(configured_features)
        )
        tree_count = int(parameters.get("n_estimators", 100))
        estimates["forest_state_estimate_bytes"] = (
            tree_count * max(1, (2 * sample_count - 1)) * (64 + 8 * feature_count)
        )
    elif spec.id == "anomaly_detection.one_class_svm":
        estimates["kernel_cache_estimate_bytes"] = int(
            float(parameters.get("cache_size", 128.0)) * 1024 * 1024
        )
    elif spec.id == "anomaly_detection.elliptic_envelope":
        estimates["covariance_working_set_estimate_bytes"] = width * width * 8 * 4
    estimates["estimator_input_rows"] = rows
    estimates["estimator_input_features"] = width
    estimator_memory = sum(
        value
        for key, value in estimates.items()
        if key.endswith("_estimate_bytes")
    )
    if (
        estimator_memory + int(prepared.resource_usage["actual_working_set_estimate_bytes"])
        > configuration.resource_limits.max_memory_mb * 1024 * 1024
    ):
        raise TargetlessExecutionError(
            f"Estimator '{spec.id}' resource estimates exceed the targetless memory limit. Reduce rows, features, or estimator parameters."
        )
    return estimates


def _bounded_clustering_summary(evaluation: dict[str, Any]) -> dict[str, Any]:
    distribution = evaluation["cluster_size_distribution"]
    sorted_sizes = sorted(
        distribution.items(), key=lambda item: (-item[1], int(item[0]))
    )
    cap = 50
    return {
        "cluster_count": int(evaluation["cluster_count"]),
        "cluster_size_distribution": dict(sorted_sizes[:cap]),
        "cluster_size_distribution_truncated": len(sorted_sizes) > cap,
        "noise_count": int(evaluation["noise_count"]),
        "noise_ratio": float(evaluation["noise_ratio"]),
        "evaluation_scope": evaluation["evaluation_scope"],
        "metric_sample_rows": int(evaluation["metric_sample_rows"]),
        "metrics": dict(evaluation["metrics"]),
        "warnings": [str(item)[:400] for item in evaluation["warnings"][:20]],
    }


def _anomaly_diagnostics(spec: model_catalog.EstimatorSpec, estimator: Any) -> dict[str, Any]:
    if spec.id == "anomaly_detection.isolation_forest":
        return {
            "tree_count": int(len(getattr(estimator, "estimators_", ()))),
            "max_samples": int(getattr(estimator, "max_samples_", 0)),
            "max_features": int(getattr(estimator, "n_features_in_", 0)),
        }
    if spec.id == "anomaly_detection.local_outlier_factor":
        return {
            "novelty": bool(getattr(estimator, "novelty", False)),
            "n_neighbors": int(getattr(estimator, "n_neighbors_", getattr(estimator, "n_neighbors", 0))),
            "fit_reference_scores_available": hasattr(estimator, "negative_outlier_factor_"),
        }
    if spec.id == "anomaly_detection.one_class_svm":
        support_vectors = getattr(estimator, "support_vectors_", None)
        return {
            "kernel": str(getattr(estimator, "kernel", "unknown")),
            "nu": float(getattr(estimator, "nu", 0.0)),
            "support_vector_count": int(len(support_vectors)) if support_vectors is not None else 0,
            "fit_iterations": int(np.asarray(getattr(estimator, "n_iter_", 0)).sum()),
        }
    if spec.id == "anomaly_detection.elliptic_envelope":
        support = getattr(estimator, "support_", None)
        location = getattr(estimator, "location_", None)
        return {
            "contamination": float(getattr(estimator, "contamination", 0.0)),
            "support_fraction": getattr(estimator, "support_fraction", None),
            "robust_support_rows": int(np.count_nonzero(support)) if support is not None else 0,
            "covariance_feature_count": int(np.size(location)) if location is not None else 0,
        }
    return {}


def _clustering_metric_row_limit(configuration: TargetlessExecutionConfiguration) -> int:
    """Keep silhouette's pairwise working set within a quarter of the run budget."""
    memory_bytes = configuration.resource_limits.max_memory_mb * 1024 * 1024
    memory_bound = max(2, int(math.sqrt((memory_bytes // 4) / 8)))
    return min(2_000, memory_bound)


def _artifact_directory(session_id: str, run_id: str) -> Path:
    storage_root = Path(settings.STORAGE_DIR).resolve()
    sessions_root = (storage_root / "sessions").resolve()
    session_root = (sessions_root / str(session_id)).resolve()
    session_root.relative_to(sessions_root)
    run_key = hashlib.sha256(str(run_id).encode("utf-8")).hexdigest()
    directory = (session_root / "targetless_runs" / run_key).resolve()
    directory.relative_to(session_root)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _json_source_row_id(value: Any) -> Any:
    """Convert supported source identifiers to finite JSON scalars."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TargetlessExecutionError("Source row identifiers must be finite JSON values.")
        return value
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return str(value)
    raise TargetlessExecutionError("Source row identifiers must be supported JSON scalar values.")


def _write_json_atomically(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        json.dump(value, output_file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        output_file.flush()
        os.fsync(output_file.fileno())


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as artifact_file:
        os.fsync(artifact_file.fileno())


def _persist_dimensionality_reduction_artifacts(
    db: DBSession,
    *,
    run: Any,
    session: Any,
    user_id: str,
    spec: model_catalog.EstimatorSpec,
    validated: TargetlessExecutionConfiguration,
    frame: pd.DataFrame,
    prepared: TargetlessFeaturePreparationResult,
    outcome: Any,
    summary: dict[str, Any],
    compact_statistics: dict[str, Any],
    checkpoint: Callable[[str], None],
    publication: Any | None = None,
) -> dict[str, Any]:
    """Publish DR model and mmap-friendly result artifacts as one registration step."""
    run_id = str(run.id)
    session_id = str(session.id)
    input_schema = {
        column: str(frame[column].dtype) for column in prepared.resolved_input_columns
    }
    preprocessor = prepared.fitted_pipeline.named_steps.get("preprocessor")
    preprocessing = {
        "configuration": (
            validated.preprocessing.model_dump(mode="json")
            if validated.preprocessing is not None
            else {}
        ),
        "feature_selection": (
            validated.feature_selection.model_dump(mode="json")
            if validated.feature_selection is not None
            else None
        ),
        "resource_limits": validated.resource_limits.model_dump(mode="json"),
        "pipeline_steps": list(prepared.fitted_pipeline.named_steps),
        "fitted": True,
        "effective_numeric_scaling": bool(
            getattr(preprocessor, "effective_scale_numeric_", False)
        ),
        "effective_nonnegative_scaling": bool(
            getattr(preprocessor, "effective_nonnegative_numeric_", False)
        ),
        "dropped_features": [dict(item) for item in prepared.dropped_features[:500]],
        "dropped_features_total_count": len(prepared.dropped_features),
        "dropped_features_truncated_count": max(
            0, len(prepared.dropped_features) - 500
        ),
        "feature_selection_tracking": prepared.feature_selection_tracking,
        "excluded_session_target_column": validated.excluded_session_target_column,
    }
    manifest = build_dimensionality_reduction_manifest(
        spec,
        outcome.estimator,
        estimator_parameters=dict(validated.estimator_parameters),
        run_id=run_id,
        session_id=session_id,
        owner_id=str(user_id),
        input_shape=list(outcome.input_shape),
        input_columns=list(prepared.resolved_input_columns),
        input_feature_schema=input_schema,
        prepared_feature_names=list(prepared.output_feature_names),
        output_shape=list(outcome.output_shape),
        output_feature_names=list(outcome.output_feature_names),
        preprocessing=preprocessing,
        estimator_statistics=compact_statistics,
    )
    source_mapping_digest = outcome.source_row_mapping_sha256
    targetless_metadata = {
        "operation_kind": "targetless",
        "task_type": "dimensionality_reduction",
        **({"composition": {"operation_kind": "targetless_composition", "stage": "dimensionality_reduction"}}
           if publication is not None else {}),
        "estimator_id": spec.id,
        "input_columns": list(prepared.resolved_input_columns),
        "input_feature_schema": input_schema,
        "prepared_feature_names": list(prepared.output_feature_names),
        "output_feature_names": list(outcome.output_feature_names),
        "output_scope": "fitted_rows",
        "source_row_scope": outcome.source_row_scope,
        "source_row_id_kind": outcome.source_row_id_kind,
        "source_row_count": (
            prepared.original_source_row_count
            if prepared.original_source_row_count is not None
            else len(frame)
        ),
        "source_row_mapping_sha256": source_mapping_digest,
        "dimensionality_reduction_summary": summary,
        "effective_parameters": dict(validated.estimator_parameters),
        "feature_selection": (
            validated.feature_selection.model_dump(mode="json")
            if validated.feature_selection is not None
            else None
        ),
        "feature_selection_tracking": prepared.feature_selection_tracking,
        "excluded_session_target_column": validated.excluded_session_target_column,
    }
    bundle = {
        "artifact_format_version": 1,
        "artifact_kind": "fitted_model",
        "pipeline": prepared.fitted_pipeline,
        "estimator": outcome.estimator,
        "task_type": "dimensionality_reduction",
        "input_columns": list(prepared.resolved_input_columns),
        "feature_schema": input_schema,
        "processed_feature_names": list(prepared.output_feature_names),
        "model_manifest": manifest,
        "targetless_metadata": targetless_metadata,
    }
    directory = _artifact_directory(session_id, run_id)
    nonce = uuid.uuid4().hex
    model_path = directory / f"dimensionality_reduction_model_{nonce}.joblib"
    result_path = directory / f"dimensionality_reduction_values_{nonce}.npy"
    mapping_path = result_path.with_suffix(".rows.json")
    temporary_paths = [
        directory / f".{nonce}.model.pending",
        directory / f".{nonce}.values.pending",
        directory / f".{nonce}.rows.pending",
    ]
    published_paths: list[Path] = []
    if publication is not None:
        publication.track(*temporary_paths, model_path, result_path, mapping_path)
    try:
        checkpoint("dimensionality reduction artifact write")
        joblib.dump(bundle, temporary_paths[0])
        _fsync_file(temporary_paths[0])
        with temporary_paths[1].open("wb") as output_file:
            np.save(output_file, np.asarray(outcome.transformed_values), allow_pickle=False)
            output_file.flush()
            os.fsync(output_file.fileno())
        serialized_mapping = [
            _json_source_row_id(value) for value in prepared.source_row_mapping
        ]
        _write_json_atomically(temporary_paths[2], serialized_mapping)
        checkpoint("dimensionality reduction artifact validation")
        mapped_output = np.load(temporary_paths[1], mmap_mode="r", allow_pickle=False)
        if (
            mapped_output.shape != tuple(outcome.output_shape)
            or not np.issubdtype(mapped_output.dtype, np.number)
            or mapped_output.dtype.hasobject
            or len(serialized_mapping) != outcome.fitted_row_count
        ):
            raise TargetlessExecutionError("The dimensionality reduction result artifacts failed shape validation.")
        for start in range(0, len(mapped_output), 4096):
            checkpoint("dimensionality reduction artifact validation")
            if not np.isfinite(mapped_output[start : start + 4096]).all():
                raise TargetlessExecutionError("The dimensionality reduction result artifact contains non-finite values.")
        del mapped_output
        checkpoint("dimensionality reduction artifact publication")
        for temporary_path, final_path in zip(
            temporary_paths, (model_path, result_path, mapping_path), strict=True
        ):
            os.replace(temporary_path, final_path)
            published_paths.append(final_path)

        sign_artifact(
            model_path, kind="targetless_artifact",
            metadata={
                "session_id": session_id, "run_id": run_id,
                "owner_id": str(user_id),
            },
        )
        model_sha256 = _sha256_file(model_path)
        result_sha256 = _sha256_file(result_path)
        mapping_file_sha256 = _sha256_file(mapping_path)
        public_metadata = {
            key: value
            for key, value in targetless_metadata.items()
            if key not in {"prepared_feature_names", "output_feature_names"}
        }
        supported_operations = sorted(
            set(manifest["training_operations"])
            | set(manifest["new_row_operations"])
        )
        model_artifact = Artifact(
            session_id=session_id,
            artifact_type="targetless_model",
            file_path=str(model_path),
            meta={
                "run_id": run_id,
                "operation_kind": "targetless",
                "artifact_format_version": 1,
                "task_type": "dimensionality_reduction",
                "estimator_id": spec.id,
                "supported_operations": supported_operations,
                "output_semantics": manifest["output_semantics"],
                "model_manifest": manifest,
                "targetless_metadata": public_metadata,
                "artifact_sha256": model_sha256,
            },
        )
        db.add(model_artifact)
        db.flush()
        result_metadata = {
            **public_metadata,
            "result_format": "npy_dense_matrix",
            "result_shape": list(outcome.output_shape),
            "result_dtype": outcome.output_dtype,
            "source_row_mapping_sha256": source_mapping_digest,
        }
        fitted_output_operation = manifest["fitted_dataset_outputs"][0]
        result_artifact = Artifact(
            session_id=session_id,
            artifact_type="targetless_result",
            file_path=str(result_path),
            meta={
                "run_id": run_id,
                "operation_kind": "targetless",
                "artifact_format_version": 1,
                "task_type": "dimensionality_reduction",
                "estimator_id": spec.id,
                "model_artifact_id": str(model_artifact.id),
                "supported_operations": [fitted_output_operation],
                "output_semantics": {
                    fitted_output_operation: manifest["output_semantics"][fitted_output_operation]
                },
                "model_manifest": manifest,
                "targetless_metadata": result_metadata,
                "artifact_sha256": result_sha256,
                "source_row_mapping_sha256": source_mapping_digest,
                "source_row_mapping_artifact_sha256": mapping_file_sha256,
            },
        )
        db.add(result_artifact)
        db.flush()
        model_meta = dict(model_artifact.meta or {})
        model_meta["result_artifact_id"] = str(result_artifact.id)
        model_artifact.meta = model_meta
        checkpoint("dimensionality reduction artifact registration")
        if publication is None:
            db.commit()
        return {
            "artifact_id": str(model_artifact.id),
            "model_artifact_id": str(model_artifact.id),
            "result_artifact_id": str(result_artifact.id),
            "model_artifact_sha256": model_sha256,
            "result_artifact_sha256": result_sha256,
            "source_row_mapping_artifact_sha256": mapping_file_sha256,
            "model_manifest": manifest,
        }
    except Exception:
        if publication is None:
            db.rollback()
            for path in published_paths + temporary_paths:
                try:
                    path.unlink(missing_ok=True)
                    path.with_name(path.name + ".sig.json").unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not clean an unpublished dimensionality reduction artifact")
        raise


def execute_targetless_configuration(
    configuration: TargetlessExecutionConfiguration | TargetlessCompositionConfiguration,
    db: DBSession,
    *,
    run_id: str,
    user_id: str,
    cancellation_requested: Callable[[], bool],
    progress: Callable[[str, int, str], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    utcnow: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Load, revalidate, fit, and persist one explicit targetless execution.

    This path never constructs y, calls ``prepare_xy_for_training``, or invokes
    the supervised trainer, holdout, CV, or metric-selection code.
    """
    started_at = utcnow()
    started_clock = monotonic()
    deadline = started_clock + min(
        configuration.resource_limits.max_execution_seconds,
        settings.TARGETLESS_MAX_EXECUTION_SECONDS,
    )

    def checkpoint(stage: str) -> None:
        if cancellation_requested():
            raise OperationCancelled(f"Targetless execution cancelled before {stage}.")
        if monotonic() > deadline:
            raise TargetlessExecutionDeadlineExceeded(
                f"Targetless execution exceeded its {int(deadline - started_clock)} second deadline before {stage}."
            )

    if progress is not None:
        progress("dataset", 5, "Loading the selected dataset.")
    checkpoint("dataset loading")
    run = crud.get_run(db, run_id)
    session = crud.get_session(db, configuration.session_id)
    if (
        run is None
        or session is None
        or str(run.session_id) != str(configuration.session_id)
        or str(run.requested_by) != str(user_id)
        or str(session.user_id) != str(user_id)
    ):
        raise PermissionError("Targetless execution ownership does not match the run and dataset.")
    if session.archived_at is not None:
        raise TargetlessExecutionError(
            "The dataset was archived before execution. Restore it and submit a new run."
        )
    frame = core_execution_service.load_dataset(db, str(session.id))
    if not isinstance(frame, pd.DataFrame):
        raise TargetlessExecutionError("The selected dataset could not be loaded as a table.")

    if isinstance(configuration, TargetlessCompositionConfiguration):
        from app.services.targetless_composition_execution import execute_targetless_composition

        return execute_targetless_composition(
            configuration, db, run=run, session=session, frame=frame, user_id=user_id,
            checkpoint=checkpoint, progress=progress, monotonic=monotonic, utcnow=utcnow,
            started_clock=started_clock, prepare_estimator=_prepare_estimator,
        )

    try:
        validated = validate_targetless_execution_configuration(
            str(session.id),
            configuration,
            frame,
            stored_target_column=getattr(session, "target_column", None),
        )
    except (TypeError, ValueError) as exc:
        raise TargetlessExecutionError(str(exc)) from exc
    if validated.model_dump(mode="json") != configuration.model_dump(mode="json"):
        raise TargetlessExecutionError(
            "The stored targetless configuration no longer matches current server limits or dataset metadata. Submit a new run."
        )
    spec = model_catalog.get_estimator_spec(
        validated.estimator_id, task_type=validated.task_type
    )
    if spec.requires_target or "fit" not in spec.supported_methods and "fit_predict" not in spec.supported_methods:
        raise TargetlessExecutionError(
            f"Estimator '{spec.id}' does not declare a supported targetless fitting operation."
        )
    if not spec.supports_dense_input and not spec.supports_sparse_input:
        raise TargetlessExecutionError(
            f"Estimator '{spec.id}' does not support a usable matrix representation."
        )
    if spec.max_training_rows is not None and len(frame) > spec.max_training_rows:
        raise TargetlessExecutionError(
            f"Estimator '{spec.id}' is limited to {spec.max_training_rows:,} rows."
        )

    checkpoint("feature preparation")
    if progress is not None:
        progress("preprocessing", 20, "Fitting feature-only preprocessing.")
    try:
        prepared: TargetlessFeaturePreparationResult = prepare_targetless_features(
            frame,
            validated,
            defer_dense_conversion=validated.task_type == "dimensionality_reduction",
            stored_target_column=getattr(session, "target_column", None),
        )
    except FeaturePreparationError:
        raise
    resource_estimates = {}
    if validated.task_type == "anomaly_detection":
        resource_estimates = _check_anomaly_resource_limits(spec, prepared, validated)
    checkpoint("estimator fitting")

    if validated.task_type == "dimensionality_reduction":
        try:
            outcome = execute_dimensionality_reduction(
                spec,
                prepared,
                validated,
                prepare_estimator=lambda: _prepare_estimator(
                    spec, validated.estimator_parameters
                ),
                checkpoint=checkpoint,
                progress=progress,
                monotonic=monotonic,
            )
        except DimensionalityReductionExecutionError as exc:
            raise TargetlessExecutionError(str(exc)) from exc

        checkpoint("dimensionality reduction result summary")
        completed_at = utcnow()
        duration_seconds = max(0.0, monotonic() - started_clock)
        compact_statistics = _bounded_dimensionality_reduction_statistics(
            outcome.estimator_statistics
        )
        summary = {
            "fitted_row_count": outcome.fitted_row_count,
            "raw_selected_feature_count": outcome.raw_selected_feature_count,
            "prepared_feature_count": outcome.prepared_feature_count,
            "output_component_count": outcome.output_component_count,
            "input_shape": list(outcome.input_shape),
            "output_shape": list(outcome.output_shape),
            "output_dtype": outcome.output_dtype,
            "output_feature_name_count": len(outcome.output_feature_names),
            "output_feature_names_preview": list(outcome.output_feature_names[:50]),
            "source_row_scope": outcome.source_row_scope,
            "source_row_id_kind": outcome.source_row_id_kind,
            "source_row_mapping_sha256": outcome.source_row_mapping_sha256,
            "execution_duration_seconds": round(duration_seconds, 6),
            "estimator_statistics": compact_statistics,
            "resource_estimates": outcome.resource_estimates,
        }
        executed_operations = (
            ["partial_fit", "transform"]
            if spec.id == "dimensionality_reduction.incremental_pca"
            else ["fit_transform"]
        )
        if progress is not None:
            progress(
                "persistence",
                90,
                "Validating and saving the fitted dimensionality reduction artifacts.",
            )
        artifact_result = _persist_dimensionality_reduction_artifacts(
            db,
            run=run,
            session=session,
            user_id=str(user_id),
            spec=spec,
            validated=validated,
            frame=frame,
            prepared=prepared,
            outcome=outcome,
            summary=summary,
            compact_statistics=compact_statistics,
            checkpoint=checkpoint,
        )
        checkpoint("dimensionality reduction deliverables")
        from app.services.targetless_report_service import register_dimensionality_reduction_deliverables

        deliverables = register_dimensionality_reduction_deliverables(
            db, run=run, session=session, configuration=validated, estimator_spec=spec,
            model_manifest=artifact_result["model_manifest"], prepared=prepared, outcome=outcome,
            resource_usage={**prepared.resource_usage, **outcome.resource_estimates},
            duration_seconds=duration_seconds, output_directory=_artifact_directory(str(session.id), str(run.id)),
        )
        db.commit()
        return {
            "operation_kind": "targetless",
            "task_type": "dimensionality_reduction",
            "estimator_id": spec.id,
            "estimator_name": spec.display_name,
            "input_row_count": prepared.input_row_count,
            "processed_row_count": outcome.fitted_row_count,
            "input_feature_count": outcome.raw_selected_feature_count,
            "output_feature_count": outcome.output_component_count,
            "output_scope": "fitted_rows",
            "supported_operations": sorted(
                set(artifact_result["model_manifest"]["training_operations"])
                | set(artifact_result["model_manifest"]["new_row_operations"])
            ),
            "executed_operations": executed_operations,
            "warnings": [
                *prepared.warnings,
                *outcome.warnings,
                *outcome.resource_warnings,
                *deliverables["warnings"],
            ],
            "output_summary": {
                "fit_transform": {
                    "shape": list(outcome.output_shape),
                    "dtype": outcome.output_dtype,
                    "feature_name_count": len(outcome.output_feature_names),
                    "feature_names_preview": list(outcome.output_feature_names[:50]),
                }
            },
            "dimensionality_reduction_summary": summary,
            "resource_usage": {
                **prepared.resource_usage,
                **outcome.resource_estimates,
                "fitted_output_bytes": int(outcome.transformed_values.nbytes),
                "dr_total_working_set_estimate_bytes": outcome.resource_estimates[
                    "dr_total_working_set_estimate_bytes"
                ],
            },
            "execution_metadata": {
                "started_at": started_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "duration_seconds": round(duration_seconds, 6),
                "execution_deadline_seconds": validated.resource_limits.max_execution_seconds,
                "source_row_scope": outcome.source_row_scope,
                "source_row_id_kind": outcome.source_row_id_kind,
                "source_row_mapping_sha256": outcome.source_row_mapping_sha256,
                "manifest_schema_version": 3,
                "report_artifact_id": deliverables["report_artifact_id"],
                "notebook_artifact_id": deliverables["notebook_artifact_id"],
                "model_artifact_sha256": artifact_result["model_artifact_sha256"],
                "result_artifact_sha256": artifact_result["result_artifact_sha256"],
                "source_row_mapping_artifact_sha256": artifact_result[
                    "source_row_mapping_artifact_sha256"
                ],
                "resource_estimate_semantics": "conservative_estimate_not_exact_peak_memory",
                "feature_selection": prepared.feature_selection_tracking,
            },
            "artifact_id": artifact_result["artifact_id"],
            "model_artifact_id": artifact_result["model_artifact_id"],
            "result_artifact_id": artifact_result["result_artifact_id"],
            "effective_parameters": dict(validated.estimator_parameters),
        }

    estimator = None if validated.task_type == "clustering" else _prepare_estimator(spec, validated.estimator_parameters)
    methods = set(model_catalog.supported_methods_for(spec, validated.estimator_parameters))
    fitted_outputs: dict[str, Any] = {}
    output_summary: dict[str, Any] = {}
    output_bytes = 0
    anomaly_output_bytes = 0
    cluster_centers_bytes = 0
    executed_operations: list[str] = []
    clustering_evaluation_result: dict[str, Any] | None = None
    clustering_fit_warnings: tuple[str, ...] = ()
    anomaly_outputs: dict[str, Any] | None = None
    anomaly_summary: dict[str, Any] | None = None
    anomaly_warnings: list[str] = []

    def keep_fitted_output(operation: str, output_value: Any) -> None:
        nonlocal output_bytes
        normalized, summary, size_bytes = _normalize_output(
            output_value, prepared.output_row_count
        )
        fitted_outputs[operation] = normalized
        output_summary[operation] = summary
        output_bytes += size_bytes

    if validated.task_type == "anomaly_detection":
        contract = model_catalog.anomaly_output_contract(
            spec, validated.estimator_parameters
        )
        novelty_mode = bool(contract["novelty"]) if contract["novelty"] is not None else None
        if spec.id == "anomaly_detection.local_outlier_factor" and novelty_mode:
            fit = getattr(estimator, "fit", None)
            if not callable(fit):
                raise TargetlessExecutionError("Local Outlier Factor does not implement fit.")
            if progress is not None:
                progress("fitting", 50, "Fitting Local Outlier Factor in novelty mode.")
            fit(prepared.matrix)
            executed_operations.append("fit")
            labels = raw_scores = normalized_scores = None
            anomaly_warnings.append(
                "LOF novelty mode does not score fitted training rows; use its declared new-row scoring operations for unseen records."
            )
        else:
            fit_predict = getattr(estimator, "fit_predict", None)
            if "fit_predict" not in methods or not callable(fit_predict):
                raise TargetlessExecutionError(
                    f"Estimator '{spec.id}' does not implement its declared fitted-row detection operation."
                )
            if progress is not None:
                progress("fitting", 50, "Fitting the selected anomaly detector.")
            labels = np.asarray(fit_predict(prepared.matrix)).reshape(-1)
            executed_operations.append("fit_predict")
            if len(labels) != prepared.output_row_count or not set(np.unique(labels)).issubset({-1, 1}):
                raise TargetlessExecutionError(
                    "The anomaly detector returned invalid or misaligned +1/-1 labels."
                )
            raw_score_method = str(contract["primary_raw_score_method"])
            if raw_score_method == "negative_outlier_factor_":
                raw_value = getattr(estimator, raw_score_method, None)
            else:
                score_method = getattr(estimator, raw_score_method, None)
                if not callable(score_method):
                    raise TargetlessExecutionError(
                        f"Estimator '{spec.id}' declares {raw_score_method} but does not implement it."
                    )
                checkpoint(raw_score_method)
                if progress is not None:
                    progress("scoring", 70, "Collecting aligned fitted-row anomaly scores.")
                raw_value = score_method(prepared.matrix)
                executed_operations.append(raw_score_method)
            raw_scores = np.asarray(raw_value, dtype=np.float64).reshape(-1)
            if len(raw_scores) != prepared.output_row_count or not np.isfinite(raw_scores).all():
                raise TargetlessExecutionError(
                    "The anomaly detector returned non-finite or misaligned fitted-row scores."
                )
            try:
                normalized_scores = orient_anomaly_scores(
                    raw_scores, contract["raw_score_direction"]
                )
            except ValueError as exc:
                raise TargetlessExecutionError(str(exc)) from exc
            anomaly_output_bytes = int(labels.nbytes + raw_scores.nbytes + normalized_scores.nbytes)

        raw_score_method = str(contract["primary_raw_score_method"])
        threshold = build_threshold_metadata(
            estimator,
            spec,
            validated.estimator_parameters,
            raw_score_method=raw_score_method,
        )
        anomaly_outputs = {
            "model_label": labels,
            "raw_score": raw_scores,
            "anomaly_score": normalized_scores,
            "raw_score_method": raw_score_method,
            "raw_score_direction": contract["raw_score_direction"],
            "threshold": threshold,
            "result_scope": "fitted_rows" if labels is not None else None,
            "novelty": novelty_mode,
        }
        anomaly_summary = summarize_anomaly_outputs(
            labels,
            raw_scores,
            normalized_scores,
            raw_score_method=raw_score_method,
            raw_score_direction=contract["raw_score_direction"],
            threshold=threshold,
            diagnostics=_anomaly_diagnostics(spec, estimator),
            processed_rows=prepared.output_row_count,
        )
        if validated.evaluation_target_column is not None:
            if validated.evaluation_anomaly_label_value is None:
                anomaly_warnings.append(
                    "External evaluation was skipped because the anomaly label value was not explicitly mapped."
                )
            else:
                evaluation = evaluate_external_anomaly_labels(
                    frame[validated.evaluation_target_column].to_numpy(),
                    labels,
                    normalized_scores,
                    anomaly_label_value=validated.evaluation_anomaly_label_value,
                )
                anomaly_summary["external_evaluation"] = evaluation
                if evaluation.get("warning"):
                    anomaly_warnings.append(str(evaluation["warning"]))
                anomaly_warnings.extend(str(item) for item in evaluation.get("warnings", []))
        anomaly_summary["warnings"] = [str(item)[:400] for item in anomaly_warnings[:20]]
        output_summary["anomaly_results"] = anomaly_summary
    elif validated.task_type == "clustering":
        if progress is not None:
            progress("fitting", 50, "Fitting the selected clustering estimator.")
        request = ClusteringFitInput(
            matrix=prepared.matrix,
            row_count=prepared.output_row_count,
            feature_count=prepared.output_feature_count,
            feature_names=prepared.output_feature_names,
            row_alignment=ClusteringRowAlignment(
                prepared.source_row_scope, prepared.source_row_id_kind, prepared.source_row_mapping
            ),
            configuration=ClusteringFitConfiguration(
                estimator_id=spec.id,
                estimator_parameters=validated.estimator_parameters,
                resource_limits=validated.resource_limits,
                max_metric_rows=_clustering_metric_row_limit(validated),
            ),
        )
        try:
            clustering_outcome = fit_clustering(request, prepare_estimator=_prepare_estimator, checkpoint=checkpoint)
        except ClusteringCoreError as exc:
            raise TargetlessExecutionError(str(exc)) from exc
        estimator = clustering_outcome.estimator
        keep_fitted_output("fit_predict", clustering_outcome.assignments)
        executed_operations.extend(clustering_outcome.executed_operations)
        clustering_evaluation_result = clustering_outcome.evaluation
        clustering_fit_warnings = clustering_outcome.fitting_warnings
        resource_estimates = clustering_outcome.resource_estimates
        for attribute in ("cluster_centers_", "subcluster_centers_"):
            centers = getattr(estimator, attribute, None)
            if centers is None:
                continue
            normalized_centers = np.asarray(centers)
            if normalized_centers.ndim != 2 or not np.isfinite(normalized_centers).all():
                continue
            cluster_centers_bytes += int(normalized_centers.nbytes)
    elif "fit_predict" in methods:
        fit_predict = getattr(estimator, "fit_predict", None)
        if not callable(fit_predict):
            raise TargetlessExecutionError(
                f"Estimator '{spec.id}' declares fit_predict but does not implement it."
            )
        if progress is not None:
            progress("fitting", 50, "Fitting the selected estimator.")
        output = fit_predict(prepared.matrix)
        keep_fitted_output("fit_predict", output)
        executed_operations.append("fit_predict")
    else:
        fit = getattr(estimator, "fit", None)
        if not callable(fit):
            raise TargetlessExecutionError(
                f"Estimator '{spec.id}' declares fit but does not implement it."
            )
        if progress is not None:
            progress("fitting", 50, "Fitting the selected estimator.")
        fit(prepared.matrix)
        executed_operations.append("fit")
        output_methods = {
            "clustering": ("predict",),
            "dimensionality_reduction": ("transform",),
        }.get(validated.task_type, ())
        for operation in output_methods:
            if operation not in methods:
                continue
            method = getattr(estimator, operation, None)
            if not callable(method):
                raise TargetlessExecutionError(
                    f"Estimator '{spec.id}' declares {operation} but does not implement it."
                )
            checkpoint(operation)
            if progress is not None:
                progress(operation, 70, f"Collecting fitted-row {operation} output.")
            keep_fitted_output(operation, method(prepared.matrix))
            executed_operations.append(operation)
    checkpoint("artifact serialization")

    output_scope = (
        "fitted_rows"
        if fitted_outputs or (anomaly_outputs is not None and anomaly_outputs["model_label"] is not None)
        else None
    )
    if fitted_outputs or anomaly_output_bytes:
        metric_working_set_bytes = (
            min(prepared.output_row_count, _clustering_metric_row_limit(validated)) ** 2 * 8
            if validated.task_type == "clustering"
            else 0
        )
        estimator_estimate_bytes = sum(
            int(value)
            for key, value in resource_estimates.items()
            if key.endswith("_estimate_bytes")
        )
        combined_bytes = (
            int(prepared.resource_usage["actual_working_set_estimate_bytes"])
            + output_bytes
            + anomaly_output_bytes
            + cluster_centers_bytes
            + metric_working_set_bytes
            + estimator_estimate_bytes
        )
        if combined_bytes > validated.resource_limits.max_memory_mb * 1024 * 1024:
            raise FeaturePreparationError(
                "Fitted-row outputs and prepared features exceed the targetless memory limit."
            )

    capabilities = model_catalog.operation_capabilities(spec, validated.estimator_parameters)
    clustering_summary = (
        _bounded_clustering_summary(clustering_evaluation_result)
        if clustering_evaluation_result is not None
        else None
    )
    model_manifest = build_model_manifest(
        spec,
        estimator,
        validated.task_type,
        estimator_parameters=validated.estimator_parameters,
    )
    persisted_result_scope = (
        output_scope
        if validated.task_type == "anomaly_detection"
        else "fitted_rows"
    )
    from app.services.targetless_report_service import source_row_mapping_sha256

    source_mapping_digest = source_row_mapping_sha256(prepared.source_row_mapping)
    directory = _artifact_directory(str(session.id), run_id)
    artifact_path = directory / "targetless_model.joblib"
    result_path = directory / "targetless_result.joblib"
    input_schema = {
        column: str(frame[column].dtype) for column in validated.feature_columns
    }
    targetless_metadata = {
        "operation_kind": "targetless",
        "task_type": validated.task_type,
        "estimator_id": spec.id,
        "input_columns": list(prepared.resolved_input_columns),
        "input_feature_schema": input_schema,
        "processed_feature_names": list(prepared.output_feature_names),
        "output_scope": persisted_result_scope,
        "output_operations": list(fitted_outputs),
        "source_row_scope": prepared.source_row_scope,
        "source_row_id_kind": prepared.source_row_id_kind,
        "source_row_count": (
            prepared.original_source_row_count
            if prepared.original_source_row_count is not None
            else len(frame)
        ),
        "source_row_mapping_sha256": source_mapping_digest,
        "output_summary": output_summary,
        "feature_selection": (
            validated.feature_selection.model_dump(mode="json")
            if validated.feature_selection is not None
            else None
        ),
        "feature_selection_tracking": prepared.feature_selection_tracking,
        "excluded_session_target_column": validated.excluded_session_target_column,
        "dropped_features": [dict(item) for item in prepared.dropped_features[:500]],
        "dropped_features_total_count": len(prepared.dropped_features),
        "dropped_features_truncated_count": max(
            0, len(prepared.dropped_features) - 500
        ),
        **(
            {
                "estimator_parameters": dict(validated.estimator_parameters),
                "anomaly_output_contract": model_manifest["anomaly_output_contract"],
                "anomaly_summary": anomaly_summary,
            }
            if anomaly_summary is not None
            else {}
        ),
        **({"clustering_summary": clustering_summary} if clustering_summary is not None else {}),
    }
    artifact_bundle = {
        "artifact_format_version": 1,
        "artifact_kind": "fitted_model",
        "pipeline": prepared.fitted_pipeline,
        "estimator": estimator,
        "task_type": validated.task_type,
        "input_columns": list(prepared.resolved_input_columns),
        "feature_schema": input_schema,
        "processed_feature_names": list(prepared.output_feature_names),
        "model_manifest": model_manifest,
        "targetless_metadata": targetless_metadata,
    }
    joblib.dump(artifact_bundle, artifact_path)
    sign_artifact(
        artifact_path, kind="targetless_artifact",
        metadata={
            "session_id": str(session.id), "run_id": str(run.id),
            "owner_id": str(session.user_id),
        },
    )
    checkpoint("artifact registration")
    artifact_sha256 = _sha256_file(artifact_path)
    checkpoint("artifact registration")
    public_targetless_metadata = {
        key: value
        for key, value in targetless_metadata.items()
        if key not in {"output_summary", "processed_feature_names"}
    }
    supported_operations = sorted(
        set(capabilities["training_operations"])
        | set(capabilities["new_row_operations"])
    )
    model_artifact = Artifact(
        session_id=str(session.id),
        artifact_type="targetless_model",
        file_path=str(artifact_path),
        meta={
            "run_id": str(run.id),
            "operation_kind": "targetless",
            "artifact_format_version": 1,
            "task_type": validated.task_type,
            "estimator_id": spec.id,
            "supported_operations": supported_operations,
            "output_semantics": capabilities["output_semantics"],
            "model_manifest": model_manifest,
            "targetless_metadata": public_targetless_metadata,
            "artifact_sha256": artifact_sha256,
        },
    )
    db.add(model_artifact)
    db.flush()
    # Always persist the bounded result envelope, even for fit-only estimators:
    # the source-row mapping belongs to this file and never to relational JSON.
    if validated.task_type == "clustering":
        from app.services.targetless_clustering_artifacts import clustering_result_bundle

        result_bundle = clustering_result_bundle(
            run_id=run.id, model_id=model_artifact.id, estimator_id=spec.id, manifest=model_manifest,
            assignments=fitted_outputs["fit_predict"], evaluation=clustering_evaluation_result,
            estimator=estimator, mapping=prepared.source_row_mapping, row_scope=prepared.source_row_scope,
            row_id_kind=prepared.source_row_id_kind,
        )
    else:
        result_bundle = {
            "artifact_format_version": 1,
            "artifact_kind": "fitted_dataset_results",
            "run_id": str(run.id),
            "model_artifact_id": str(model_artifact.id),
            "task_type": validated.task_type,
            "estimator_id": spec.id,
            "model_manifest": model_manifest,
            "output_scope": persisted_result_scope,
            "output_semantics": {
                operation: capabilities["output_semantics"].get(operation, "fitted_row_output")
                for operation in fitted_outputs
            },
            "fitted_row_outputs": fitted_outputs,
            **({"anomaly_outputs": anomaly_outputs} if anomaly_outputs is not None else {}),
            "source_row_mapping": list(prepared.source_row_mapping),
            "source_row_scope": prepared.source_row_scope,
            "source_row_id_kind": prepared.source_row_id_kind,
        }
    joblib.dump(result_bundle, result_path)
    sign_artifact(
        result_path, kind="targetless_artifact",
        metadata={
            "session_id": str(session.id), "run_id": str(run.id),
            "owner_id": str(session.user_id),
        },
    )
    checkpoint("artifact registration")
    result_sha256 = _sha256_file(result_path)
    checkpoint("artifact registration")
    result_metadata = {
        **public_targetless_metadata,
        "output_scope": persisted_result_scope,
        "output_summary": output_summary,
        **({"anomaly_summary": anomaly_summary} if anomaly_summary is not None else {}),
        **({"clustering_summary": clustering_summary} if clustering_summary is not None else {}),
        "effective_parameters": dict(validated.estimator_parameters),
    }
    result_artifact = Artifact(
        session_id=str(session.id),
        artifact_type="targetless_result",
        file_path=str(result_path),
        meta={
            "run_id": str(run.id),
            "operation_kind": "targetless",
            "artifact_format_version": 1,
            "task_type": validated.task_type,
            "estimator_id": spec.id,
            "model_artifact_id": str(model_artifact.id),
            "supported_operations": list(fitted_outputs),
            "output_semantics": result_bundle["output_semantics"],
            "model_manifest": model_manifest,
            "targetless_metadata": result_metadata,
            "artifact_sha256": result_sha256,
        },
    )
    db.add(result_artifact)
    db.flush()
    model_metadata = dict(model_artifact.meta or {})
    model_metadata["result_artifact_id"] = str(result_artifact.id)
    model_artifact.meta = model_metadata

    deliverable_result: dict[str, Any] = {"warnings": []}
    if validated.task_type == "clustering" and clustering_evaluation_result is not None:
        from app.services.targetless_report_service import register_clustering_deliverables

        deliverable_result = register_clustering_deliverables(
            db,
            run_id=str(run.id),
            session_id=str(session.id),
            user_id=str(user_id),
            configuration=validated,
            estimator_spec=spec,
            estimator=estimator,
            model_manifest=model_manifest,
            frame=frame,
            prepared=prepared,
            clustering_evaluation=clustering_evaluation_result,
            clustering_summary=clustering_summary or {},
            resource_usage={
                **prepared.resource_usage,
                **resource_estimates,
                "fitted_output_bytes": output_bytes,
                "cluster_centers_bytes": cluster_centers_bytes,
            },
            duration_seconds=max(0.0, monotonic() - started_clock),
            output_directory=directory,
            source_mapping_digest=source_mapping_digest,
        )
    elif validated.task_type == "anomaly_detection" and anomaly_summary is not None:
        from app.services.targetless_report_service import register_anomaly_deliverables

        deliverable_result = register_anomaly_deliverables(
            db,
            run_id=str(run.id),
            session_id=str(session.id),
            user_id=str(user_id),
            configuration=validated,
            estimator_spec=spec,
            estimator=estimator,
            model_manifest=model_manifest,
            frame=frame,
            prepared=prepared,
            anomaly_summary=anomaly_summary,
            resource_usage={
                **prepared.resource_usage,
                **resource_estimates,
                "fitted_output_bytes": output_bytes + anomaly_output_bytes,
            },
            duration_seconds=max(0.0, monotonic() - started_clock),
            output_directory=directory,
            source_mapping_digest=source_mapping_digest,
        )
    db.commit()
    completed_at = utcnow()
    duration_seconds = max(0.0, monotonic() - started_clock)
    result = {
        "operation_kind": "targetless",
        "task_type": validated.task_type,
        "estimator_id": spec.id,
        "estimator_name": spec.display_name,
        "input_row_count": prepared.input_row_count,
        "processed_row_count": prepared.output_row_count,
        "input_feature_count": prepared.input_feature_count,
        "output_feature_count": prepared.output_feature_count,
        "output_scope": output_scope,
        "supported_operations": supported_operations,
        "executed_operations": executed_operations,
        "warnings": [
            *prepared.warnings,
            *anomaly_warnings,
            *clustering_fit_warnings,
            *(
                clustering_evaluation_result["warnings"]
                if clustering_evaluation_result is not None
                else []
            ),
            *deliverable_result.get("warnings", []),
        ],
        "output_summary": output_summary,
        "resource_usage": {
            **prepared.resource_usage,
            **resource_estimates,
            "fitted_output_bytes": output_bytes + anomaly_output_bytes,
            "cluster_centers_bytes": cluster_centers_bytes,
            "retained_anomaly_output_bytes": anomaly_output_bytes,
            "metric_working_set_estimate_bytes": (
                min(prepared.output_row_count, _clustering_metric_row_limit(validated)) ** 2 * 8
                if validated.task_type == "clustering"
                else 0
            ),
            "actual_execution_working_set_bytes": (
                int(prepared.resource_usage["actual_working_set_estimate_bytes"])
                + output_bytes
                + anomaly_output_bytes
                + cluster_centers_bytes
                + sum(
                    int(value)
                    for key, value in resource_estimates.items()
                    if key.endswith("_estimate_bytes")
                )
                + (
                    min(
                        prepared.output_row_count,
                        _clustering_metric_row_limit(validated),
                    ) ** 2 * 8
                    if validated.task_type == "clustering"
                    else 0
                )
            ),
        },
        "execution_metadata": {
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round(duration_seconds, 6),
            "execution_deadline_seconds": validated.resource_limits.max_execution_seconds,
            "source_row_scope": prepared.source_row_scope,
            "source_row_id_kind": prepared.source_row_id_kind,
            # Keep the original summary key aligned with artifact_id (the
            # canonical fitted-model artifact); new clients can verify each
            # physical artifact independently through the explicit keys.
            "artifact_sha256": artifact_sha256,
            "model_artifact_sha256": artifact_sha256,
            "result_artifact_sha256": result_sha256,
            "feature_selection": prepared.feature_selection_tracking,
            "report_artifact_id": deliverable_result.get("report_artifact_id"),
            "notebook_artifact_id": deliverable_result.get("notebook_artifact_id"),
        },
        "artifact_id": str(model_artifact.id),
        "model_artifact_id": str(model_artifact.id),
        "result_artifact_id": str(result_artifact.id),
        **({"anomaly_summary": anomaly_summary} if anomaly_summary is not None else {}),
        **({"clustering_summary": clustering_summary} if clustering_summary is not None else {}),
        "effective_parameters": dict(validated.estimator_parameters),
    }
    if progress is not None:
        progress("persistence", 90, "Saving the fitted model and result artifacts.")
    checkpoint("result finalization")
    return result
