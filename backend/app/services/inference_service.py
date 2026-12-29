from __future__ import annotations

import contextlib
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.artifact_signing import read_verified_artifact_bytes
from app.core.artifact_manifest import (
    ArtifactManifestError,
    dependency_version_mismatches,
    dependency_version_snapshot,
    validate_model_manifest,
)
from app.core.model_catalog import (
    get_estimator_spec,
    get_estimator_spec_for_instance,
    operation_capabilities,
)
from app.core.memory import DenseConversionLimitError
from app.core.model_feature_schema import (
    has_date_like_metadata,
    unpack_stored_feature_schema,
)
from app.core.preprocessing import IntelligentPreprocessor
from app.db.crud import get_model_version
from app.schemas.predict import (
    LocalExplanationContribution,
    LocalPredictionExplanationResponse,
    PredictResponse,
)

logger = logging.getLogger(__name__)


class InvalidPredictionInput(ValueError):
    """Raised when prediction records do not match the model input schema."""


class ModelArtifactUnavailable(RuntimeError):
    """Raised when the owned model bundle cannot be resolved or loaded."""


class ModelArtifactCompatibilityError(RuntimeError):
    """Raised when an artifact format or its persisted identity is unsupported."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "artifact_compatibility_error",
        diagnostics: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.detail = {"code": code, "message": message}
        if diagnostics:
            self.detail["diagnostics"] = diagnostics


class InferenceBusyError(RuntimeError):
    """Inference concurrency budget exhausted; caller should retry."""


class UnsupportedModelOperation(ModelArtifactCompatibilityError):
    """Raised when an artifact cannot perform ordinary prediction on new rows."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="unsupported_model_operation")


_NUMERIC_DTYPE = re.compile(
    r"^(?:u?int(?:8|16|32|64|128)?|float(?:16|32|64|128)?|"
    r"uint|int|float|double|decimal|number|long|short)$",
    re.IGNORECASE,
)
_MAX_LOCAL_EXPLANATION_FEATURES = 50
_LOCAL_EXPLANATION_BATCH_SIZE = 8
_LOCAL_EXPLANATION_RUNTIME_SECONDS = 5.0


def is_numeric_feature_dtype(dtype: str) -> bool:
    return bool(_NUMERIC_DTYPE.fullmatch(dtype))


MAX_PREDICTION_FEATURES = 200


def _validate_records(model_version, records: list[dict]) -> None:
    """M8: same schema/cap validation for single, batch JSON, and CSV.

    Previously only the single-record and CSV paths enforced the
    200-feature cap and per-value schema checks; batch JSON skipped
    both, so wrong types/extra columns reached the pipeline.
    """
    schema, feature_metadata = unpack_stored_feature_schema(model_version.schema_json)
    if not isinstance(schema, dict) or not schema or not all(
        isinstance(name, str) and isinstance(dtype, str)
        for name, dtype in schema.items()
    ) or len(schema) > MAX_PREDICTION_FEATURES:
        raise InvalidPredictionInput("The model input schema is unavailable or unsupported.")
    if not records or not all(isinstance(r, dict) for r in records):
        raise InvalidPredictionInput("Prediction records must be objects.")
    for record in records:
        _validate_record_values(schema, feature_metadata, record)


def _validate_record_values(schema, feature_metadata, record: dict) -> None:
    expected = set(schema)
    provided = set(record)
    if expected - provided:
        raise InvalidPredictionInput("All model input features are required.")
    if provided - expected:
        raise InvalidPredictionInput("Unexpected model input features were provided.")

    for name, dtype in schema.items():
        kind = dtype.casefold()
        value = record[name]
        if value is None:
            # The fitted preprocessing step may impute explicit missing values.
            # If an older/custom pipeline cannot, its safe validation error is
            # returned by the normal inference path.
            continue
        if _NUMERIC_DTYPE.fullmatch(kind):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidPredictionInput("Numeric features must be entered as numbers.")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite or (isinstance(value, int) and abs(value) > 2**53):
                raise InvalidPredictionInput("Numeric features must be finite.")
            if (
                kind.startswith(("int", "uint", "long", "short"))
                and not float(value).is_integer()
            ):
                raise InvalidPredictionInput("Whole-number features require integer values.")
        elif kind in {"bool", "boolean"}:
            if not isinstance(value, bool):
                raise InvalidPredictionInput("Boolean features must be true or false.")
        elif (
            kind in {"object", "category", "string", "str"}
            or kind.startswith("datetime64[")
            or kind.startswith("string[")
        ):
            if not isinstance(value, str) or not value.strip():
                raise InvalidPredictionInput("Text and date features require a non-empty value.")
            if len(value) > 4096:
                raise InvalidPredictionInput("Text features must be 4096 characters or fewer.")
            if kind.startswith("datetime64[") or has_date_like_metadata(
                feature_metadata, name
            ):
                try:
                    parsed_date = pd.to_datetime(
                        value, errors="coerce", format="mixed", utc=True
                    )
                except (TypeError, ValueError, OverflowError):
                    parsed_date = pd.NaT
                if pd.isna(parsed_date):
                    raise InvalidPredictionInput("Date features require a valid date or timestamp.")
        else:
            raise InvalidPredictionInput("The model input schema contains an unsupported feature type.")


def validate_prediction_record(model_version, record: dict) -> None:
    """Validate one already-parsed input record against a registered model schema."""
    _validate_records(model_version, [record])


def _validate_single_record(model_version, records: list[dict]) -> None:
    if len(records) != 1:
        raise InvalidPredictionInput("Exactly one prediction record is required.")
    _validate_records(model_version, records)


def _prediction_confidences(predictions, probabilities, model) -> list[float] | None:
    """Return confidence for each predicted class only with validated class alignment."""
    classes = getattr(model, "classes_", None)
    if classes is None or probabilities is None:
        return None
    try:
        class_values = np.asarray(classes)
        probability_values = np.asarray(probabilities, dtype=float)
        prediction_values = np.asarray(predictions)
        if (
            probability_values.ndim != 2
            or probability_values.shape[0] != len(prediction_values)
            or probability_values.shape[1] != len(class_values)
            or not np.isfinite(probability_values).all()
            or (probability_values < 0).any()
            or (probability_values > 1).any()
            or not np.allclose(probability_values.sum(axis=1), 1.0, atol=1e-3)
        ):
            return None
        confidence_values: list[float] = []
        for prediction, row in zip(prediction_values, probability_values, strict=True):
            matches = np.flatnonzero(class_values == prediction)
            if len(matches) != 1:
                return None
            confidence_values.append(float(row[int(matches[0])]))
        return confidence_values
    except (TypeError, ValueError, OverflowError):
        return None


def _model_supports_probability(model) -> bool:
    """Respect catalog capability over a conditional estimator method stub."""
    spec = get_estimator_spec_for_instance(model)
    if spec is not None:
        return spec.supports_probability
    return callable(getattr(model, "predict_proba", None))


def _terminal_estimator(pipeline):
    named_steps = getattr(pipeline, "named_steps", None)
    if isinstance(named_steps, dict) and named_steps:
        return named_steps.get("model", next(reversed(named_steps.values())))
    return pipeline


def _registered_task_type(model_version) -> str | None:
    experiment = getattr(model_version, "experiment", None)
    config = getattr(experiment, "config_json", None)
    task_type = config.get("task_type") if isinstance(config, dict) else None
    return task_type if isinstance(task_type, str) else None


def _preflight_artifact_compatibility(model_version) -> dict | None:
    """Validate persisted manifest and dependencies before deserializing a model."""
    metrics = getattr(model_version, "metrics_json", None)
    metadata = metrics.get("artifact_metadata") if isinstance(metrics, dict) else None
    if not isinstance(metadata, dict):
        return None

    raw_format = metadata.get("artifact_format_version")
    if raw_format is not None and (
        not isinstance(raw_format, int)
        or isinstance(raw_format, bool)
        or raw_format != 1
    ):
        raise ModelArtifactCompatibilityError(
            "This model artifact format is not supported by this application version.",
            code="unsupported_artifact_format",
        )

    if "model_manifest" not in metadata:
        return None
    if raw_format != 1 or isinstance(raw_format, bool):
        raise ModelArtifactCompatibilityError(
            "The registered model manifest is missing a supported artifact format version.",
            code="invalid_artifact_manifest",
        )
    try:
        manifest = validate_model_manifest(metadata["model_manifest"])
    except ArtifactManifestError as exc:
        raise ModelArtifactCompatibilityError(
            "The registered model manifest is malformed or unsupported.",
            code="invalid_artifact_manifest",
        ) from exc

    registered_task = _registered_task_type(model_version)
    if registered_task is not None and registered_task != manifest["task_type"]:
        raise ModelArtifactCompatibilityError(
            "The registered task does not match the model manifest.",
            code="invalid_artifact_manifest",
        )
    registered_name = getattr(model_version, "model_name", None)
    if isinstance(registered_name, str):
        try:
            registered_spec = get_estimator_spec(
                registered_name, task_type=manifest["task_type"]
            )
        except ValueError as exc:
            raise ModelArtifactCompatibilityError(
                "The registered model name does not match the model manifest.",
                code="invalid_artifact_manifest",
            ) from exc
        if registered_spec.id != manifest["estimator_id"]:
            raise ModelArtifactCompatibilityError(
                "The registered model name does not match the model manifest.",
                code="invalid_artifact_manifest",
            )

    mismatches = dependency_version_mismatches(
        manifest["dependency_versions"], dependency_version_snapshot()
    )
    if mismatches:
        raise ModelArtifactCompatibilityError(
            "The model artifact requires exact Python, scikit-learn, NumPy, SciPy, and joblib versions. "
            "Use the recorded training environment or retrain the model in the current environment.",
            code="dependency_mismatch",
            diagnostics={
                "policy": "exact_versions",
                "mismatches": mismatches,
            },
        )
    return manifest


def _supervised_task_type(
    pipeline,
    declared_task: str | None,
    model_version,
) -> tuple[str | None, object | None]:
    """Resolve only task evidence supported by metadata, tags, or known classes."""
    estimator = _terminal_estimator(pipeline)
    spec = get_estimator_spec_for_instance(estimator)
    model_name = getattr(model_version, "model_name", None)
    if spec is not None and isinstance(model_name, str):
        try:
            name_spec = get_estimator_spec(model_name, task_type=spec.task_type)
        except ValueError:
            # Historical labels that are not catalog aliases do not override
            # the concrete estimator class stored in the artifact.
            name_spec = None
        if name_spec is not None and name_spec.id != spec.id:
            raise ModelArtifactCompatibilityError(
                "The registered model name does not match the fitted estimator."
            )
    if spec is None:
        if isinstance(model_name, str):
            try:
                name_spec = get_estimator_spec(model_name, task_type=declared_task)
            except ValueError:
                name_spec = None
            if name_spec is not None:
                if type(estimator).__name__ != name_spec.estimator_class:
                    raise ModelArtifactCompatibilityError(
                        "The registered model name does not match the fitted estimator."
                    )
                spec = name_spec
    if spec is not None:
        if declared_task is not None and declared_task != spec.task_type:
            raise ModelArtifactCompatibilityError(
                "The artifact task does not match its registered estimator."
            )
        return spec.task_type, spec

    inferred_task = None
    try:
        if is_classifier(estimator):
            inferred_task = "classification"
        elif is_regressor(estimator):
            inferred_task = "regression"
    except Exception:
        inferred_task = None
    if inferred_task is None and (
        getattr(estimator, "classes_", None) is not None
        and callable(getattr(pipeline, "predict_proba", None))
    ):
        # Class order plus a callable probability method is direct evidence for
        # the legacy classification response contract, without inventing an ID.
        inferred_task = "classification"
    if inferred_task is not None:
        if declared_task is not None and declared_task != inferred_task:
            raise ModelArtifactCompatibilityError(
                "The artifact task does not match the fitted estimator."
            )
        return inferred_task, None

    if declared_task is not None:
        # Preserve explicit task evidence so unsupported task types get a
        # deliberate operation error instead of being misreported as unknown.
        return declared_task, None

    return None, None


def _resolve_artifact_manifest(
    pipeline,
    model_version,
    *,
    declared_task: str | None,
    raw_manifest: object,
) -> tuple[dict | None, object | None, str | None]:
    estimator = _terminal_estimator(pipeline)
    registered_task = _registered_task_type(model_version)
    if (
        declared_task is not None
        and registered_task is not None
        and declared_task != registered_task
    ):
        raise ModelArtifactCompatibilityError(
            "The artifact task does not match its registered task."
        )
    if declared_task is not None and not isinstance(declared_task, str):
        raise ModelArtifactCompatibilityError("The artifact task metadata is invalid.")
    if raw_manifest is not None:
        try:
            manifest = validate_model_manifest(raw_manifest)
        except ArtifactManifestError as exc:
            raise ModelArtifactCompatibilityError(
                "The model artifact manifest is malformed or unsupported.",
                code="invalid_artifact_manifest",
            ) from exc
        if declared_task is not None and manifest["task_type"] != declared_task:
            raise ModelArtifactCompatibilityError(
                "The artifact task does not match its manifest."
            )
        if registered_task is not None and manifest["task_type"] != registered_task:
            raise ModelArtifactCompatibilityError(
                "The artifact manifest does not match its registered task."
            )
        registered_name = getattr(model_version, "model_name", None)
        if isinstance(registered_name, str):
            try:
                registered_spec = get_estimator_spec(
                    registered_name, task_type=manifest["task_type"]
                )
            except ValueError as exc:
                raise ModelArtifactCompatibilityError(
                    "The registered model name does not match the artifact manifest."
                ) from exc
            if registered_spec.id != manifest["estimator_id"]:
                raise ModelArtifactCompatibilityError(
                    "The registered model name does not match the artifact manifest."
                )
        if (
            type(estimator).__name__ != manifest["estimator"]["class"]
            or type(estimator).__module__ != manifest["estimator"]["module"]
        ):
            raise ModelArtifactCompatibilityError(
                "The fitted estimator does not match the artifact manifest."
            )
        metrics = getattr(model_version, "metrics_json", None)
        metadata = metrics.get("artifact_metadata") if isinstance(metrics, dict) else None
        if isinstance(metadata, dict) and "model_manifest" in metadata:
            try:
                registered_manifest = validate_model_manifest(metadata["model_manifest"])
            except ArtifactManifestError as exc:
                raise ModelArtifactCompatibilityError(
                "The registered model manifest is malformed or unsupported.",
                code="invalid_artifact_manifest",
                ) from exc
            if registered_manifest != manifest:
                raise ModelArtifactCompatibilityError(
                    "The registered model manifest does not match the model artifact."
                )
            registered_format = metadata.get("artifact_format_version")
            if registered_format != 1 or isinstance(registered_format, bool):
                raise ModelArtifactCompatibilityError(
                    "The registered artifact format does not match the model artifact."
                )
        task_type, spec = _supervised_task_type(pipeline, manifest["task_type"], model_version)
        return manifest, spec, task_type

    metrics = getattr(model_version, "metrics_json", None)
    metadata = metrics.get("artifact_metadata") if isinstance(metrics, dict) else None
    if isinstance(metadata, dict) and "model_manifest" in metadata:
        raise ModelArtifactCompatibilityError(
            "The registered model manifest is missing from the model artifact.",
            code="invalid_artifact_manifest",
        )
    registered_task = declared_task or _registered_task_type(model_version)
    task_type, spec = _supervised_task_type(pipeline, registered_task, model_version)
    return None, spec, task_type


def _prediction_class_labels(model, target_encoder, probabilities) -> list | None:
    """Return labels in the exact class order used by predict_proba columns."""
    classes = getattr(model, "classes_", None)
    if classes is None or probabilities is None:
        return None
    try:
        class_values = np.asarray(classes)
        probability_values = np.asarray(probabilities, dtype=float)
        if (
            class_values.ndim != 1
            or probability_values.ndim != 2
            or probability_values.shape[1] != len(class_values)
        ):
            return None
        label_values = (
            target_encoder.inverse_transform(class_values)
            if target_encoder is not None
            else class_values
        )
        labels: list = []
        for raw_value in label_values:
            value = raw_value.item() if isinstance(raw_value, np.generic) else raw_value
            if isinstance(value, bool) or isinstance(value, (str, int)):
                labels.append(value)
            elif isinstance(value, float) and math.isfinite(value):
                labels.append(value)
            else:
                return None
        if len({(type(value), value) for value in labels}) != len(labels):
            return None
        return labels
    except (TypeError, ValueError, OverflowError):
        return None


def _validated_artifact_path(artifact_uri: str) -> Path:
    """Resolve a model artifact and require it to be a regular file in storage."""
    try:
        storage_root = Path(settings.STORAGE_DIR).resolve(strict=True)
        artifact_path = Path(artifact_uri).resolve(strict=True)
        artifact_path.relative_to(storage_root)
        if not artifact_path.is_file():
            raise ValueError("Model artifact is not a regular file.")
        return artifact_path
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("Rejected unavailable or unsafe model artifact path", exc_info=True)
        raise RuntimeError("Model artifact is unavailable.") from exc


_artifact_cache: OrderedDict[tuple[str, str, int], object] = OrderedDict()
_artifact_cache_lock = threading.Lock()
_artifact_cache_bytes = 0
# BE-16: global bound on concurrent artifact loads in the API
# process. Each load holds the verified bytes plus the deserialized
# pipeline in RAM; without this, N concurrent predictions on large
# models multiply that by N. Cache hits still verify (and thus
# read) the bytes, so they take the semaphore too.
_load_semaphore = threading.BoundedSemaphore(
    max(1, int(settings.INFERENCE_MAX_CONCURRENT_LOADS))
)

# Fresh-review L4: artifact *loads* were bounded above, but the
# prediction compute itself was not -- N concurrent batch requests
# on a cached model each ran a full pipeline predict (up to 10k
# records) in parallel, so one user could saturate every API
# thread/CPU. Inference now takes a global slot plus a per-user
# slot, with a bounded wait: excess callers get InferenceBusyError
# (HTTP 429) instead of queueing unboundedly in the threadpool.
INFERENCE_GLOBAL_LIMIT = min(
    8, max(2, 2 * int(settings.INFERENCE_MAX_CONCURRENT_LOADS))
)
INFERENCE_PER_USER_LIMIT = 2
INFERENCE_SLOT_WAIT_SECONDS = 10.0
_global_inference_semaphore = threading.BoundedSemaphore(INFERENCE_GLOBAL_LIMIT)
_per_user_inference_lock = threading.Lock()
# user_id -> [semaphore, refcount]; refcounted so the map cannot
# grow with every user who ever predicted.
_per_user_inference_semaphores: dict[str, list] = {}


@contextlib.contextmanager
def _inference_slot(user_id: str | None, *, timeout: float | None = None):
    wait = INFERENCE_SLOT_WAIT_SECONDS if timeout is None else timeout
    deadline = time.monotonic() + max(0.0, wait)
    user_key = str(user_id) if user_id else None
    user_semaphore = None
    if user_key is not None:
        with _per_user_inference_lock:
            entry = _per_user_inference_semaphores.get(user_key)
            if entry is None:
                entry = [
                    threading.BoundedSemaphore(INFERENCE_PER_USER_LIMIT), 0,
                ]
                _per_user_inference_semaphores[user_key] = entry
            entry[1] += 1
            user_semaphore = entry[0]
    acquired_user = False
    acquired_global = False
    try:
        if user_semaphore is not None:
            acquired_user = user_semaphore.acquire(
                timeout=max(0.0, deadline - time.monotonic())
            )
            if not acquired_user:
                raise InferenceBusyError(
                    "Too many concurrent predictions for this account."
                )
        acquired_global = _global_inference_semaphore.acquire(
            timeout=max(0.0, deadline - time.monotonic())
        )
        if not acquired_global:
            raise InferenceBusyError(
                "Prediction capacity is busy; retry shortly."
            )
        yield
    finally:
        if acquired_global:
            _global_inference_semaphore.release()
        if acquired_user and user_semaphore is not None:
            user_semaphore.release()
        if user_key is not None:
            with _per_user_inference_lock:
                entry = _per_user_inference_semaphores.get(user_key)
                if entry is not None:
                    entry[1] -= 1
                    if entry[1] <= 0:
                        _per_user_inference_semaphores.pop(user_key, None)


def _load_artifact_cached(artifact_path: Path):
    """Verify signature/size, then reuse the deserialized artifact.

    The cache key includes mtime and size, so a replaced artifact is
    reloaded; eviction is LRU bounded by INFERENCE_MODEL_CACHE_ENTRIES
    (0 disables caching). Verification runs on every call (CR2-10).
    """
    with _load_semaphore:
        return _load_artifact_bounded(artifact_path)


def _load_artifact_bounded(artifact_path: Path):
    # Single-open verified bytes (L-04): the deserialized bytes are
    # exactly the bytes whose signature was checked. BE-16: the API
    # inference cap is far below the 2 GiB storage artifact ceiling.
    import hashlib
    import io

    data = read_verified_artifact_bytes(
        artifact_path, kind="supervised_model",
        max_bytes=int(settings.INFERENCE_MAX_ARTIFACT_MB) * 1024 * 1024,
    )
    capacity = int(settings.INFERENCE_MODEL_CACHE_ENTRIES)
    if capacity <= 0:
        return joblib.load(io.BytesIO(data))
    key = (str(artifact_path), hashlib.sha256(data).hexdigest(), len(data))
    with _artifact_cache_lock:
        cached = _artifact_cache.get(key)
        if cached is not None:
            _artifact_cache.move_to_end(key)
            return cached
    artifact = joblib.load(io.BytesIO(data))
    # Byte ceiling in addition to the entry ceiling (P-04): one
    # artifact can be hundreds of MB, so entries alone do not bound
    # API-process memory. An artifact larger than the whole budget
    # is served uncached rather than evicting everything else.
    global _artifact_cache_bytes
    max_bytes = int(settings.INFERENCE_MODEL_CACHE_MAX_MB) * 1024 * 1024
    if max_bytes > 0 and len(data) > max_bytes:
        return artifact
    with _artifact_cache_lock:
        if not _artifact_cache:
            _artifact_cache_bytes = 0
        previous = _artifact_cache.pop(key, None)
        if previous is not None:
            _artifact_cache_bytes -= key[2]
        _artifact_cache[key] = artifact
        _artifact_cache_bytes += len(data)
        _artifact_cache.move_to_end(key)
        while len(_artifact_cache) > capacity or (
            max_bytes > 0 and _artifact_cache_bytes > max_bytes
        ):
            evicted_key, _evicted = _artifact_cache.popitem(last=False)
            _artifact_cache_bytes -= evicted_key[2]
    return artifact


def run_inference(
    db: DBSession,
    model_version_id: str,
    records: list[dict],
    *,
    strict_schema: bool = False,
    user_id: str | None = None,
) -> PredictResponse:
    """Load the fitted pipeline and predict on new records (L4-bounded)."""
    with _inference_slot(user_id):
        return _run_inference_impl(
            db, model_version_id, records, strict_schema=strict_schema
        )


def _run_inference_impl(
    db: DBSession,
    model_version_id: str,
    records: list[dict],
    *,
    strict_schema: bool = False,
) -> PredictResponse:
    model_version = get_model_version(db, model_version_id)
    if not model_version:
        raise LookupError("Model version not found.")

    # A persisted manifest snapshot is available without opening the pickle.
    # Verify its exact environment policy before any joblib deserialization.
    preflight_manifest = _preflight_artifact_compatibility(model_version)

    # M8: batch JSON gets the same validation as single/CSV.
    if strict_schema:
        _validate_single_record(model_version, records)
    else:
        _validate_records(model_version, records)

    # Resolve and validate the path (including symlinks) before loading.
    try:
        artifact_path = _validated_artifact_path(model_version.artifact_uri)
    except Exception as exc:
        logger.warning("Could not resolve artifact for model version %s", model_version_id)
        raise ModelArtifactUnavailable("Model artifact could not be loaded.") from exc
    try:
        artifact = _load_artifact_cached(artifact_path)
    except Exception as exc:
        logger.exception("Failed to load artifact for model version %s", model_version_id)
        raise ModelArtifactUnavailable("Model artifact could not be loaded.") from exc

    target_encoder = None
    raw_manifest = None
    declared_task = None
    if isinstance(artifact, dict) and "artifact_format_version" in artifact:
        artifact_format_version = artifact.get("artifact_format_version")
        if (
            not isinstance(artifact_format_version, int)
            or isinstance(artifact_format_version, bool)
            or artifact_format_version != 1
        ):
            raise ModelArtifactCompatibilityError(
                "This model artifact format is not supported by this application version.",
                code="unsupported_artifact_format",
            )
        pipeline = artifact.get("pipeline")
        target_encoder = artifact.get("target_encoder")
        declared_task = artifact.get("task_type")
        raw_manifest = artifact.get("model_manifest")
        input_columns = artifact.get("input_columns")
        if not isinstance(input_columns, (list, tuple)) or not all(
            isinstance(column, str) for column in input_columns
        ):
            raise ModelArtifactCompatibilityError("The model artifact input schema is invalid.")
        expected_cols = list(input_columns)
        if len(expected_cols) > MAX_PREDICTION_FEATURES:
            raise InvalidPredictionInput(
                "The model input schema is unavailable or unsupported.")
    else:
        # Legacy registry artifacts contain the fitted pipeline directly.
        pipeline = artifact
        stored_features, _ = unpack_stored_feature_schema(model_version.schema_json)
        if not isinstance(stored_features, dict):
            raise InvalidPredictionInput("The stored model input schema is invalid.")
        expected_cols = list(stored_features.keys())

    if pipeline is None:
        raise ModelArtifactCompatibilityError("The model artifact does not contain a fitted pipeline.")

    if raw_manifest is not None and preflight_manifest is None:
        raise ModelArtifactCompatibilityError(
            "This artifact contains a manifest but its Registry compatibility snapshot is missing. "
            "Restore the Registry manifest metadata or retrain the model.",
            code="invalid_artifact_manifest",
        )

    manifest, spec, task_type = _resolve_artifact_manifest(
        pipeline,
        model_version,
        declared_task=declared_task,
        raw_manifest=raw_manifest,
    )

    if strict_schema and (
        len(set(expected_cols)) != len(expected_cols)
        or set(expected_cols)
        != set(unpack_stored_feature_schema(model_version.schema_json)[0])
    ):
        raise InvalidPredictionInput("The stored model schema does not match its bundle.")

    try:
        available_cols = set()
        for record in records:
            if not isinstance(record, dict):
                raise TypeError("Each prediction record must be an object.")
            available_cols.update(record.keys())
    except (TypeError, ValueError) as exc:
        raise InvalidPredictionInput("Prediction records are invalid.") from exc

    missing_cols = [c for c in expected_cols if c not in available_cols]
    if missing_cols:
        raise InvalidPredictionInput(
            f"Missing required columns for prediction: {missing_cols}"
        )
    # A batch record missing a column must not be silently NaN-filled
    # just because another record supplied it (CR2-10); this matches
    # the strict and CSV paths.
    for index, record in enumerate(records):
        record_missing = [c for c in expected_cols if c not in record]
        if record_missing:
            raise InvalidPredictionInput(
                f"Prediction record {index} is missing required "
                f"columns: {record_missing}"
            )

    if task_type is None:
        raise ModelArtifactCompatibilityError(
            "Legacy artifact compatibility could not be verified because its task and estimator "
            "cannot be identified. Restore its task and model name metadata for a supported "
            "catalog estimator, or retrain using a supported model. The stored artifact was not changed.",
            code="legacy_artifact_unverified",
        )
    if task_type not in {"classification", "regression"}:
        raise UnsupportedModelOperation(
            f"This artifact records task '{task_type}', which does not support the supervised "
            "new-row prediction endpoint. Select a classification or regression model."
        )

    pipeline_predict = getattr(pipeline, "predict", None)
    manifest_predict = (
        "predict" in manifest["new_row_operations"] if manifest is not None
        else (
            "predict" in operation_capabilities(spec)["new_row_operations"]
            if spec is not None
            else callable(pipeline_predict)
        )
    )
    if not manifest_predict or not callable(pipeline_predict):
        raise UnsupportedModelOperation(
            "This artifact has no callable new-row predict operation. Select a compatible "
            "supervised model or retrain with one of the supported catalog estimators."
        )

    batch_size = int(settings.PREDICTION_BATCH_SIZE)
    batch_count = math.ceil(len(records) / batch_size) if records else 0
    logger.info(
        "Processing %d prediction rows in %d batches (batch size %d)",
        len(records),
        batch_count,
        batch_size,
    )
    predictions: list = []
    probabilities: list[list[float]] | None = None
    confidences: list[float] | None = []
    model = getattr(pipeline, "named_steps", {}).get("model")
    has_probabilities = _model_supports_probability(model)
    if has_probabilities:
        probabilities = []
    else:
        confidences = None

    try:
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            batch = pd.DataFrame(batch_records).reindex(columns=expected_cols)
            preds, probs = _predict_batch(pipeline, batch, model)
            if confidences is not None:
                batch_confidences = _prediction_confidences(preds, probs, model)
                if batch_confidences is None:
                    confidences = None
                else:
                    confidences.extend(batch_confidences)
            if target_encoder is not None:
                try:
                    preds = target_encoder.inverse_transform(np.asarray(preds))
                except Exception as exc:
                    logger.exception(
                        "Model returned invalid encoded targets for model version %s",
                        model_version_id,
                    )
                    raise RuntimeError("Model produced invalid encoded predictions.") from exc
            predictions.extend(
                value.item() if isinstance(value, np.generic) else value
                for value in preds
            )
            if probabilities is not None and probs is not None:
                probabilities.extend(np.asarray(probs).tolist())
    except RuntimeError as exc:
        if str(exc) == "Model produced invalid encoded predictions.":
            raise
        logger.exception("Inference failed for model version %s", model_version_id)
        raise RuntimeError("Inference failed.") from exc
    except ValueError as exc:
        logger.info(
            "Prediction input rejected for model version %s (error_type=%s)",
            model_version_id,
            type(exc).__name__,
        )
        raise InvalidPredictionInput(
            "Prediction records are incompatible with the model input schema."
        ) from exc
    except Exception as exc:
        logger.exception("Inference failed for model version %s", model_version_id)
        raise RuntimeError("Inference failed.") from exc

    try:
        class_labels = _prediction_class_labels(model, target_encoder, probabilities)
        return PredictResponse(
            predictions=predictions,
            probabilities=probabilities,
            class_labels=class_labels,
            confidences=confidences if confidences and len(confidences) == len(predictions) else None,
            confidence_note=(
                "Uncalibrated model probability for the predicted "
                "class; not a calibrated confidence."
                if confidences and len(confidences) == len(predictions)
                else None
            ),
            model_version_id=model_version.id,
            model_name=model_version.model_name,
        )
    except ValueError as exc:
        logger.info(
            "Prediction input rejected for model version %s (error_type=%s)",
            model_version_id,
            type(exc).__name__,
        )
        raise InvalidPredictionInput(
            "Prediction records are incompatible with the model input schema."
        ) from exc
    except Exception as exc:
        logger.exception("Inference failed for model version %s", model_version_id)
        raise RuntimeError("Inference failed.") from exc


def _predict_batch(pipeline, batch: pd.DataFrame, model):
    """Transform once and reuse that representation for predictions and scores."""
    steps = getattr(pipeline, "steps", None)
    if steps and len(steps) > 1 and steps[-1][0] == "model":
        transformed = pipeline[:-1].transform(batch)
        predictions = model.predict(transformed)
        probabilities = (
            model.predict_proba(transformed)
            if _model_supports_probability(model)
            else None
        )
        return predictions, probabilities

    predictions = pipeline.predict(batch)
    if not _model_supports_probability(model):
        return predictions, None
    pipeline_predict_proba = getattr(pipeline, "predict_proba", None)
    if callable(pipeline_predict_proba):
        probabilities = pipeline_predict_proba(batch)
    else:
        probabilities = model.predict_proba(batch)
    return predictions, probabilities


class _InvalidLocalExplanationOutput(ValueError):
    """Raised when an estimator cannot return a finite, aligned local score."""


def _local_explanation_baselines(preprocessor: IntelligentPreprocessor) -> dict[str, object] | None:
    """Read fitted imputer reference values without opening training data."""
    if not all(hasattr(preprocessor, name) for name in (
        "date_columns_",
        "numeric_features_",
        "categorical_features_",
        "kept_columns_",
        "column_transformer_",
    )) or preprocessor.date_columns_:
        return None

    numeric_features = [str(name) for name in preprocessor.numeric_features_]
    categorical_features = [str(name) for name in preprocessor.categorical_features_]
    baselines: dict[str, object] = {}

    if numeric_features:
        numeric_pipeline = preprocessor.named_transformers_.get("num")
        imputer = getattr(numeric_pipeline, "named_steps", {}).get("imputer")
        statistics = getattr(imputer, "statistics_", None)
        if statistics is None or len(statistics) != len(numeric_features):
            return None
        for index, name in enumerate(numeric_features):
            value = statistics[index]
            try:
                scalar = float(value)
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(scalar):
                return None
            baselines[name] = scalar

    if categorical_features:
        categorical_pipeline = preprocessor.named_transformers_.get("cat")
        imputer = getattr(categorical_pipeline, "named_steps", {}).get("imputer")
        statistics = getattr(imputer, "statistics_", None)
        if statistics is None or len(statistics) != len(categorical_features):
            return None
        for index, name in enumerate(categorical_features):
            value = statistics[index]
            if isinstance(value, np.generic):
                value = value.item()
            if not isinstance(value, str):
                return None
            baselines[name] = value

    return baselines or None


def _local_output_scores(
    pipeline,
    model,
    target_encoder,
    records: list[dict],
    input_columns: list[str],
    task_type: str,
    selected_class_index: int | None = None,
) -> tuple[list[float], int | None, object | None]:
    batch = pd.DataFrame(records).reindex(columns=input_columns)
    predictions, probabilities = _predict_batch(pipeline, batch, model)
    if len(predictions) != len(records):
        raise _InvalidLocalExplanationOutput("Unexpected prediction count.")

    if task_type == "regression":
        try:
            scores = [float(value) for value in predictions]
        except (TypeError, ValueError, OverflowError) as exc:
            raise _InvalidLocalExplanationOutput("Invalid regression output.") from exc
        if not all(math.isfinite(value) for value in scores):
            raise _InvalidLocalExplanationOutput("Non-finite regression output.")
        return scores, None, scores[0]

    classes = getattr(model, "classes_", None)
    if classes is None or probabilities is None:
        raise _InvalidLocalExplanationOutput("Classification probabilities are unavailable.")
    try:
        class_values = np.asarray(classes)
        probability_values = np.asarray(probabilities, dtype=float)
        if (
            class_values.ndim != 1
            or probability_values.shape != (len(records), len(class_values))
            or len(class_values) < 2
            or not np.isfinite(probability_values).all()
            or (probability_values < 0).any()
            or (probability_values > 1).any()
            or not np.allclose(probability_values.sum(axis=1), 1.0, atol=1e-3)
        ):
            raise _InvalidLocalExplanationOutput("Invalid classification probabilities.")
        labels = _prediction_class_labels(model, target_encoder, probability_values)
        if labels is None:
            raise _InvalidLocalExplanationOutput("Classification labels cannot be aligned.")
        if selected_class_index is None:
            matches = np.flatnonzero(class_values == predictions[0])
            if len(matches) != 1:
                raise _InvalidLocalExplanationOutput("Predicted class cannot be aligned.")
            selected_class_index = int(matches[0])
        elif not 0 <= selected_class_index < len(class_values):
            raise _InvalidLocalExplanationOutput("Selected class is unavailable.")
        prediction_label = labels[selected_class_index]
        return (
            probability_values[:, selected_class_index].tolist(),
            selected_class_index,
            prediction_label,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, _InvalidLocalExplanationOutput):
            raise
        raise _InvalidLocalExplanationOutput("Invalid classification output.") from exc


def _unsupported_local_explanation(
    reason: str,
    task_type: str | None = None,
) -> LocalPredictionExplanationResponse:
    return LocalPredictionExplanationResponse(
        supported=False,
        reason=reason,
        task_type=task_type if task_type in {"classification", "regression"} else None,
    )


def explain_prediction(
    db: DBSession,
    model_version_id: str,
    record: dict,
    expected_prediction: str | float | int | bool,
    *,
    user_id: str | None = None,
) -> LocalPredictionExplanationResponse:
    """Explain one prediction by bounded fitted-baseline feature ablation."""
    with _inference_slot(user_id):
        return _explain_prediction_impl(
            db, model_version_id, record, expected_prediction
        )


def _explain_prediction_impl(
    db: DBSession,
    model_version_id: str,
    record: dict,
    expected_prediction: str | float | int | bool,
) -> LocalPredictionExplanationResponse:
    model_version = get_model_version(db, model_version_id)
    if model_version is None:
        raise LookupError("Model version not found.")
    preflight_manifest = _preflight_artifact_compatibility(model_version)
    _validate_single_record(model_version, [record])

    try:
        artifact_path = _validated_artifact_path(model_version.artifact_uri)
        artifact = _load_artifact_cached(artifact_path)
    except Exception as exc:
        logger.warning(
            "Local explanation could not load model artifact (error_type=%s)",
            type(exc).__name__,
        )
        return _unsupported_local_explanation("unsupported_artifact")

    target_encoder = None
    artifact_task = None
    if isinstance(artifact, dict) and "artifact_format_version" in artifact:
        artifact_format_version = artifact.get("artifact_format_version")
        if (
            not isinstance(artifact_format_version, int)
            or isinstance(artifact_format_version, bool)
            or artifact_format_version != 1
        ):
            raise ModelArtifactCompatibilityError(
                "This model artifact format is not supported by this application version.",
                code="unsupported_artifact_format",
            )
        pipeline = artifact.get("pipeline")
        target_encoder = artifact.get("target_encoder")
        artifact_task = artifact.get("task_type")
        raw_manifest = artifact.get("model_manifest")
        input_columns = artifact.get("input_columns")
        if not isinstance(input_columns, (list, tuple)) or not all(
            isinstance(column, str) for column in input_columns
        ):
            return _unsupported_local_explanation("unsupported_artifact")
        expected_columns = list(input_columns)
    else:
        pipeline = artifact
        artifact_task = None
        raw_manifest = None
        stored_features, _ = unpack_stored_feature_schema(model_version.schema_json)
        if not isinstance(stored_features, dict):
            return _unsupported_local_explanation("unsupported_artifact")
        expected_columns = list(stored_features)

    if (
        pipeline is None
        or len(set(expected_columns)) != len(expected_columns)
        or set(expected_columns) != set(record)
    ):
        return _unsupported_local_explanation("unsupported_artifact")

    if raw_manifest is not None and preflight_manifest is None:
        raise ModelArtifactCompatibilityError(
            "This artifact contains a manifest but its Registry compatibility snapshot is missing. "
            "Restore the Registry manifest metadata or retrain the model.",
            code="invalid_artifact_manifest",
        )
    _manifest, _spec, resolved_task = _resolve_artifact_manifest(
        pipeline,
        model_version,
        declared_task=artifact_task,
        raw_manifest=raw_manifest,
    )
    if resolved_task is None:
        raise ModelArtifactCompatibilityError(
            "Legacy artifact compatibility could not be verified because its task and estimator "
            "cannot be identified. Restore its task and model name metadata for a supported "
            "catalog estimator, or retrain using a supported model. The stored artifact was not changed.",
            code="legacy_artifact_unverified",
        )
    if resolved_task not in {"classification", "regression"}:
        return _unsupported_local_explanation("unsupported_model", resolved_task)

    steps = getattr(pipeline, "named_steps", None)
    if not isinstance(steps, dict):
        return _unsupported_local_explanation("unsupported_artifact")
    preprocessor = steps.get("prep")
    model = steps.get("model")
    if not isinstance(preprocessor, IntelligentPreprocessor):
        return _unsupported_local_explanation("unsupported_preprocessing")

    task_type = resolved_task
    if task_type == "classification":
        if not is_classifier(model) or not _model_supports_probability(model):
            return _unsupported_local_explanation("unsupported_model", task_type)
    elif task_type == "regression":
        if not is_regressor(model):
            return _unsupported_local_explanation("unsupported_model", task_type)
    else:
        return _unsupported_local_explanation("unsupported_model")

    baselines = _local_explanation_baselines(preprocessor)
    if baselines is None:
        return _unsupported_local_explanation("unsupported_preprocessing", task_type)
    feature_names = [
        str(name) for name in preprocessor.kept_columns_
        if str(name) in baselines
    ]
    if not feature_names or len(feature_names) > _MAX_LOCAL_EXPLANATION_FEATURES:
        return _unsupported_local_explanation("feature_limit", task_type)

    baseline_record = {name: record[name] for name in expected_columns}
    baseline_record.update({name: baselines[name] for name in feature_names})
    started_at = time.monotonic()
    try:
        first_scores, selected_class_index, predicted_value = _local_output_scores(
            pipeline,
            model,
            target_encoder,
            [record, baseline_record],
            expected_columns,
            task_type,
        )
        if task_type == "classification":
            actual_value = predicted_value
            expected_value = expected_prediction
            if isinstance(actual_value, np.generic):
                actual_value = actual_value.item()
            if type(actual_value) is not type(expected_value) or actual_value != expected_value:
                return _unsupported_local_explanation("invalid_output", task_type)
        else:
            if isinstance(expected_prediction, bool) or not isinstance(
                expected_prediction, (int, float)
            ) or not math.isfinite(float(expected_prediction)) or not math.isclose(
                first_scores[0],
                float(expected_prediction),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                return _unsupported_local_explanation("invalid_output", task_type)
        if time.monotonic() - started_at > _LOCAL_EXPLANATION_RUNTIME_SECONDS:
            return _unsupported_local_explanation("runtime_limit", task_type)
        prediction_score, baseline_score = first_scores
        contributions: list[tuple[str, float]] = []
        for offset in range(0, len(feature_names), _LOCAL_EXPLANATION_BATCH_SIZE):
            batch_features = feature_names[offset : offset + _LOCAL_EXPLANATION_BATCH_SIZE]
            changed_records = []
            for feature_name in batch_features:
                changed_record = dict(record)
                changed_record[feature_name] = baselines[feature_name]
                changed_records.append(changed_record)
            changed_scores, _, _ = _local_output_scores(
                pipeline,
                model,
                target_encoder,
                changed_records,
                expected_columns,
                task_type,
                selected_class_index,
            )
            contributions.extend(
                (feature_name, prediction_score - changed_score)
                for feature_name, changed_score in zip(
                    batch_features, changed_scores, strict=True
                )
            )
            if time.monotonic() - started_at > _LOCAL_EXPLANATION_RUNTIME_SECONDS:
                return _unsupported_local_explanation("runtime_limit", task_type)
    except (MemoryError, DenseConversionLimitError, OverflowError):
        logger.info("Local explanation reached a resource limit for model %s", model_version_id)
        return _unsupported_local_explanation("resource_limit", task_type)
    except _InvalidLocalExplanationOutput:
        return _unsupported_local_explanation("invalid_output", task_type)
    except Exception as exc:
        logger.warning(
            "Local explanation failed for model %s (error_type=%s)",
            model_version_id,
            type(exc).__name__,
        )
        return _unsupported_local_explanation("explanation_failed", task_type)

    total_effect = sum(abs(value) for _, value in contributions)
    return LocalPredictionExplanationResponse(
        supported=True,
        task_type=task_type,
        prediction=predicted_value,
        score=prediction_score,
        baseline_score=baseline_score,
        score_type=(
            "class_probability" if task_type == "classification"
            else "regression_value"
        ),
        contributions=[
            LocalExplanationContribution(
                feature_name=name,
                contribution=value,
                relative_contribution=(
                    abs(value) / total_effect * 100 if total_effect else 0
                ),
            )
            for name, value in contributions
        ],
    )
