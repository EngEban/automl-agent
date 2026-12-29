"""Owner-scoped metadata and compatibility helpers for targetless artifacts.

Targetless artifacts are deliberately separate from supervised ModelVersions.
Their relational metadata is bounded; fitted-row values and source-row mappings
remain in artifact files.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import HTTPException
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.artifact_manifest import (
    ArtifactManifestError,
    dependency_version_mismatches,
    validate_model_manifest,
)
from app.db import crud
from app.db.models import Artifact
from app.services.anomaly_evaluation import orient_anomaly_scores
from app.core.artifact_signing import (
    ArtifactTrustError,
    read_verified_artifact_bytes,
)
from app.utils.artifact_paths import resolve_artifact_path


TARGETLESS_ARTIFACT_TYPES = frozenset({"targetless_model", "targetless_result"})
_MAX_SCHEMA_FIELDS = 500
_TARGETLESS_TASK_TYPES = frozenset({
    "clustering",
    "anomaly_detection",
    "dimensionality_reduction",
})
_OPERATION_NAMES = frozenset({
    "fit",
    "fit_predict",
    "predict",
    "predict_proba",
    "decision_function",
    "transform",
    "score_samples",
    "fit_transform",
    "partial_fit",
    "inverse_transform",
})


class TargetlessArtifactError(RuntimeError):
    """A targetless artifact cannot be safely loaded in the current context."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        diagnostics: list[dict[str, str | None]] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.diagnostics = diagnostics


def artifact_kind(artifact: Artifact) -> str | None:
    """Return the explicit targetless role, including Phase 4.1-C bundles."""
    if artifact.artifact_type == "targetless_model":
        return "fitted_model"
    if artifact.artifact_type == "targetless_result":
        return "fitted_dataset_results"
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    if artifact.artifact_type == "model" and meta.get("model_kind") == "targetless":
        return "legacy_combined_targetless"
    return None


def _safe_text(value: object, maximum: int = 200) -> str | None:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > maximum
        or any(ord(char) < 32 for char in value)
    ):
        return None
    return value


def _targetless_identity_error(meta: dict[str, Any], manifest: dict[str, Any]) -> str | None:
    task_type = manifest.get("task_type")
    if task_type not in _TARGETLESS_TASK_TYPES:
        return "The artifact manifest identifies a supervised task, not a targetless artifact."
    targetless = meta.get("targetless_metadata")
    targetless = targetless if isinstance(targetless, dict) else {}
    for operation_kind in (meta.get("operation_kind"), targetless.get("operation_kind")):
        if operation_kind is not None and operation_kind != "targetless":
            return "The registered operation kind conflicts with a targetless artifact."
    for name, expected in (
        ("task_type", task_type),
        ("estimator_id", manifest.get("estimator_id")),
    ):
        for candidate in (meta.get(name), targetless.get(name)):
            if candidate is not None and candidate != expected:
                return f"The registered {name.replace('_', ' ')} conflicts with the artifact manifest."
    return None


def _compatibility(meta: dict[str, Any]) -> tuple[str, str | None, dict[str, Any] | None]:
    if "model_manifest" not in meta:
        return "unverified", "This legacy artifact has no dependency manifest; compatibility is unverified.", None
    manifest = meta.get("model_manifest")
    try:
        validated = validate_model_manifest(manifest)
    except ArtifactManifestError as exc:
        return "unsupported", str(exc), None
    identity_error = _targetless_identity_error(meta, validated)
    if identity_error is not None:
        return "unsupported", identity_error, validated
    mismatches = dependency_version_mismatches(validated["dependency_versions"])
    if mismatches:
        names = ", ".join(str(item["dependency"]) for item in mismatches)
        return "incompatible", f"Recorded dependency versions differ for: {names}.", validated
    return "verified", None, validated


def project_targetless_metadata(artifact: Artifact) -> dict[str, Any] | None:
    """Build a bounded API projection without opening or deserializing a file."""
    kind = artifact_kind(artifact)
    if kind is None:
        return None
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    targetless = meta.get("targetless_metadata")
    targetless = targetless if isinstance(targetless, dict) else {}
    compatibility, compatibility_message, manifest = _compatibility(meta)

    raw_schema = targetless.get("input_feature_schema")
    feature_schema: dict[str, str] = {}
    if isinstance(raw_schema, dict):
        for raw_name, raw_type in list(raw_schema.items())[:_MAX_SCHEMA_FIELDS]:
            name = _safe_text(raw_name, 200)
            data_type = _safe_text(raw_type, 80)
            if name is not None and data_type is not None:
                feature_schema[name] = data_type

    allowed_operations = (
        set(manifest["training_operations"] + manifest["new_row_operations"])
        if manifest is not None
        else set()
    )
    operations = meta.get("supported_operations")
    if not isinstance(operations, list):
        operations = list(allowed_operations)
    operations = [
        value
        for value in operations[:10]
        if isinstance(value, str) and value in _OPERATION_NAMES and value in allowed_operations
    ]
    manifest_new_row_operations = manifest.get("new_row_operations", []) if manifest is not None else []

    dependencies = (
        manifest.get("dependency_versions", {}) if manifest is not None else {}
    )
    registered_semantics = manifest.get("output_semantics", {}) if manifest is not None else {}
    raw_semantics = meta.get("output_semantics")
    semantics = {
        operation: semantic
        for operation, semantic in (raw_semantics.items() if isinstance(raw_semantics, dict) else registered_semantics.items())
        if operation in registered_semantics
        and semantic == registered_semantics[operation]
        and isinstance(operation, str)
        and operation in _OPERATION_NAMES
        and isinstance(semantic, str)
        and len(semantic) <= 80
    }
    output_scope = targetless.get("output_scope")
    if output_scope not in {"fitted_rows", "new_rows", None}:
        output_scope = None
    anomaly_output_contract = (
        manifest.get("anomaly_output_contract") if manifest is not None else None
    )
    anomaly_summary = targetless.get("anomaly_summary")
    if not isinstance(anomaly_summary, dict):
        anomaly_summary = None
    elif manifest is None or manifest.get("task_type") != "anomaly_detection":
        anomaly_summary = None
    else:
        # Keep the API projection bounded and consistent with the public run
        # summary; fitted arrays remain in the secure result artifact file.
        anomaly_summary = {
            key: anomaly_summary[key]
            for key in (
                "processed_rows",
                "detected_anomaly_count",
                "anomaly_percentage",
                "inlier_count",
                "normal_anomalous_distribution",
                "raw_score_method",
                "raw_score_direction",
                "raw_score_summary",
                "anomaly_score_quantiles",
                "threshold",
                "diagnostics",
                "fitted_row_outputs_available",
                "warnings",
                "external_evaluation",
            )
            if key in anomaly_summary
        }
    dimensionality_reduction_summary = targetless.get("dimensionality_reduction_summary")
    if (
        not isinstance(dimensionality_reduction_summary, dict)
        or manifest is None
        or manifest.get("task_type") != "dimensionality_reduction"
    ):
        dimensionality_reduction_summary = None
    else:
        dimensionality_reduction_summary = {
            key: dimensionality_reduction_summary[key]
            for key in (
                "fitted_row_count",
                "raw_selected_feature_count",
                "prepared_feature_count",
                "output_component_count",
                "input_shape",
                "output_shape",
                "output_dtype",
                "output_feature_name_count",
                "output_feature_names_preview",
                "source_row_scope",
                "source_row_id_kind",
                "source_row_mapping_sha256",
                "execution_duration_seconds",
                "estimator_statistics",
                "resource_estimates",
            )
            if key in dimensionality_reduction_summary
        }

    return {
        **({
            "owner_id": manifest["dimensionality_reduction"]["owner_id"],
            "prepared_feature_names": [str(name)[:200] for name in manifest["dimensionality_reduction"]["prepared_feature_names"][:100]],
            "prepared_feature_count": len(manifest["dimensionality_reduction"]["prepared_feature_names"]),
            "output_feature_names": [str(name)[:200] for name in manifest["dimensionality_reduction"]["output_feature_names"][:50]],
            "output_feature_count": len(manifest["dimensionality_reduction"]["output_feature_names"]),
            "capabilities": dict(manifest["dimensionality_reduction"]["capabilities"]),
        } if manifest is not None and manifest.get("task_type") == "dimensionality_reduction" else {}),
        "artifact_kind": kind,
        "task_type": manifest.get("task_type") if manifest is not None else (
            _safe_text(meta.get("task_type"), 50)
            or _safe_text(targetless.get("task_type"), 50)
        ),
        "operation_kind": _safe_text(meta.get("operation_kind"), 50)
        or _safe_text(targetless.get("operation_kind"), 50)
        or "targetless",
        "estimator_id": manifest.get("estimator_id") if manifest is not None else (
            _safe_text(meta.get("estimator_id"), 160)
            or _safe_text(targetless.get("estimator_id"), 160)
        ),
        "feature_schema": feature_schema,
        "feature_schema_truncated": isinstance(raw_schema, dict) and len(raw_schema) > _MAX_SCHEMA_FIELDS,
        "supported_operations": operations,
        "new_row_operations": list(manifest_new_row_operations),
        "training_operations": list(manifest.get("training_operations", [])) if manifest is not None else [],
        "output_semantics": dict(list(semantics.items())[:10]) if isinstance(semantics, dict) else {},
        "output_scope": output_scope,
        "source_row_scope": _safe_text(targetless.get("source_row_scope"), 50),
        "source_row_id_kind": _safe_text(targetless.get("source_row_id_kind"), 50),
        "source_row_count": (
            targetless.get("source_row_count")
            if isinstance(targetless.get("source_row_count"), int)
            and not isinstance(targetless.get("source_row_count"), bool)
            and targetless.get("source_row_count") >= 0
            else None
        ),
        "source_row_mapping_sha256": (
            targetless.get("source_row_mapping_sha256")
            if isinstance(targetless.get("source_row_mapping_sha256"), str)
            and len(targetless.get("source_row_mapping_sha256")) == 64
            and all(
                character in "0123456789abcdef"
                for character in targetless.get("source_row_mapping_sha256").casefold()
            )
            else None
        ),
        "artifact_format_version": meta.get("artifact_format_version")
        if isinstance(meta.get("artifact_format_version"), int)
        else None,
        "manifest_schema_version": manifest.get("manifest_schema_version") if manifest else None,
        "anomaly_output_contract": anomaly_output_contract,
        "anomaly_summary": anomaly_summary,
        "dimensionality_reduction_summary": dimensionality_reduction_summary,
        "inverse_transform_available": (
            manifest["dimensionality_reduction"]["capabilities"]["inverse_transform"]
            if manifest is not None and manifest.get("task_type") == "dimensionality_reduction"
            else False
        ),
        "effective_parameters": (
            dict(manifest["dimensionality_reduction"]["estimator_parameters"])
            if manifest is not None and manifest.get("task_type") == "dimensionality_reduction"
            else (
                dict(anomaly_output_contract.get("estimator_parameters", {}))
                if isinstance(anomaly_output_contract, dict)
                and isinstance(anomaly_output_contract.get("estimator_parameters"), dict)
                else {}
            )
        ),
        "dependency_versions": dict(dependencies),
        "dependency_compatibility": compatibility,
        "compatibility_message": compatibility_message,
        "related_artifact_id": _safe_text(
            meta.get("model_artifact_id") or meta.get("result_artifact_id"), 80
        ),
    }


def validate_targetless_manifest(meta: object, *, allow_manifest_free: bool = False) -> dict[str, Any] | None:
    """Preflight manifest and exact dependency policy before any joblib.load."""
    metadata = meta if isinstance(meta, dict) else {}
    if "model_manifest" not in metadata:
        if allow_manifest_free:
            return None
        raise TargetlessArtifactError(
            "unverified_legacy_artifact",
            "This legacy targetless artifact has no verifiable manifest. Retrieve it for archival use or retrain it before loading.",
        )
    manifest = metadata.get("model_manifest")
    try:
        validated = validate_model_manifest(manifest)
    except ArtifactManifestError as exc:
        raise TargetlessArtifactError(
            "unsupported_artifact_manifest",
            f"The targetless artifact manifest is malformed or unsupported: {exc}",
        ) from exc
    identity_error = _targetless_identity_error(metadata, validated)
    if identity_error is not None:
        raise TargetlessArtifactError("unsupported_targetless_identity", identity_error)
    mismatches = dependency_version_mismatches(validated["dependency_versions"])
    if mismatches:
        raise TargetlessArtifactError(
            "incompatible_artifact_dependencies",
            "The targetless artifact was created with incompatible dependency versions. Retrain it in the current environment.",
            diagnostics=mismatches,
        )
    return validated


def _verify_digest_bytes(data: bytes, expected: object) -> None:
    if expected is None:
        return
    if not isinstance(expected, str) or len(expected) != 64:
        raise TargetlessArtifactError("malformed_artifact_metadata", "The targetless artifact checksum metadata is malformed.")
    if hashlib.sha256(data).hexdigest() != expected:
        raise TargetlessArtifactError("corrupted_artifact", "The targetless artifact checksum does not match its registered metadata.")


def _verify_digest(path, expected: object) -> None:
    if expected is None:
        return
    if not isinstance(expected, str) or len(expected) != 64:
        raise TargetlessArtifactError("malformed_artifact_metadata", "The targetless artifact checksum metadata is malformed.")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as artifact_file:
            for block in iter(lambda: artifact_file.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise TargetlessArtifactError("corrupted_artifact", "The targetless artifact could not be read.") from exc
    if digest.hexdigest() != expected:
        raise TargetlessArtifactError("corrupted_artifact", "The targetless artifact checksum does not match its registered metadata.")


def _load_targetless_artifact(
    db: DBSession,
    *,
    session_id: str,
    artifact_id: str,
    user_id: str,
    expected_kinds: frozenset[str],
) -> dict[str, Any]:
    """Load an owned targetless artifact after owner/run/compatibility preflight."""
    session = crud.get_session(db, session_id)
    if session is None or str(session.user_id) != str(user_id):
        raise HTTPException(status_code=404, detail="Artifact not found")
    artifact_rows = crud.list_artifacts(db, session_id)
    artifact = next(
        (row for row in artifact_rows if str(row.id) == str(artifact_id)),
        None,
    )
    registered_kind = artifact_kind(artifact) if artifact is not None else None
    if artifact is None or registered_kind not in expected_kinds:
        raise HTTPException(status_code=404, detail="Artifact not found")
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    run_id = meta.get("run_id")
    run = crud.get_run(db, run_id) if isinstance(run_id, str) else None
    if (
        run is None
        or str(run.session_id) != str(session.id)
        or str(run.requested_by) != str(session.user_id)
    ):
        raise HTTPException(status_code=404, detail="Artifact not found")
    related_model = None
    related_meta: dict[str, Any] = {}
    if registered_kind == "fitted_dataset_results":
        model_artifact_id = meta.get("model_artifact_id")
        related_model = next(
            (row for row in artifact_rows if str(row.id) == str(model_artifact_id)),
            None,
        )
        related_meta = related_model.meta if related_model is not None and isinstance(related_model.meta, dict) else {}
        related_run_id = related_meta.get("run_id")
        if (
            related_model is None
            or artifact_kind(related_model) not in {"fitted_model", "legacy_combined_targetless"}
            or related_run_id != str(run.id)
            or str(related_model.session_id) != str(session.id)
        ):
            raise HTTPException(status_code=404, detail="Artifact not found")
    validated_manifest = validate_targetless_manifest(meta)
    if validated_manifest is not None and validated_manifest["manifest_schema_version"] == 3:
        identity = validated_manifest["dimensionality_reduction"]
        if (
            identity["run_id"] != str(run.id)
            or identity["session_id"] != str(session.id)
            or identity["owner_id"] != str(session.user_id)
        ):
            raise TargetlessArtifactError(
                "artifact_identity_mismatch",
                "The dimensionality reduction manifest owner or run identity does not match its registered artifact.",
            )
        if not isinstance(meta.get("artifact_sha256"), str):
            raise TargetlessArtifactError(
                "malformed_artifact_metadata",
                "The dimensionality reduction artifact is missing its required checksum.",
            )
        if registered_kind == "fitted_dataset_results":
            try:
                related_manifest = validate_targetless_manifest(related_meta)
            except TargetlessArtifactError as exc:
                raise TargetlessArtifactError(
                    "artifact_identity_mismatch",
                    "The linked dimensionality reduction model does not have a valid matching manifest.",
                ) from exc
            if (
                related_manifest != validated_manifest
                or related_meta.get("result_artifact_id") != str(artifact.id)
                or related_meta.get("task_type") != "dimensionality_reduction"
                or related_meta.get("estimator_id") != validated_manifest["estimator_id"]
            ):
                raise TargetlessArtifactError(
                    "artifact_identity_mismatch",
                    "The dimensionality reduction result does not match its registered model artifact.",
                )
    # BE-18: targetless artifacts live under the owning session dir.
    path = resolve_artifact_path(
        artifact.file_path,
        artifact_label="Targetless model",
        permitted_root=settings.STORAGE_DIR / "sessions" / str(session.id),
    )
    try:
        # BE-15: digest + signature checked on the exact bytes loaded.
        data = read_verified_artifact_bytes(
            path, kind="targetless_artifact",
            expected_metadata={
                "session_id": str(session.id),
                "run_id": str(run.id),
                "owner_id": str(session.user_id),
            },
        )
    except ArtifactTrustError as exc:
        raise TargetlessArtifactError("unverified_artifact", str(exc)) from exc
    _verify_digest_bytes(data, meta.get("artifact_sha256"))
    try:
        bundle = joblib.load(io.BytesIO(data))
    except Exception as exc:
        raise TargetlessArtifactError(
            "corrupted_artifact",
            "The targetless artifact could not be deserialized. Retrain it if the file is damaged.",
        ) from exc
    if not isinstance(bundle, dict) or bundle.get("artifact_format_version") != 1:
        raise TargetlessArtifactError(
            "unsupported_artifact_format",
            "The targetless artifact format is unsupported. Retrain it with a supported Melyron release.",
        )
    bundle_manifest = bundle.get("model_manifest")
    if bundle_manifest is None:
        raise TargetlessArtifactError(
            "unsupported_artifact_manifest",
            "The loaded targetless artifact does not contain the registered model manifest.",
        )
    try:
        validated_bundle_manifest = validate_model_manifest(bundle_manifest)
    except ArtifactManifestError as exc:
        raise TargetlessArtifactError(
            "unsupported_artifact_manifest",
            "The loaded targetless artifact manifest is malformed or unsupported.",
        ) from exc
    if validated_bundle_manifest != validate_targetless_manifest(meta):
        raise TargetlessArtifactError(
            "artifact_identity_mismatch",
            "The loaded targetless artifact identity does not match its registered metadata.",
        )
    bundle_metadata = bundle.get("targetless_metadata")
    bundle_metadata = bundle_metadata if isinstance(bundle_metadata, dict) else {}
    for field in ("task_type", "estimator_id"):
        recorded_identity = validated_bundle_manifest[field]
        candidates = (bundle.get(field), bundle_metadata.get(field))
        if any(value is not None and value != recorded_identity for value in candidates):
            raise TargetlessArtifactError(
                "artifact_identity_mismatch",
                "The loaded targetless artifact task or estimator does not match its manifest.",
            )
    if validated_bundle_manifest["manifest_schema_version"] == 3:
        contract = validated_bundle_manifest["dimensionality_reduction"]
        fitted_pipeline = bundle.get("pipeline")
        fitted_estimator = bundle.get("estimator")
        loaded_parameters = getattr(fitted_estimator, "get_params", lambda **_: {})(deep=False)
        estimator_identity = validated_bundle_manifest["estimator"]
        if (
            not callable(getattr(fitted_pipeline, "transform", None))
            or type(fitted_estimator).__name__ != estimator_identity["class"]
            or not (
                type(fitted_estimator).__module__ == estimator_identity["module"]
                or type(fitted_estimator).__module__.startswith(estimator_identity["module"] + ".")
            )
            or bundle.get("input_columns") != contract["input_columns"]
            or bundle.get("feature_schema") != contract["input_feature_schema"]
            or bundle.get("processed_feature_names") != contract["prepared_feature_names"]
            or any(
                loaded_parameters.get(name) != parameter
                for name, parameter in contract["estimator_parameters"].items()
            )
        ):
            raise TargetlessArtifactError(
                "artifact_identity_mismatch",
                "The loaded dimensionality reduction preprocessing or estimator state conflicts with Manifest V3.",
            )
    if (
        registered_kind == "fitted_dataset_results"
        and bundle.get("model_artifact_id") != meta.get("model_artifact_id")
    ):
        raise TargetlessArtifactError(
            "artifact_identity_mismatch",
            "The fitted-row results do not reference their registered fitted model.",
        )
    expected_bundle_kinds = (
        {"fitted_dataset_results"}
        if registered_kind == "fitted_dataset_results"
        else {"fitted_model", None}
    )
    if bundle.get("artifact_kind") not in expected_bundle_kinds:
        raise TargetlessArtifactError(
            "unsupported_artifact_format",
            "The registered targetless artifact file contains a different artifact kind.",
        )
    if registered_kind == "fitted_dataset_results":
        outputs = bundle.get("fitted_row_outputs")
        mapping = bundle.get("source_row_mapping")
        if not isinstance(outputs, dict) or not isinstance(mapping, list):
            raise TargetlessArtifactError(
                "unsupported_artifact_format",
                "The fitted-dataset result artifact does not contain its output envelope and source-row mapping.",
            )
        if validated_bundle_manifest["task_type"] == "anomaly_detection":
            anomaly = bundle.get("anomaly_outputs")
            contract = validated_bundle_manifest["anomaly_output_contract"]
            scope = bundle.get("output_scope")
            if scope not in {"fitted_rows", None} or not isinstance(anomaly, dict):
                raise TargetlessArtifactError(
                    "unsupported_artifact_format",
                    "The anomaly result artifact does not contain its declared output scope.",
                )
            if (
                anomaly.get("raw_score_method") != contract["primary_raw_score_method"]
                or anomaly.get("raw_score_direction") != contract["raw_score_direction"]
                or anomaly.get("novelty") != contract["novelty"]
                or anomaly.get("result_scope") != scope
                or not isinstance(anomaly.get("threshold"), dict)
            ):
                raise TargetlessArtifactError(
                    "unsupported_artifact_operation",
                    "The anomaly result score semantics do not match the model manifest.",
                )
            labels = anomaly.get("model_label")
            raw_scores = anomaly.get("raw_score")
            oriented_scores = anomaly.get("anomaly_score")
            if scope is None:
                if any(value is not None for value in (labels, raw_scores, oriented_scores)):
                    raise TargetlessArtifactError(
                        "unsupported_artifact_format",
                        "The anomaly artifact contains fitted-row values without fitted-row scope.",
                    )
                if contract["novelty"] is not True:
                    raise TargetlessArtifactError(
                        "unsupported_artifact_format",
                        "Only LOF novelty mode may omit fitted-row anomaly outputs.",
                    )
            else:
                if labels is None or raw_scores is None or oriented_scores is None:
                    raise TargetlessArtifactError(
                        "unsupported_artifact_format",
                        "Fitted anomaly results must retain labels, raw scores, and normalized scores.",
                    )
                try:
                    labels_array = np.asarray(labels)
                    raw_array = np.asarray(raw_scores, dtype=np.float64)
                    oriented_array = np.asarray(oriented_scores, dtype=np.float64)
                    if (
                        labels_array.ndim != 1
                        or raw_array.ndim != 1
                        or oriented_array.ndim != 1
                        or any(len(array) != len(mapping) for array in (labels_array, raw_array, oriented_array))
                        or not set(np.unique(labels_array)).issubset({-1, 1})
                        or not np.isfinite(raw_array).all()
                        or not np.isfinite(oriented_array).all()
                        or not np.allclose(
                            oriented_array,
                            orient_anomaly_scores(raw_array, contract["raw_score_direction"]),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                    ):
                        raise ValueError("misaligned anomaly result arrays")
                except (TypeError, ValueError, OverflowError) as exc:
                    raise TargetlessArtifactError(
                        "unsupported_artifact_format",
                        "Stored anomaly labels or scores are invalid or misaligned.",
                    ) from exc
        elif bundle.get("output_scope") != "fitted_rows":
            raise TargetlessArtifactError(
                "unsupported_artifact_format",
                "The fitted-dataset result artifact does not contain aligned fitted-row outputs.",
            )
        allowed_outputs = set(
            validated_bundle_manifest["fitted_dataset_outputs"]
            + validated_bundle_manifest["new_row_operations"]
        )
        semantics = bundle.get("output_semantics")
        semantics = semantics if isinstance(semantics, dict) else {}
        for operation in outputs:
            if not isinstance(operation, str) or operation not in allowed_outputs:
                raise TargetlessArtifactError(
                    "unsupported_artifact_operation",
                    "The fitted-row result contains an operation not declared by its model manifest.",
                )
            expected_semantic = validated_bundle_manifest["output_semantics"].get(operation)
            if expected_semantic is not None and semantics.get(operation) != expected_semantic:
                raise TargetlessArtifactError(
                    "unsupported_artifact_operation",
                    "The fitted-row result semantics do not match the model manifest.",
                )
        for output in outputs.values():
            shape = getattr(output, "shape", None)
            if isinstance(shape, tuple) and shape:
                row_count = shape[0]
            else:
                try:
                    row_count = len(output)
                except (TypeError, ValueError):
                    row_count = -1
            if row_count != len(mapping):
                raise TargetlessArtifactError(
                    "unsupported_artifact_format",
                    "Fitted-row result values do not align with their source-row mapping.",
                )
    return bundle


def load_targetless_model_artifact(
    db: DBSession,
    *,
    session_id: str,
    artifact_id: str,
    user_id: str,
) -> dict[str, Any]:
    """Load an owned fitted model, including a compatible Phase 4.1-C bundle."""
    return _load_targetless_artifact(
        db,
        session_id=session_id,
        artifact_id=artifact_id,
        user_id=user_id,
        expected_kinds=frozenset({"fitted_model", "legacy_combined_targetless"}),
    )


def load_targetless_result_artifact(
    db: DBSession,
    *,
    session_id: str,
    artifact_id: str,
    user_id: str,
) -> dict[str, Any]:
    """Load an owned fitted-row result only after its manifest/dependencies pass."""
    return _load_targetless_artifact(
        db,
        session_id=session_id,
        artifact_id=artifact_id,
        user_id=user_id,
        expected_kinds=frozenset({"fitted_dataset_results"}),
    )


def load_dimensionality_reduction_result_artifact(
    db: DBSession,
    *,
    session_id: str,
    artifact_id: str,
    user_id: str,
) -> dict[str, Any]:
    """Load a verified DR matrix by memory map without deserializing Python objects."""
    session = crud.get_session(db, session_id)
    if session is None or str(session.user_id) != str(user_id):
        raise HTTPException(status_code=404, detail="Artifact not found")
    artifact_rows = crud.list_artifacts(db, session_id)
    artifact = next((row for row in artifact_rows if str(row.id) == str(artifact_id)), None)
    if artifact is None or artifact.artifact_type != "targetless_result":
        raise HTTPException(status_code=404, detail="Artifact not found")
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    run_id = meta.get("run_id")
    run = crud.get_run(db, run_id) if isinstance(run_id, str) else None
    if (
        run is None
        or str(run.session_id) != str(session.id)
        or str(run.requested_by) != str(session.user_id)
    ):
        raise HTTPException(status_code=404, detail="Artifact not found")
    try:
        manifest = validate_targetless_manifest(meta)
    except TargetlessArtifactError:
        raise
    if manifest is None or manifest.get("task_type") != "dimensionality_reduction":
        raise TargetlessArtifactError(
            "unsupported_artifact_task",
            "Dimensionality reduction result access requires a Manifest V3 artifact.",
        )
    identity = manifest["dimensionality_reduction"]
    if (
        identity["run_id"] != str(run.id)
        or identity["session_id"] != str(session.id)
        or identity["owner_id"] != str(session.user_id)
        or meta.get("task_type") != "dimensionality_reduction"
        or meta.get("estimator_id") != manifest["estimator_id"]
    ):
        raise TargetlessArtifactError(
            "artifact_identity_mismatch",
            "The dimensionality reduction result owner or manifest identity is inconsistent.",
        )
    if (
        not isinstance(meta.get("artifact_sha256"), str)
        or not isinstance(meta.get("source_row_mapping_artifact_sha256"), str)
        or not isinstance(meta.get("source_row_mapping_sha256"), str)
    ):
        raise TargetlessArtifactError(
            "malformed_artifact_metadata",
            "The dimensionality reduction result is missing its required checksums.",
        )
    model_artifact = next(
        (row for row in artifact_rows if str(row.id) == str(meta.get("model_artifact_id"))),
        None,
    )
    model_meta = model_artifact.meta if model_artifact is not None and isinstance(model_artifact.meta, dict) else {}
    if (
        model_artifact is None
        or model_artifact.artifact_type != "targetless_model"
        or str(model_artifact.session_id) != str(session.id)
        or model_meta.get("run_id") != str(run.id)
        or model_meta.get("result_artifact_id") != str(artifact.id)
        or model_meta.get("task_type") != "dimensionality_reduction"
        or model_meta.get("estimator_id") != manifest["estimator_id"]
    ):
        raise HTTPException(status_code=404, detail="Artifact not found")
    try:
        model_manifest = validate_targetless_manifest(model_meta)
    except TargetlessArtifactError as exc:
        raise TargetlessArtifactError(
            "artifact_identity_mismatch",
            "The linked dimensionality reduction model is invalid.",
        ) from exc
    if model_manifest != manifest:
        raise TargetlessArtifactError(
            "artifact_identity_mismatch",
            "The linked dimensionality reduction model manifest does not match the result.",
        )

    result_path = resolve_artifact_path(
        artifact.file_path,
        artifact_label="Dimensionality reduction result",
        permitted_root=settings.STORAGE_DIR / "sessions" / str(session.id),
    )
    mapping_path = resolve_artifact_path(
        str(Path(artifact.file_path).with_suffix(".rows.json")),
        artifact_label="Dimensionality reduction row mapping",
        permitted_root=settings.STORAGE_DIR / "sessions" / str(session.id),
    )
    _verify_digest(result_path, meta.get("artifact_sha256"))
    _verify_digest(mapping_path, meta.get("source_row_mapping_artifact_sha256"))
    try:
        if mapping_path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("source row mapping exceeds the safe read limit")
        with mapping_path.open("r", encoding="utf-8") as mapping_file:
            mapping = json.load(mapping_file)
        matrix = np.load(result_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise TargetlessArtifactError(
            "corrupted_artifact",
            "The dimensionality reduction result artifacts could not be safely read.",
        ) from exc
    expected_shape = tuple(identity["output_shape"])
    targetless_metadata = meta.get("targetless_metadata")
    targetless_metadata = targetless_metadata if isinstance(targetless_metadata, dict) else {}
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.ndim != 2
        or matrix.shape != expected_shape
        or not np.issubdtype(matrix.dtype, np.number)
        or matrix.dtype.hasobject
        or not isinstance(mapping, list)
        or len(mapping) != expected_shape[0]
        or targetless_metadata.get("result_format") != "npy_dense_matrix"
        or targetless_metadata.get("result_shape") != list(expected_shape)
        or targetless_metadata.get("result_dtype") != str(matrix.dtype)
        or any(
            not (
                item is None
                or isinstance(item, (str, bool, int))
                or isinstance(item, float) and math.isfinite(item)
            )
            or isinstance(item, str) and len(item) > 2_000
            for item in mapping
        )
    ):
        raise TargetlessArtifactError(
            "unsupported_artifact_format",
            "The dimensionality reduction result shape or source-row mapping is invalid.",
        )
    expected_mapping_digest = meta.get("source_row_mapping_sha256")
    targetless_mapping_digest = targetless_metadata.get("source_row_mapping_sha256")
    mapping_digest = hashlib.sha256(
        json.dumps(mapping, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if (
        not isinstance(expected_mapping_digest, str)
        or mapping_digest != expected_mapping_digest
        or targetless_mapping_digest != expected_mapping_digest
    ):
        raise TargetlessArtifactError(
            "corrupted_artifact",
            "The dimensionality reduction source-row mapping checksum does not match its registered metadata.",
        )
    return {
        "artifact": artifact,
        "run": run,
        "manifest": manifest,
        "matrix": matrix,
        "source_row_mapping": mapping,
        "source_row_scope": targetless_metadata.get("source_row_scope", "unknown"),
    }
