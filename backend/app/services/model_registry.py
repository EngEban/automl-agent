"""Owner-scoped reads for existing model version records."""
from __future__ import annotations

import math
import re
from typing import Any, Literal

from fastapi import HTTPException
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core.artifact_manifest import (
    ArtifactManifestError,
    dependency_version_mismatches,
    dependency_version_snapshot,
    validate_model_manifest,
)
from app.core.model_catalog import get_estimator_spec, operation_capabilities
from app.core.model_feature_schema import unpack_stored_feature_schema
from app.db.models import AnalysisRun, Experiment, ModelVersion, Session
from app.schemas.image_classification import ImageTrainingConfig
from app.schemas.model_registry import (
    ModelRegistryDetailRead,
    ModelRegistryItemRead,
    ModelRegistryPageRead,
)
from app.services.image_contracts import ImageContractError, parse_model_metadata
from app.services.image_model_registry import (
    ImageModelError,
    image_checkpoint_available,
    image_dependency_compatibility,
    parse_image_config,
    parse_image_evaluation,
    resolve_image_checkpoint_path,
)
from app.utils.artifact_paths import resolve_artifact_path

_SENSITIVE_KEY = re.compile(
    r"(?:password|secret|credential|token|api[_-]?key|authorization|"
    r"artifact[_-]?uri|file[_-]?path|source[_-]?path|absolute[_-]?path|"
    r"endpoint|exception|traceback|error|failure)",
    re.IGNORECASE,
)
_SENSITIVE_TEXT = re.compile(
    r"(?:[a-z]:[\\/]|\\\\[^\\]+\\|file://|https?://|(?:^|[\s=(])/(?:[^\s]+)|"
    r"\b(?:bearer|api[_ -]?key|password|secret|credential)\b)",
    re.IGNORECASE,
)
_METRIC_FIELDS = (
        "best_score",
        "metric",
        "metric_names",
        "results",
        "cv_selection_score",
        "selection_metric",
        "evaluation",
        "final_test_metrics",
        "feature_selection",
        # Flat headline metrics recorded for image models.
        "accuracy",
        "macro_f1",
)
_CONFIG_FIELDS = frozenset({
    "task_type",
    "target",
    "feature_selection",
    "feature_selection_execution",
    "feature_selection_shadow",
    "preprocessing_config",
    "training_controls",
})


def _feature_selection_execution_projection(value: object) -> dict[str, Any] | None:
    """Allowlisted Feature Selection decision summary for Registry responses.

    Covers the Simple Auto policy and Advanced approved recommendations.
    Carries why a selector was chosen (or refused), the fallback attempts,
    policy version, parameters, excluded count, and dataset fingerprint —
    without the full original-feature mapping or any sensitive payload.
    """
    if not isinstance(value, dict) or value.get("source") not in {
        "simple_agent_auto_policy",
        "advanced_recommendation",
    }:
        return None
    policy = value.get("policy") if isinstance(value.get("policy"), dict) else {}
    effective = value.get("effective") if isinstance(value.get("effective"), dict) else {}
    fingerprint = (
        value.get("dataset_fingerprint")
        if isinstance(value.get("dataset_fingerprint"), dict)
        else {}
    )
    attempts = []
    for attempt in value.get("attempts") or []:
        if not isinstance(attempt, dict):
            continue
        attempts.append({
            key: _safe_json(attempt.get(key))
            for key in (
                "attempt", "method", "configuration", "policy_selected",
                "status", "failure_phase", "failure_category",
                "final_effective_method",
            )
            if attempt.get(key) is not None
        })
    projection = {
        "schema_version": _safe_json(value.get("schema_version")),
        "source": value.get("source"),
        "outcome": _safe_text(value.get("outcome"), limit=100),
        "opt_out": _safe_json(value.get("opt_out")),
        "recommendation_id": _safe_text(value.get("recommendation_id"), limit=64),
        "fallback_used": _safe_json(value.get("fallback_used")),
        "policy": {
            key: _safe_json(policy.get(key))
            for key in (
                "config", "policy_rule_id", "policy_version", "applied",
                "fallback_plan", "decision_reason",
            )
            if policy.get(key) is not None
        },
        "attempts": attempts,
        "effective": {
            key: _safe_json(effective.get(key))
            for key in (
                "applied", "method", "configuration",
                "selected_feature_count", "excluded_feature_count",
                "feature_mapping_available",
            )
            if effective.get(key) is not None
        },
        "dataset_fingerprint": {
            key: _safe_json(fingerprint.get(key))
            for key in ("status", "algorithm", "sha256", "row_count", "column_count")
            if fingerprint.get(key) is not None
        },
    }
    benchmark = value.get("benchmark_provenance")
    if isinstance(benchmark, dict) and benchmark.get("benchmark_id"):
        projection["benchmark_provenance"] = {
            key: _safe_json(benchmark.get(key))
            for key in (
                "benchmark_id", "candidate_id", "benchmark_fingerprint",
                "config_fingerprint", "dataset_fingerprint_sha256", "method",
                "rank", "is_best", "primary_metric", "primary_metric_mean",
                "primary_metric_std", "selected_feature_count_mean",
                "mean_pairwise_jaccard", "runtime_seconds",
            )
            if benchmark.get(key) is not None
        }
    return projection


_FS_PROJECTION_LIMIT = 100


def _fs_projection_rows(records: object, recorded_truncated: object) -> dict[str, Any]:
    raw = records if isinstance(records, list) else []
    rows = []
    for item in raw[:_FS_PROJECTION_LIMIT]:
        if not isinstance(item, dict) or item.get("name") is None:
            continue
        row = {
            key: _safe_json(item.get(key))
            for key in ("name", "source_feature", "score", "rank", "reason")
            if item.get(key) is not None
        }
        if row.get("name") is not None:
            rows.append(row)
    truncated = (
        recorded_truncated
        if isinstance(recorded_truncated, int)
        and not isinstance(recorded_truncated, bool)
        and recorded_truncated > 0
        else 0
    )
    return {
        "rows": rows,
        "shown": len(rows),
        "recorded": len(raw),
        "total": len(raw) + truncated,
        "recorded_truncated": truncated,
        "display_truncated": max(0, len(raw) - len(rows)),
    }


def _feature_selection_summary_projection(value: object) -> dict[str, Any] | None:
    """Structured, bounded fitted-selector summary for Registry responses.

    Replaces the raw summary JSON (which the generic safe-JSON budget
    truncated silently) with explicit fields and explicit truncation
    counts. SFS carries selection_order and no invented ranking.
    """
    if not isinstance(value, dict) or "enabled" not in value:
        return None
    projection: dict[str, Any] = {
        "enabled": value.get("enabled") is True,
    }
    for key in (
        "method", "fit_partition", "fit_rows", "original_source_features",
        "input_features", "retained_features", "importance_scores_available",
    ):
        if value.get(key) is not None:
            projection[key] = _safe_json(value.get(key))
    if isinstance(value.get("configuration"), dict):
        projection["configuration"] = {
            key: _safe_json(item)
            for key, item in value["configuration"].items()
            if item is not None
        }
    projection["selected"] = _fs_projection_rows(
        value.get("selected_features"),
        value.get("selected_feature_names_truncated"),
    )
    projection["excluded"] = _fs_projection_rows(
        value.get("excluded_features"),
        value.get("excluded_features_truncated"),
    )
    order = value.get("selection_order")
    if isinstance(order, list) and order:
        projection["selection_order"] = [
            {
                key: _safe_json(step.get(key))
                for key in ("step", "action", "feature")
                if step.get(key) is not None
            }
            for step in order[:_FS_PROJECTION_LIMIT]
            if isinstance(step, dict) and step.get("feature") is not None
        ]
    mapping = value.get("original_feature_mapping")
    if isinstance(mapping, dict):
        raw_rows = mapping.get("original_to_transformed")
        raw_rows = raw_rows if isinstance(raw_rows, list) else []
        rows = []
        for item in raw_rows[:_FS_PROJECTION_LIMIT]:
            if not isinstance(item, dict) or item.get("original_feature") is None:
                continue
            transformed = item.get("transformed_features")
            rows.append({
                "original_feature": _safe_json(item.get("original_feature")),
                "transformed_features": (
                    [
                        name
                        for name in (
                            _safe_json(entry) for entry in transformed[:100]
                        )
                        if name is not None
                    ]
                    if isinstance(transformed, list)
                    else []
                ),
                "status": _safe_json(item.get("status")),
            })
        projection["original_feature_mapping"] = {
            "available": mapping.get("available") is True,
            "mapping_method": _safe_json(mapping.get("mapping_method")),
            "rows": rows,
            "shown": len(rows),
            "total": len(raw_rows),
            "display_truncated": max(0, len(raw_rows) - len(rows)),
            "uncertainties": _safe_json(mapping.get("uncertainties")) or [],
        }
    return projection


def _feature_selection_shadow_projection(value: object) -> dict[str, Any] | None:
    """Allowlisted shadow-proposal summary (audit only, never applied)."""
    if not isinstance(value, dict) or "applied" not in value:
        return None
    config = value.get("config") if isinstance(value.get("config"), dict) else {}
    fingerprint = (
        value.get("dataset_fingerprint")
        if isinstance(value.get("dataset_fingerprint"), dict)
        else {}
    )
    return {
        "status": _safe_text(value.get("status"), limit=50),
        "applied": False,
        "source": _safe_text(value.get("source"), limit=100),
        "proposed_method": _safe_text(config.get("method"), limit=100),
        "proposed_configuration": {
            key: _safe_json(item) for key, item in config.items() if item is not None
        },
        "decision_reason": _safe_text(value.get("decision_reason"), limit=1000),
        "policy_rule_id": _safe_text(value.get("policy_rule_id"), limit=50),
        "policy_version": _safe_text(value.get("policy_version"), limit=50),
        "dataset_fingerprint": {
            key: _safe_json(fingerprint.get(key))
            for key in ("status", "algorithm", "sha256", "reason")
            if fingerprint.get(key) is not None
        },
    }


def _safe_text(value: object, *, limit: int = 500) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > limit or any(ord(char) < 32 for char in text):
        return None
    if _SENSITIVE_TEXT.search(text):
        return None
    return text


def _safe_json(value: object, *, depth: int = 0, budget: list[int] | None = None) -> Any:
    """Keep bounded JSON primitives while dropping path/config/error data."""
    if budget is None:
        budget = [300]
    if budget[0] <= 0:
        return None
    budget[0] -= 1
    if depth > 5:
        return None
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if abs(value) <= 2**53 else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _safe_text(value)
    if isinstance(value, list):
        result = []
        for raw in value[:100]:
            sanitized = _safe_json(raw, depth=depth + 1, budget=budget)
            if sanitized is not None:
                result.append(sanitized)
            if budget[0] <= 0:
                break
        return result
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for index, (raw_key, raw_value) in enumerate(value.items()):
            if index >= 100 or budget[0] <= 0:
                break
            key = _safe_text(raw_key, limit=100) if isinstance(raw_key, str) else None
            if key is None or _SENSITIVE_KEY.search(key):
                continue
            sanitized = _safe_json(raw_value, depth=depth + 1, budget=budget)
            if sanitized is not None:
                result[key] = sanitized
        return result
    return None


def _safe_features(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, str] = {}
    for index, (raw_name, raw_type) in enumerate(value.items()):
        if index >= 500:
            break
        name = _safe_text(raw_name, limit=200) if isinstance(raw_name, str) else None
        data_type = _safe_text(raw_type, limit=100)
        if name is not None and data_type is not None:
            result[name] = data_type
    return result


def _safe_feature_metadata(
    value: object, feature_names: set[str]
) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict):
        return {}
    return {
        name: {"logical_type": "date_like"}
        for name, metadata in value.items()
        if isinstance(name, str)
        and name in feature_names
        and isinstance(metadata, dict)
        and metadata.get("logical_type") == "date_like"
    }


def _safe_config(value: object) -> tuple[str | None, str | None, dict[str, Any]]:
    if not isinstance(value, dict):
        return None, None, {}
    task_type = value.get("task_type")
    task_type = _safe_text(task_type, limit=50)
    target = _safe_text(value.get("target"), limit=255)
    config: dict[str, Any] = {}
    # Image training config is a strict, secret-free contract; surface it
    # validated (never the raw stored JSON) so registry detail shows the
    # exact recorded architecture/preprocessing/splits/seed.
    raw_image = value.get("image")
    if isinstance(raw_image, dict):
        try:
            config["image"] = ImageTrainingConfig.model_validate(
                raw_image
            ).model_dump(mode="json")
        except Exception:
            pass
    for key in _CONFIG_FIELDS:
        raw = value.get(key)
        sanitized = (
            task_type if key == "task_type"
            else target if key == "target"
            else _feature_selection_execution_projection(raw)
            if key == "feature_selection_execution"
            else _feature_selection_shadow_projection(raw)
            if key == "feature_selection_shadow"
            else (
                _feature_selection_summary_projection(raw)
                or _safe_json(raw)
            )
            if key == "feature_selection"
            else _safe_json(raw)
        )
        if sanitized is not None:
            config[key] = sanitized
    return task_type, target, config


def _image_metadata_or_none(model: ModelVersion):
    """Validated image metadata for an image row, else None (incl. corrupt)."""
    if getattr(model, "modality", "tabular") != "image":
        return None
    try:
        return parse_model_metadata(model.schema_json)
    except ImageContractError:
        return None


def _artifact_metadata_fields(
    model: ModelVersion,
    task_type: str | None,
) -> dict[str, Any]:
    """Project compact persisted capabilities without opening the artifact."""
    if getattr(model, "modality", "tabular") == "image":
        # Image checkpoints are state_dict files, not tabular bundles: no
        # manifest/estimator catalog applies.  Capabilities come from the
        # validated image contract instead.
        metadata = _image_metadata_or_none(model)
        compatibility, dependency_versions = image_dependency_compatibility(
            metadata
        )
        architecture = metadata.architecture if metadata else None
        return {
            "bundle_format_version": None,
            "artifact_format_version": None,
            "manifest_schema_version": (
                metadata.schema_version if metadata else None
            ),
            "estimator_id": f"image.{architecture}" if architecture else None,
            "legacy_model_name": architecture or _safe_text(
                model.model_name, limit=100
            ),
            "supported_operations": {
                "training_operations": ["fit"],
                "inference_operations": ["predict", "predict_proba"],
                "new_row_operations": ["predict", "predict_proba"],
                "fitted_dataset_outputs": [],
            }
            if metadata
            else {
                "training_operations": [],
                "inference_operations": [],
                "new_row_operations": [],
                "fitted_dataset_outputs": [],
            },
            "output_semantics": {
                "predict": "class_label",
                "predict_proba": "class_probability",
            }
            if metadata
            else {},
            "probability_available": True if metadata else None,
            "new_row_inference": bool(metadata),
            "dependency_versions": dependency_versions,
            "dependency_compatibility": compatibility,
            "image_architecture": architecture,
            "image_class_names": list(metadata.class_names) if metadata else [],
        }
    metrics_source = model.metrics_json if isinstance(model.metrics_json, dict) else {}
    metadata = metrics_source.get("artifact_metadata")
    artifact_format_version = None
    manifest_schema_version = None
    estimator_id = None
    legacy_model_name = _safe_text(model.model_name, limit=100)
    capabilities: dict[str, Any] | None = None
    dependency_versions: dict[str, str] = {}
    output_semantics: dict[str, str] = {}
    manifest: dict[str, Any] | None = None
    spec = None
    manifest_was_persisted = isinstance(metadata, dict) and "model_manifest" in metadata
    dependency_compatibility = "unverified"

    if isinstance(metadata, dict):
        raw_format = metadata.get("artifact_format_version")
        format_supported = raw_format is None or (
            isinstance(raw_format, int)
            and not isinstance(raw_format, bool)
            and raw_format == 1
        )
        if isinstance(raw_format, int) and not isinstance(raw_format, bool) and raw_format > 0:
            artifact_format_version = raw_format
        if not format_supported:
            dependency_compatibility = "incompatible"
        if manifest_was_persisted:
            try:
                manifest = validate_model_manifest(metadata["model_manifest"])
            except ArtifactManifestError:
                manifest = None
                dependency_compatibility = "incompatible"
        if (
            manifest is not None
            and artifact_format_version == 1
            and manifest["task_type"] == task_type
        ):
            manifest_schema_version = manifest["manifest_schema_version"]
            estimator_id = manifest["estimator_id"]
            legacy_model_name = manifest["legacy_model_name"]
            capabilities = {
                "training_operations": manifest["training_operations"],
                "inference_operations": manifest["inference_operations"],
                "new_row_operations": manifest["new_row_operations"],
                "fitted_dataset_outputs": manifest["fitted_dataset_outputs"],
            }
            output_semantics = manifest["output_semantics"]
            dependency_versions = manifest["dependency_versions"]
            probability_available = manifest["probability_available"]
            new_row_inference = manifest["new_row_inference"]
            dependency_compatibility = (
                "incompatible"
                if dependency_version_mismatches(
                    manifest["dependency_versions"], dependency_version_snapshot()
                )
                else "verified"
            )
        else:
            probability_available = None
            new_row_inference = False
            if manifest_was_persisted or not format_supported:
                dependency_compatibility = "incompatible"
    else:
        probability_available = None
        new_row_inference = False

    # Older registry rows have no manifest snapshot. Their exact supervised
    # estimator remains identifiable from the task-scoped legacy name.
    if (
        capabilities is None
        and not manifest_was_persisted
        and dependency_compatibility != "incompatible"
        and task_type
        and legacy_model_name
    ):
        try:
            spec = get_estimator_spec(legacy_model_name, task_type=task_type)
        except ValueError:
            spec = None
        if spec is not None:
            estimator_id = spec.id
            legacy_model_name = spec.legacy_name
            catalog_capabilities = operation_capabilities(spec)
            capabilities = {
                "training_operations": catalog_capabilities["training_operations"],
                "inference_operations": catalog_capabilities["inference_operations"],
                "new_row_operations": catalog_capabilities["new_row_operations"],
                "fitted_dataset_outputs": catalog_capabilities["fitted_dataset_outputs"],
            }
            probability_available = catalog_capabilities["supports_probability"]
            new_row_inference = catalog_capabilities["new_row_inference"]
            output_semantics = catalog_capabilities["output_semantics"]

    if capabilities is None:
        capabilities = {
            "training_operations": [],
            "inference_operations": [],
            "new_row_operations": [],
            "fitted_dataset_outputs": [],
        }
    return {
        "bundle_format_version": artifact_format_version,
        "artifact_format_version": artifact_format_version,
        "manifest_schema_version": manifest_schema_version,
        "estimator_id": estimator_id,
        "legacy_model_name": legacy_model_name,
        "supported_operations": capabilities,
        "output_semantics": output_semantics,
        "probability_available": probability_available,
        "new_row_inference": new_row_inference,
        "dependency_versions": dependency_versions,
        "dependency_compatibility": dependency_compatibility,
    }


def _artifact_available(
    model: ModelVersion, session_id: str, run_id: str
) -> bool:
    if getattr(model, "modality", "tabular") == "image":
        # Image checkpoints live under MODEL_DIR/image/<run_id>/, never in
        # the session folder; availability is path+filename+size only
        # (SHA-256 is verified on download/load, not per listing row).
        return image_checkpoint_available(
            model, run_id, _image_metadata_or_none(model)
        )
    artifact_uri = model.artifact_uri
    if not isinstance(artifact_uri, str) or not artifact_uri:
        return False
    try:
        resolve_artifact_path(
            artifact_uri,
            artifact_label="Model artifact",
            permitted_root=settings.STORAGE_DIR / "sessions" / session_id,
        )
    except HTTPException:
        return False
    return True


def _owner_scoped_query(owner_id: str):
    return (
        select(ModelVersion, Experiment, Session, AnalysisRun)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .join(Session, Session.id == Experiment.session_id)
        .join(
            AnalysisRun,
            and_(
                AnalysisRun.id == Experiment.run_id,
                AnalysisRun.session_id == Experiment.session_id,
            ),
        )
        .where(
            Session.user_id == owner_id,
            AnalysisRun.requested_by == owner_id,
        )
    )


def _serialize_item(
    model: ModelVersion,
    experiment: Experiment,
    session: Session,
    run: AnalysisRun,
    *,
    version_count: int = 1,
) -> dict[str, Any]:
    task_type, target_column = _family_identity(experiment)
    metrics_source = model.metrics_json if isinstance(model.metrics_json, dict) else {}
    metrics = {
        key: sanitized
        for key in _METRIC_FIELDS
        if (sanitized := _safe_json(metrics_source.get(key))) is not None
    }
    execution_projection = _feature_selection_execution_projection(
        metrics_source.get("feature_selection_execution")
    )
    if execution_projection is not None:
        metrics["feature_selection_execution"] = execution_projection
    summary_projection = _feature_selection_summary_projection(
        metrics_source.get("feature_selection")
    )
    if summary_projection is not None:
        metrics["feature_selection"] = summary_projection
    shadow_projection = _feature_selection_shadow_projection(
        metrics_source.get("feature_selection_shadow")
    )
    if shadow_projection is not None:
        metrics["feature_selection_shadow"] = shadow_projection
    if getattr(model, "modality", "tabular") == "image":
        # Headline evaluation only in listings; the full per-class /
        # confusion / curve payload is on the detail response.
        evaluation = parse_image_evaluation(metrics_source)
        if evaluation is not None:
            metrics["image"] = {
                "evaluated_on": evaluation.evaluated_on,
                "accuracy": evaluation.accuracy,
                "macro_precision": evaluation.macro_precision,
                "macro_recall": evaluation.macro_recall,
                "macro_f1": evaluation.macro_f1,
                "weighted_f1": evaluation.weighted_f1,
                "loss": evaluation.loss,
                "roc_auc": evaluation.roc_auc,
                "pr_auc": evaluation.pr_auc,
                "sample_count": evaluation.sample_count,
            }
    artifact_metadata = _artifact_metadata_fields(model, task_type)
    return {
        "id": str(model.id),
        "model_name": _safe_text(model.model_name, limit=100),
        "version": model.version,
        "lifecycle_status": model.lifecycle_status,
        "modality": getattr(model, "modality", "tabular") or "tabular",
        "experiment_id": str(experiment.id),
        "experiment_name": _safe_text(experiment.name, limit=255),
        "experiment_created_at": experiment.created_at,
        "run_id": str(run.id),
        "session_id": str(session.id),
        "dataset_name": _safe_text(session.name, limit=255),
        "task_type": task_type,
        "target_column": target_column,
        "created_at": model.created_at,
        "metrics": metrics,
        "version_count": version_count,
        "artifact_available": _artifact_available(
            model, str(session.id), str(run.id)
        ),
        **artifact_metadata,
    }


def _family_identity(experiment: Experiment) -> tuple[str | None, str | None]:
    """Explicit family columns, falling back to config for legacy rows."""
    task_type = getattr(experiment, "task_type", None)
    target = getattr(experiment, "target_column", None)
    if task_type is None or target is None:
        config_task, config_target, _ = _safe_config(experiment.config_json)
        task_type = task_type if task_type is not None else config_task
        target = target if target is not None else config_target
    return task_type, target


def _model_family_rows(
    db: DBSession,
    owner_id: str,
    *,
    session_id: str,
    model_name: str | None,
    task_type: str | None,
    target_column: str | None,
):
    query = _owner_scoped_query(owner_id).where(Session.id == session_id)
    query = query.where(
        ModelVersion.model_name.is_(None)
        if model_name is None
        else ModelVersion.model_name == model_name
    )
    # SQL family filter on the explicit columns; legacy null-column
    # rows pass through to the exact Python identity check (CR2-24).
    if task_type is not None:
        query = query.where(or_(
            Experiment.task_type == task_type,
            Experiment.task_type.is_(None),
        ))
    if target_column is not None:
        query = query.where(or_(
            Experiment.target_column == target_column,
            Experiment.target_column.is_(None),
        ))
    rows = db.execute(
        query
        .order_by(ModelVersion.version.desc(), ModelVersion.created_at.desc())
        .execution_options(populate_existing=True)
    ).all()
    return [
        row
        for row in rows
        if _family_identity(row[1]) == (task_type, target_column)
    ]


def _version_counts_for_rows(
    db: DBSession,
    owner_id: str,
    rows: list[tuple[ModelVersion, Experiment, Session, AnalysisRun]],
) -> dict[tuple[str, str | None, str | None, str | None], int]:
    family_keys = {
        (
            str(session.id),
            model.model_name,
            *_family_identity(experiment),
        )
        for model, experiment, session, _run in rows
    }
    if not family_keys:
        return {}
    session_ids = {key[0] for key in family_keys}
    model_names = {key[1] for key in family_keys}
    candidates = db.execute(
        _owner_scoped_query(owner_id).where(
            Session.id.in_(session_ids),
            ModelVersion.model_name.in_(model_names),
        )
    ).all()
    counts: dict[tuple[str, str | None, str | None, str | None], int] = {}
    for model, experiment, session, _run in candidates:
        key = (
            str(session.id),
            model.model_name,
            *_family_identity(experiment),
        )
        if key in family_keys:
            counts[key] = counts.get(key, 0) + 1
    return counts


def list_model_registry(
    db: DBSession,
    owner_id: str,
    *,
    page: int = 1,
    page_size: int = 25,
    run_id: str | None = None,
    session_id: str | None = None,
    search: str | None = None,
    task_type: str | None = None,
    modality: Literal["tabular", "image"] | None = None,
    active_only: bool = False,
    sort_by: Literal["created_at", "model_name", "version"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
) -> ModelRegistryPageRead:
    base_query = _owner_scoped_query(owner_id)
    count_query = (
        select(func.count(ModelVersion.id))
        .select_from(ModelVersion)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .join(Session, Session.id == Experiment.session_id)
        .join(
            AnalysisRun,
            and_(
                AnalysisRun.id == Experiment.run_id,
                AnalysisRun.session_id == Experiment.session_id,
            ),
        )
        .where(Session.user_id == owner_id, AnalysisRun.requested_by == owner_id)
    )
    if run_id is not None:
        base_query = base_query.where(AnalysisRun.id == run_id)
        count_query = count_query.where(AnalysisRun.id == run_id)
    if session_id is not None:
        base_query = base_query.where(Session.id == session_id)
        count_query = count_query.where(Session.id == session_id)
    normalized_search = search.strip()[:100] if isinstance(search, str) and search.strip() else None
    if normalized_search:
        predicate = or_(
            ModelVersion.model_name.contains(normalized_search, autoescape=True),
            Experiment.name.contains(normalized_search, autoescape=True),
            Session.name.contains(normalized_search, autoescape=True),
        )
        base_query = base_query.where(predicate)
        count_query = count_query.where(predicate)
    if task_type:
        predicate = or_(
            Experiment.task_type == task_type,
            and_(
                Experiment.task_type.is_(None),
                Experiment.config_json["task_type"].as_string() == task_type,
            ),
        )
        base_query = base_query.where(predicate)
        count_query = count_query.where(predicate)
    if modality:
        base_query = base_query.where(ModelVersion.modality == modality)
        count_query = count_query.where(ModelVersion.modality == modality)
    if active_only:
        active_predicate = ModelVersion.lifecycle_status != "archived"
        base_query = base_query.where(active_predicate)
        count_query = count_query.where(active_predicate)

    total = int(db.scalar(count_query) or 0)
    if sort_by == "model_name":
        order = ModelVersion.model_name.asc() if sort_order == "asc" else ModelVersion.model_name.desc()
        base_query = base_query.order_by(order, ModelVersion.id.asc())
    elif sort_by == "version":
        version_order = ModelVersion.version.asc() if sort_order == "asc" else ModelVersion.version.desc()
        base_query = base_query.order_by(Experiment.id.asc(), version_order, ModelVersion.id.asc())
    else:
        created_order = ModelVersion.created_at.asc() if sort_order == "asc" else ModelVersion.created_at.desc()
        id_order = ModelVersion.id.asc() if sort_order == "asc" else ModelVersion.id.desc()
        base_query = base_query.order_by(created_order, id_order)

    rows = db.execute(base_query.offset((page - 1) * page_size).limit(page_size)).all()
    version_counts = _version_counts_for_rows(db, owner_id, rows)
    items = [
        ModelRegistryItemRead.model_validate(
            _serialize_item(
                model,
                experiment,
                session,
                run,
                version_count=version_counts.get(
                    (
                        str(session.id),
                        model.model_name,
                        *_family_identity(experiment),
                    ),
                    1,
                ),
            )
        )
        for model, experiment, session, run in rows
    ]
    total_pages = max(1, math.ceil(total / page_size))
    return ModelRegistryPageRead(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        has_more=page < total_pages,
    )


def get_model_registry_detail(
    db: DBSession,
    owner_id: str,
    model_version_id: str,
) -> ModelRegistryDetailRead | None:
    row = db.execute(
        _owner_scoped_query(owner_id).where(ModelVersion.id == model_version_id).limit(1)
    ).first()
    if row is None:
        return None
    model, experiment, session, run = row
    family_rows = _model_family_rows(
        db,
        owner_id,
        session_id=str(session.id),
        model_name=model.model_name,
        task_type=_family_identity(experiment)[0],
        target_column=_family_identity(experiment)[1],
    )
    version_count = len(family_rows)
    item = _serialize_item(
        model, experiment, session, run, version_count=version_count or 1
    )
    config_task, config_target, training_config = _safe_config(experiment.config_json)
    raw_feature_schema, raw_feature_metadata = unpack_stored_feature_schema(
        model.schema_json
    )
    feature_schema = _safe_features(raw_feature_schema)
    is_image = getattr(model, "modality", "tabular") == "image"
    image_metadata = _image_metadata_or_none(model) if is_image else None
    image_config = (
        parse_image_config(model.parameters_json, experiment.config_json)
        if is_image
        else None
    )
    image_evaluation = (
        parse_image_evaluation(model.metrics_json) if is_image else None
    )
    if is_image:
        # Bounded training summary; the full config is image_config and
        # provenance paths/secrets never ride along.
        parameters = (
            model.parameters_json
            if isinstance(model.parameters_json, dict)
            else {}
        )
        training_summary = parameters.get("image_training")
        hyperparameters = {
            "image": image_config.model_dump(mode="json")
            if image_config
            else None,
            "image_training": _safe_json(
                {
                    key: training_summary.get(key)
                    for key in (
                        "best_epoch",
                        "best_metric_name",
                        "best_metric_value",
                        "stopped_early",
                        "device",
                        "effective_batch_size",
                        "history",
                        "split_provenance",
                    )
                    if isinstance(training_summary, dict)
                    and training_summary.get(key) is not None
                }
            ),
        }
        hyperparameters = {
            key: value for key, value in hyperparameters.items() if value
        }
    else:
        hyperparameters = (
            _safe_json(model.parameters_json)
            if isinstance(_safe_json(model.parameters_json), dict)
            else {}
        )
    # The detail response uses the exact metadata persisted on this version.
    return ModelRegistryDetailRead.model_validate(
        {
            **item,
            "task_type": config_task,
            "target_column": config_target,
            "feature_schema": feature_schema,
            "feature_metadata": _safe_feature_metadata(
                raw_feature_metadata, set(feature_schema)
            ),
            "training_configuration": training_config,
            "hyperparameters": hyperparameters,
            "image_model": image_metadata,
            "image_config": image_config,
            "image_evaluation": image_evaluation,
            "versions": [
                _serialize_item(
                    version_model,
                    version_experiment,
                    version_session,
                    version_run,
                    version_count=version_count or 1,
                )
                for version_model, version_experiment, version_session, version_run
                in family_rows
            ],
        }
    )


def get_model_registry_artifact_path(
    db: DBSession,
    owner_id: str,
    model_version_id: str,
):
    row = db.execute(
        _owner_scoped_query(owner_id).where(ModelVersion.id == model_version_id).limit(1)
    ).first()
    if row is None:
        return None
    model, _experiment, session, run = row
    if getattr(model, "modality", "tabular") == "image":
        # Verified download: containment, filename, size, and SHA-256 all
        # checked; integrity failures raise ImageModelError (409) instead
        # of silently serving a tampered checkpoint.
        metadata = _image_metadata_or_none(model)
        if metadata is None:
            raise ImageModelError(
                "The registered image model metadata is invalid."
            )
        return resolve_image_checkpoint_path(model, str(run.id), metadata)
    try:
        return resolve_artifact_path(
            model.artifact_uri,
            artifact_label="Model artifact",
            permitted_root=settings.STORAGE_DIR / "sessions" / str(session.id),
        )
    except HTTPException:
        return None


class InvalidModelLifecycleTransition(ValueError):
    """Raised when a requested ModelVersion lifecycle transition is invalid."""


def _lock_model_family_session(db: DBSession, session_id: str) -> bool:
    """Serialize lifecycle changes for all model families in one dataset session.

    The family identity spans ModelVersion, Experiment, and JSON configuration,
    so it cannot be represented by a single unique index without changing the
    persisted schema. Every lifecycle transition locks this stable parent row
    before reading or updating the family, which makes concurrent requests
    serialize on PostgreSQL.
    """
    locked_session_id = db.execute(
        select(Session.id)
        .where(Session.id == session_id)
        .with_for_update()
    ).scalar_one_or_none()
    return locked_session_id is not None


def _owned_model_version_row(
    db: DBSession, owner_id: str, model_version_id: str
):
    return db.execute(
        _owner_scoped_query(owner_id)
        .where(ModelVersion.id == model_version_id)
        .execution_options(populate_existing=True)
        .limit(1)
    ).first()


def _lifecycle_item(
    model: ModelVersion,
    experiment: Experiment,
    session: Session,
    run: AnalysisRun,
    family_count: int,
) -> ModelRegistryItemRead:
    return ModelRegistryItemRead.model_validate(
        _serialize_item(
            model,
            experiment,
            session,
            run,
            version_count=max(1, family_count),
        )
    )


def _prepare_lifecycle_transition(
    db: DBSession, owner_id: str, model_version_id: str
):
    row = _owned_model_version_row(db, owner_id, model_version_id)
    if row is None:
        db.rollback()
        return None

    _model, _experiment, session, _run = row
    if not _lock_model_family_session(db, str(session.id)):
        db.rollback()
        return None

    row = _owned_model_version_row(db, owner_id, model_version_id)
    if row is None:
        db.rollback()
        return None
    model, experiment, session, run = row
    family_rows = _model_family_rows(
        db,
        owner_id,
        session_id=str(session.id),
        model_name=model.model_name,
        task_type=_family_identity(experiment)[0],
        target_column=_family_identity(experiment)[1],
    )
    return model, experiment, session, run, family_rows


def promote_model_version(
    db: DBSession, owner_id: str, model_version_id: str
) -> ModelRegistryItemRead | None:
    context = _prepare_lifecycle_transition(db, owner_id, model_version_id)
    if context is None:
        return None
    model, experiment, session, run, family_rows = context
    if model.lifecycle_status == "archived":
        db.rollback()
        raise InvalidModelLifecycleTransition(
            "Archived model versions must be restored before promotion."
        )

    for family_model, _family_experiment, _family_session, _family_run in family_rows:
        if family_model.lifecycle_status == "production":
            family_model.lifecycle_status = "candidate"
    model.lifecycle_status = "production"
    db.commit()
    db.refresh(model)
    return _lifecycle_item(model, experiment, session, run, len(family_rows))


def archive_model_version(
    db: DBSession, owner_id: str, model_version_id: str
) -> ModelRegistryItemRead | None:
    context = _prepare_lifecycle_transition(db, owner_id, model_version_id)
    if context is None:
        return None
    model, experiment, session, run, family_rows = context
    if model.lifecycle_status == "archived":
        db.rollback()
        raise InvalidModelLifecycleTransition("Model version is already archived.")

    model.lifecycle_status = "archived"
    db.commit()
    db.refresh(model)
    return _lifecycle_item(model, experiment, session, run, len(family_rows))


def restore_model_version(
    db: DBSession, owner_id: str, model_version_id: str
) -> ModelRegistryItemRead | None:
    context = _prepare_lifecycle_transition(db, owner_id, model_version_id)
    if context is None:
        return None
    model, experiment, session, run, family_rows = context
    if model.lifecycle_status != "archived":
        db.rollback()
        raise InvalidModelLifecycleTransition(
            "Only archived model versions can be restored."
        )

    model.lifecycle_status = "candidate"
    db.commit()
    db.refresh(model)
    return _lifecycle_item(model, experiment, session, run, len(family_rows))
