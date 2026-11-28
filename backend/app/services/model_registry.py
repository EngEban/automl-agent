"""Owner-scoped reads for existing model version records."""
from __future__ import annotations

import math
import re
from typing import Any, Literal

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import AnalysisRun, Experiment, ModelVersion, Session
from app.schemas.model_registry import (
    ModelRegistryDetailRead,
    ModelRegistryItemRead,
    ModelRegistryPageRead,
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
)
_CONFIG_FIELDS = frozenset({"task_type", "target", "feature_selection"})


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


def _safe_config(value: object) -> tuple[str | None, str | None, dict[str, Any]]:
    if not isinstance(value, dict):
        return None, None, {}
    task_type = value.get("task_type")
    task_type = task_type if isinstance(task_type, str) and task_type in {"classification", "regression"} else None
    target = _safe_text(value.get("target"), limit=255)
    selection = _safe_json(value.get("feature_selection"))
    config = {
        key: sanitized
        for key, raw in value.items()
        if key in _CONFIG_FIELDS
        and (sanitized := (task_type if key == "task_type" else target if key == "target" else selection)) is not None
    }
    return task_type, target, config


def _artifact_available(artifact_uri: object, session_id: str) -> bool:
    if not isinstance(artifact_uri, str) or not artifact_uri:
        return False
    try:
        resolve_artifact_path(
            artifact_uri,
            artifact_label="Model artifact",
            permitted_root=settings.STORAGE_DIR / "sessions" / session_id,
        )
    except Exception:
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


def _serialize_item(model: ModelVersion, experiment: Experiment, session: Session, run: AnalysisRun) -> dict[str, Any]:
    task_type, target_column, _ = _safe_config(experiment.config_json)
    metrics_source = model.metrics_json if isinstance(model.metrics_json, dict) else {}
    metrics = {
        key: sanitized
        for key in _METRIC_FIELDS
        if (sanitized := _safe_json(metrics_source.get(key))) is not None
    }
    return {
        "id": str(model.id),
        "model_name": _safe_text(model.model_name, limit=100),
        "version": model.version,
        "lifecycle_status": model.lifecycle_status,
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
        "artifact_available": _artifact_available(model.artifact_uri, str(session.id)),
        # Bundle format is not stored outside the serialized file. Do not load
        # a pickle merely to infer it for a metadata-only registry response.
        "bundle_format_version": None,
    }


def list_model_registry(
    db: DBSession,
    owner_id: str,
    *,
    page: int = 1,
    page_size: int = 25,
    run_id: str | None = None,
    search: str | None = None,
    task_type: str | None = None,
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
        predicate = Experiment.config_json["task_type"].as_string() == task_type
        base_query = base_query.where(predicate)
        count_query = count_query.where(predicate)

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
    items = [
        ModelRegistryItemRead.model_validate(_serialize_item(model, experiment, session, run))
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
    item = _serialize_item(model, experiment, session, run)
    config_task, config_target, training_config = _safe_config(experiment.config_json)
    # The detail response uses the exact metadata persisted on this version.
    return ModelRegistryDetailRead.model_validate(
        {
            **item,
            "task_type": config_task,
            "target_column": config_target,
            "feature_schema": _safe_features(model.schema_json),
            "training_configuration": training_config,
            "hyperparameters": _safe_json(model.parameters_json)
            if isinstance(_safe_json(model.parameters_json), dict)
            else {},
        }
    )
