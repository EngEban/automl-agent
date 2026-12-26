"""Owner-scoped, paginated reads for persisted analysis runs."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import math
from typing import Any, Literal

from sqlalchemy import String, and_, asc, case, cast, desc, func, or_, select
from sqlalchemy.orm import Session as DBSession

from app.core.run_lifecycle import ACTIVE_RUN_STATUSES, TERMINAL_RUN_STATUSES
from app.db.models import AnalysisRun, Artifact, Session as SessionModel
from app.schemas.execution_configuration import TargetlessExecutionResultRead
from app.services.dimensionality_reduction_visualization import diagnostic_view
from app.services.composition_history import composition_snapshot, composition_summary
from app.services.run_public_view import public_agent_response, public_stage
from app.services.run_replay import can_rerun_run
from app.services.run_service import provider_attributions_from_config

RunHistorySort = Literal["created_at", "updated_at"]
RunHistoryOrder = Literal["asc", "desc"]
_ALLOWED_STATUSES = ACTIVE_RUN_STATUSES | TERMINAL_RUN_STATUSES
_MAX_PAGE = 1_000_000
_MAX_PAGE_SIZE = 100
_MAX_SEARCH_LENGTH = 100
_TASK_TYPES = {"classification", "regression", "clustering", "anomaly_detection", "dimensionality_reduction", "targetless_composition", "image_classification"}


def _safe_error_summary(status: str, raw_response: Any) -> str | None:
    if status not in {"failed", "partially_completed"}:
        return None
    response = public_agent_response(raw_response, status)
    if response is None:
        return (
            "The run could not be completed. Review the run details and try again."
            if status == "failed"
            else "The run partially completed. Review the available results."
        )
    return response.summary


def _public_user_response(raw_response: Any, status: str) -> dict[str, Any] | None:
    response = public_agent_response(raw_response, status)
    return response.model_dump(mode="json") if response is not None else None


def _operation_metadata(config_json: Any, session_task_type: str | None) -> dict[str, str | None]:
    config = config_json if isinstance(config_json, dict) else {}
    kind = config.get("execution_kind")
    agent_targetless = config.get("agent_targetless_execution")
    if isinstance(agent_targetless, dict) and agent_targetless.get("task_type") in {
        "clustering", "anomaly_detection", "dimensionality_reduction"
    }:
        return {
            "operation_kind": "agent_targetless",
            "task_type": str(agent_targetless["task_type"]),
            "estimator_id": str(agent_targetless["estimator_id"]) if isinstance(agent_targetless.get("estimator_id"), str) else None,
        }
    execution = config.get("execution_configuration")
    execution = execution if isinstance(execution, dict) else {}
    if kind == "targetless" and execution.get("operation_kind") == "targetless_composition":
        return {"operation_kind": "targetless_composition", "task_type": "targetless_composition", "estimator_id": None}
    if kind == "targetless":
        return {
            "operation_kind": "targetless",
            "task_type": str(execution.get("task_type") or "clustering"),
            "estimator_id": str(execution["estimator_id"]) if isinstance(execution.get("estimator_id"), str) else None,
        }
    if kind == "image_classification":
        image = config.get("image")
        image = image if isinstance(image, dict) else {}
        architecture = image.get("architecture")
        return {
            "operation_kind": "image_classification",
            "task_type": "image_classification",
            "estimator_id": architecture if isinstance(architecture, str) else None,
        }
    if kind == "standard_automl":
        return {
            "operation_kind": "standard_automl",
            "task_type": str(execution.get("task_type") or session_task_type or "supervised"),
            "estimator_id": None,
        }
    return {"operation_kind": "agent", "task_type": session_task_type, "estimator_id": None}


def _public_dr_summary(config_json: Any, attachments: dict[str, str]) -> dict[str, Any] | None:
    config = config_json if isinstance(config_json, dict) else {}
    raw = config.get("targetless_result")
    if not isinstance(raw, dict) or raw.get("task_type") != "dimensionality_reduction":
        return None
    try:
        result = TargetlessExecutionResultRead.model_validate(raw)
    except (TypeError, ValueError):
        return None
    summary = result.dimensionality_reduction_summary
    if summary is None:
        return None
    return {
        "estimator_name": result.estimator_name,
        "fitted_row_count": summary.fitted_row_count,
        "raw_selected_feature_count": summary.raw_selected_feature_count,
        "prepared_feature_count": summary.prepared_feature_count,
        "output_component_count": summary.output_component_count,
        "output_component_names": summary.output_feature_names_preview[:50],
        "diagnostics": diagnostic_view(result.estimator_id, summary.estimator_statistics),
        "duration_seconds": summary.execution_duration_seconds,
        "warnings": [value[:400] for value in result.warnings[:20]],
        "resource_usage": dict(list(result.resource_usage.items())[:40]),
        "model_artifact_id": result.model_artifact_id,
        "result_artifact_id": result.result_artifact_id,
        "report_artifact_id": attachments.get("report"),
        "notebook_artifact_id": attachments.get("notebook"),
    }


def _public_anomaly_summary(config_json: Any) -> dict[str, Any] | None:
    config = config_json if isinstance(config_json, dict) else {}
    result = config.get("targetless_result")
    if not isinstance(result, dict) or result.get("task_type") != "anomaly_detection":
        return None
    summary = result.get("anomaly_summary")
    if not isinstance(summary, dict):
        return None
    output: dict[str, Any] = {}
    for key in ("processed_rows", "detected_anomaly_count", "inlier_count"):
        value = summary.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            output[key] = value
    percentage = summary.get("anomaly_percentage")
    if isinstance(percentage, (int, float)) and not isinstance(percentage, bool) and math.isfinite(float(percentage)):
        output["anomaly_percentage"] = float(percentage)
    distribution = summary.get("normal_anomalous_distribution")
    if isinstance(distribution, dict):
        output["normal_anomalous_distribution"] = {
            key: value for key, value in distribution.items()
            if key in {"inlier", "anomaly"} and isinstance(value, int) and not isinstance(value, bool) and value >= 0
        }
    for key in ("raw_score_method", "raw_score_direction"):
        value = summary.get(key)
        if isinstance(value, str) and len(value) <= 80:
            output[key] = value
    threshold = summary.get("threshold")
    if isinstance(threshold, dict):
        safe_threshold = {
            key: value for key, value in threshold.items()
            if key in {"available", "raw_threshold", "anomaly_score_threshold", "threshold_method", "threshold_source", "raw_score_method", "decision_rule"}
            and (isinstance(value, (str, bool)) or isinstance(value, (int, float)) and math.isfinite(float(value)))
        }
        output["threshold"] = safe_threshold
    quantiles = summary.get("anomaly_score_quantiles")
    if isinstance(quantiles, dict):
        output["anomaly_score_quantiles"] = {
            str(key)[:20]: float(value) for key, value in list(quantiles.items())[:12]
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
    return output or None


def _search_pattern(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def list_run_history(
    db: DBSession,
    *,
    owner_id: str,
    page: int = 1,
    page_size: int = 25,
    status: str | None = None,
    task_type: str | None = None,
    has_targetless_model: bool = False,
    run_id: str | None = None,
    session_id: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    tz_offset_minutes: int = 0,
    search: str | None = None,
    sort_by: RunHistorySort = "created_at",
    sort_order: RunHistoryOrder = "desc",
) -> dict[str, Any]:
    """Query one bounded page with the total count and stable ordering."""
    if not 1 <= page <= _MAX_PAGE:
        raise ValueError("Invalid page")
    if not 1 <= page_size <= _MAX_PAGE_SIZE:
        raise ValueError("Invalid page size")
    if status is not None and status not in _ALLOWED_STATUSES:
        raise ValueError("Invalid run status")
    if task_type is not None and task_type not in _TASK_TYPES:
        raise ValueError("Invalid task type")
    if date_from is not None and date_to is not None and date_from > date_to:
        raise ValueError("Invalid date range")
    if not -14 * 60 <= tz_offset_minutes <= 14 * 60:
        raise ValueError("Invalid timezone offset")
    # CR4-28: date bounds are the caller's local calendar days. The
    # client sends its UTC offset so "today" is not silently UTC.
    local_tz = timezone(timedelta(minutes=tz_offset_minutes))
    if sort_by not in {"created_at", "updated_at"} or sort_order not in {"asc", "desc"}:
        raise ValueError("Invalid sort option")
    if search is not None and len(search) > _MAX_SEARCH_LENGTH:
        raise ValueError("Invalid search")

    owner = str(owner_id)
    ownership_join = and_(
        SessionModel.id == AnalysisRun.session_id,
        SessionModel.user_id == AnalysisRun.requested_by,
    )
    filters = [AnalysisRun.requested_by == owner]
    if status is not None:
        filters.append(AnalysisRun.status == status)
    if run_id is not None:
        filters.append(AnalysisRun.id == run_id)
    if session_id is not None:
        filters.append(AnalysisRun.session_id == session_id)
    if has_targetless_model:
        filters.append(AnalysisRun.config_json["targetless_result"]["model_artifact_id"].as_string().is_not(None))
    if task_type is not None:
        config = AnalysisRun.config_json
        kind = config["execution_kind"].as_string()
        agent_task = config["agent_targetless_execution"]["task_type"].as_string()
        execution_task = config["execution_configuration"]["task_type"].as_string()
        resolved_task = case(
            (and_(kind == "targetless", config["execution_configuration"]["operation_kind"].as_string() == "targetless_composition"), "targetless_composition"),
            (agent_task.in_(["clustering", "anomaly_detection", "dimensionality_reduction"]), agent_task),
            (kind == "targetless", func.coalesce(execution_task, "clustering")),
            (kind == "image_classification", "image_classification"),
            (kind == "standard_automl", func.coalesce(execution_task, SessionModel.task_type, "supervised")),
            else_=SessionModel.task_type,
        )
        filters.append(resolved_task == task_type)
    if date_from is not None:
        filters.append(
            AnalysisRun.created_at
            >= datetime.combine(date_from, time.min, tzinfo=local_tz).astimezone(timezone.utc)
        )
    if date_to is not None:
        filters.append(
            AnalysisRun.created_at
            <= datetime.combine(date_to, time.max, tzinfo=local_tz).astimezone(timezone.utc)
        )
    normalized_search = search.strip() if search is not None else ""
    if normalized_search:
        pattern = _search_pattern(normalized_search)
        filters.append(
            or_(
                SessionModel.name.ilike(pattern, escape="\\"),
                cast(AnalysisRun.id, String).ilike(pattern, escape="\\"),
            )
        )

    count_statement = (
        select(func.count(AnalysisRun.id))
        .select_from(AnalysisRun)
        .join(SessionModel, ownership_join)
        .where(*filters)
    )
    total = int(db.scalar(count_statement) or 0)

    sort_column = AnalysisRun.created_at if sort_by == "created_at" else AnalysisRun.updated_at
    primary_order = desc if sort_order == "desc" else asc
    statement = (
        select(
            AnalysisRun.id,
            AnalysisRun.session_id,
            SessionModel.name,
            AnalysisRun.status,
            AnalysisRun.progress_percent,
            SessionModel.task_type,
            SessionModel.target_column,
            AnalysisRun.created_at,
            AnalysisRun.updated_at,
            AnalysisRun.started_at,
            AnalysisRun.finished_at,
            AnalysisRun.current_step,
            AnalysisRun.config_json,
            AnalysisRun.user_response_json,
            SessionModel.archived_at,
        )
        .join(SessionModel, ownership_join)
        .where(*filters)
        .order_by(primary_order(sort_column), primary_order(AnalysisRun.id))
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    rows = db.execute(statement).all()
    dr_runs = {str(row.id): str(row.session_id) for row in rows
               if _operation_metadata(row.config_json, row.task_type).get("task_type") == "dimensionality_reduction"}
    attachments: dict[str, dict[str, str]] = {}
    composite_runs = {str(row.id): str(row.session_id) for row in rows
                      if composition_snapshot(row.config_json, row.id, row.session_id)}
    composite_artifacts = {}
    if composite_runs:
        deliverables: dict[tuple[str, str], list[str]] = {}
        for artifact in db.scalars(select(Artifact).where(
            Artifact.session_id.in_(set(composite_runs.values())),
            Artifact.meta["run_id"].as_string().in_(list(composite_runs)),
            Artifact.artifact_type.in_(["targetless_model", "targetless_result", "report", "notebook"]),
        )).all():
            meta = artifact.meta or {}
            rid = meta.get("run_id")
            if composite_runs.get(rid) != str(artifact.session_id):
                continue
            composite_artifacts[str(artifact.id)] = artifact
            if artifact.artifact_type in {"report", "notebook"}:
                deliverables.setdefault((rid, artifact.artifact_type), []).append(str(artifact.id))
        for (rid, kind), ids in deliverables.items():
            if len(ids) == 1:
                attachments.setdefault(rid, {})[kind] = ids[0]
    if dr_runs:
        recorded_ids = {}
        for row in rows:
            config = row.config_json if isinstance(row.config_json, dict) else {}
            result = config.get("targetless_result")
            metadata = result.get("execution_metadata") if isinstance(result, dict) else None
            if isinstance(metadata, dict):
                for kind in ("report", "notebook"):
                    recorded_ids[(str(row.id), kind)] = metadata.get(f"{kind}_artifact_id")
        candidates: dict[tuple[str, str], list[str]] = {}
        for artifact_id, artifact_session_id, raw_meta in db.execute(select(Artifact.id, Artifact.session_id, Artifact.meta).where(
            Artifact.session_id.in_(set(dr_runs.values())), Artifact.artifact_type.in_(["report", "notebook"]),
            Artifact.meta["run_id"].as_string().in_(list(dr_runs)),
        )):
            meta = raw_meta if isinstance(raw_meta, dict) else {}
            run_id = meta.get("run_id")
            kind = {"dimensionality_reduction_report": "report",
                    "dimensionality_reduction_reproduction_notebook": "notebook"}.get(meta.get("artifact_kind"))
            if kind and run_id in dr_runs and dr_runs[run_id] == str(artifact_session_id):
                candidates.setdefault((run_id, kind), []).append(str(artifact_id))
        for (run_id, kind), ids in candidates.items():
            recorded = recorded_ids.get((run_id, kind))
            selected = recorded if recorded in ids else ids[0] if len(ids) == 1 else None
            if selected is not None:
                attachments.setdefault(run_id, {})[kind] = selected
    page_session_ids = {str(row.session_id) for row in rows}
    active_session_ids = set()
    if page_session_ids:
        active_session_ids = {
            str(session_id)
            for session_id in db.scalars(
                select(AnalysisRun.session_id)
                .where(
                    AnalysisRun.requested_by == owner,
                    AnalysisRun.session_id.in_(page_session_ids),
                    AnalysisRun.status.in_(ACTIVE_RUN_STATUSES),
                )
                .distinct()
            ).all()
        }
    total_pages = (total + page_size - 1) // page_size
    return {
        "items": [
            {
                "id": str(run_id),
                "session_id": str(session_id),
                "dataset_name": dataset_name,
                "session_archived": archived_at is not None,
                "status": str(run_status),
                "progress_percent": int(progress_percent or 0),
                **_operation_metadata(config_json, task_type),
                "anomaly_summary": _public_anomaly_summary(config_json),
                "dimensionality_reduction_summary": _public_dr_summary(config_json, attachments.get(str(run_id), {})),
                "composition_summary": composition_summary(config_json, run_id, session_id, run_status,
                                                           composite_artifacts, attachments.get(str(run_id), {}))
                if str(run_id) in composite_runs else None,
                "target_column": target_column,
                "created_at": created_at,
                "updated_at": updated_at,
                "started_at": started_at,
                "finished_at": finished_at,
                "current_step": public_stage(current_step),
                "error_summary": _safe_error_summary(run_status, user_response_json),
                "can_rerun": (
                    can_rerun_run(str(run_status), config_json)
                    and archived_at is None
                    and str(session_id) not in active_session_ids
                ),
                "user_response": _public_user_response(user_response_json, str(run_status)),
                "provider_attributions": provider_attributions_from_config(config_json),
            }
            for (
                run_id,
                session_id,
                dataset_name,
                run_status,
                progress_percent,
                task_type,
                target_column,
                created_at,
                updated_at,
                started_at,
                finished_at,
                current_step,
                config_json,
                user_response_json,
                archived_at,
            ) in rows
        ],
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "has_next": page < total_pages,
        "has_previous": page > 1,
    }
