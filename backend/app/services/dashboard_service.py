"""Bounded, owner-scoped dashboard aggregates and recent records."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session as DBSession

from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.db.models import (
    AnalysisRun,
    Experiment,
    ModelVersion,
    RunEvent,
    Session as SessionModel,
)

_RUN_STATUSES = (
    "queued",
    "running",
    "cancelling",
    "awaiting_input",
    "awaiting_approval",
    "succeeded",
    "partially_completed",
    "failed",
    "cancelled",
)
_ACTIVITY_TITLES = {
    "run.created": "Analysis queued",
    "run.queued": "Analysis queued",
    "run.started": "Analysis started",
    "run.awaiting_input": "Analysis needs input",
    "run.awaiting_approval": "Analysis awaiting approval",
    "run.cancellation_requested": "Cancellation requested",
    "run.succeeded": "Analysis completed",
    "run.partially_completed": "Analysis partially completed",
    "run.failed": "Analysis failed",
    "run.cancelled": "Analysis cancelled",
}


def _timestamp_key(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def get_dashboard_summary(
    db: DBSession,
    *,
    user_id: str,
    activity_limit: int = 10,
) -> dict[str, Any]:
    """Return counts and at most ``activity_limit`` owner-visible records.

    Counts run in SQL. Recent rows are bounded before being combined, and run
    events are joined through their owning run and session. Event messages and
    payloads are deliberately omitted from the dashboard response.
    """
    if not 1 <= activity_limit <= 20:
        raise ValueError("activity_limit must be between 1 and 20")

    owner_id = str(user_id)
    datasets_total = db.scalar(
        select(func.count(SessionModel.id)).where(SessionModel.user_id == owner_id)
    ) or 0
    datasets_by_modality = {"tabular": 0, "image": 0}
    for modality, count in db.execute(
        select(SessionModel.modality, func.count(SessionModel.id))
        .where(SessionModel.user_id == owner_id)
        .group_by(SessionModel.modality)
    ):
        datasets_by_modality[str(modality or "tabular")] = int(count)

    grouped_statuses = db.execute(
        select(AnalysisRun.status, func.count(AnalysisRun.id))
        .where(AnalysisRun.requested_by == owner_id)
        .group_by(AnalysisRun.status)
    )
    status_counts = {status: 0 for status in _RUN_STATUSES}
    status_counts["unknown"] = 0
    runs_total = 0
    for status, count in grouped_statuses:
        count = int(count)
        runs_total += count
        normalized_status = str(status).lower()
        key = normalized_status if normalized_status in status_counts else "unknown"
        status_counts[key] += count

    models_total = db.scalar(
        select(func.count(ModelVersion.id))
        .join(Experiment, Experiment.id == ModelVersion.experiment_id)
        .join(
            AnalysisRun,
            and_(
                AnalysisRun.id == Experiment.run_id,
                AnalysisRun.session_id == Experiment.session_id,
            ),
        )
        .where(AnalysisRun.requested_by == owner_id)
    ) or 0

    recent_sessions = db.execute(
        select(SessionModel.id, SessionModel.name, SessionModel.created_at, SessionModel.modality)
        .where(SessionModel.user_id == owner_id)
        .order_by(SessionModel.created_at.desc(), SessionModel.id.desc())
        .limit(activity_limit)
    ).all()

    recent_events = db.execute(
        select(RunEvent, SessionModel.name, SessionModel.modality)
        .join(AnalysisRun, AnalysisRun.id == RunEvent.run_id)
        .join(
            SessionModel,
            and_(
                SessionModel.id == AnalysisRun.session_id,
                SessionModel.user_id == AnalysisRun.requested_by,
            ),
        )
        .where(
            AnalysisRun.requested_by == owner_id,
            RunEvent.event_type.in_(tuple(_ACTIVITY_TITLES)),
        )
        .order_by(RunEvent.created_at.desc(), RunEvent.id.desc())
        .limit(activity_limit)
    ).all()

    recent_models = db.execute(
        select(ModelVersion.id, ModelVersion.model_name, ModelVersion.created_at, ModelVersion.modality)
        .join(Experiment, Experiment.id == ModelVersion.experiment_id)
        .join(
            AnalysisRun,
            and_(
                AnalysisRun.id == Experiment.run_id,
                AnalysisRun.session_id == Experiment.session_id,
            ),
        )
        .where(AnalysisRun.requested_by == owner_id)
        .order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc())
        .limit(activity_limit)
    ).all()

    activity: list[dict[str, Any]] = [
        {
            "id": str(session_id),
            "kind": "dataset",
            "title": "Dataset session created",
            "detail": name,
            "created_at": created_at,
            "modality": modality or "tabular",
        }
        for session_id, name, created_at, modality in recent_sessions
    ]
    activity.extend(
        {
            "id": str(event.id),
            "kind": "run",
            "title": _ACTIVITY_TITLES[event.event_type],
            "detail": session_name,
            "created_at": event.created_at,
            "modality": modality or "tabular",
        }
        for event, session_name, modality in recent_events
    )
    activity.extend(
        {
            "id": str(model_id),
            "kind": "model",
            "title": "Model version registered",
            "detail": model_name,
            "created_at": created_at,
            "modality": modality or "tabular",
        }
        for model_id, model_name, created_at, modality in recent_models
    )
    activity.sort(
        key=lambda item: (_timestamp_key(item["created_at"]), item["id"]),
        reverse=True,
    )

    recent_runs = db.execute(
        select(
            AnalysisRun.id,
            AnalysisRun.session_id,
            SessionModel.name,
            SessionModel.modality,
            AnalysisRun.status,
            AnalysisRun.progress_percent,
            AnalysisRun.created_at,
            AnalysisRun.updated_at,
        )
        .join(
            SessionModel,
            and_(
                SessionModel.id == AnalysisRun.session_id,
                SessionModel.user_id == AnalysisRun.requested_by,
            ),
        )
        .where(AnalysisRun.requested_by == owner_id)
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(5)
    ).all()

    return {
        "datasets_total": int(datasets_total),
        "datasets_by_modality": datasets_by_modality,
        "runs_total": runs_total,
        "runs_completed": status_counts["succeeded"] + status_counts["partially_completed"],
        "runs_failed": status_counts["failed"],
        "runs_active": sum(status_counts[status] for status in ACTIVE_RUN_STATUSES),
        "run_status_counts": status_counts,
        "models_total": int(models_total),
        "activity": activity[:activity_limit],
        "recent_runs": [
            {
                "id": str(run_id),
                "session_id": str(session_id),
                "session_name": session_name,
                "status": str(status),
                "progress_percent": int(progress_percent or 0),
                "created_at": created_at,
                "updated_at": updated_at,
                "modality": modality or "tabular",
            }
            for (
                run_id,
                session_id,
                session_name,
                modality,
                status,
                progress_percent,
                created_at,
                updated_at,
            ) in recent_runs
        ],
    }
