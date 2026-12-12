"""Owner-scoped, paginated reads for persisted analysis runs."""
from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Any, Literal

from sqlalchemy import String, and_, asc, cast, desc, func, or_, select
from sqlalchemy.orm import Session as DBSession

from app.core.run_lifecycle import ACTIVE_RUN_STATUSES, TERMINAL_RUN_STATUSES
from app.db.models import AnalysisRun, Session as SessionModel
from app.services.run_public_view import public_agent_response, public_stage
from app.services.run_replay import can_rerun_run
from app.services.run_service import provider_attributions_from_config

RunHistorySort = Literal["created_at", "updated_at"]
RunHistoryOrder = Literal["asc", "desc"]
_ALLOWED_STATUSES = ACTIVE_RUN_STATUSES | TERMINAL_RUN_STATUSES
_MAX_PAGE = 1_000_000
_MAX_PAGE_SIZE = 100
_MAX_SEARCH_LENGTH = 100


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
    date_from: date | None = None,
    date_to: date | None = None,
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
    if date_from is not None and date_to is not None and date_from > date_to:
        raise ValueError("Invalid date range")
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
    if date_from is not None:
        filters.append(
            AnalysisRun.created_at
            >= datetime.combine(date_from, time.min, tzinfo=timezone.utc)
        )
    if date_to is not None:
        filters.append(
            AnalysisRun.created_at
            <= datetime.combine(date_to, time.max, tzinfo=timezone.utc)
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
                "status": str(run_status),
                "progress_percent": int(progress_percent or 0),
                "task_type": task_type,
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
