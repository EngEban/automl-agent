from __future__ import annotations
import logging
import uuid
from typing import Annotated
from fastapi import APIRouter, Header, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError

from app.api.deps import DB, CurrentUser
from app.db import crud
from app.schemas.chat import ChatRequest, MessageRead
from app.services.run_service import emit_event
from app.services.run_public_view import to_public_chat_messages
from app.services.execution_provenance import new_execution_provenance
from app.services.account_service import AccountServiceError, lock_active_user
from app.config.settings import settings
from app.tasks.agent_tasks import run_agent_task

logger = logging.getLogger(__name__)
router = APIRouter()


def lock_active_session_for_new_analysis(db, session_id: str, user_id: str):
    """Serialize new run creation with Dataset archive and permanent deletion."""
    session = crud.get_session_for_update(db, session_id)
    if session is None or str(session.user_id) != str(user_id):
        raise HTTPException(404, "Session not found")
    if session.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before starting a new analysis.",
        )
    return session

class TaskAcceptedResponse(BaseModel):
    run_id: str
    status: str = "queued"
    status_url: str


def _chat_request_matches(existing, session_id: str, payload: ChatRequest) -> bool:
    raw_config = getattr(existing, "config_json", None)
    config = raw_config if isinstance(raw_config, dict) else {}
    options = (
        payload.analysis_options.model_dump(exclude_none=True)
        if payload.analysis_options
        else {}
    )
    return (
        str(getattr(existing, "session_id", session_id)) == str(session_id)
        and config.get("execution_kind") == "agent"
        and config.get("message") == payload.message
        and config.get("mode") == payload.mode
        and config.get("analysis_options", {}) == options
        and config.get("report_mode", "standard") == (payload.report_mode or "standard")
    )

@router.post("/{session_id}", response_model=TaskAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
def send_message(
    session_id: str,
    payload: ChatRequest,
    db: DB,
    current_user: CurrentUser,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=255),
):
    """Enqueue the agent run and return 202 immediately."""
    try:
        lock_active_user(db, str(current_user.id))
    except AccountServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
    session = lock_active_session_for_new_analysis(db, session_id, str(current_user.id))

    orphaned_runs = crud.reconcile_orphaned_queued_runs(
        db,
        session_id,
        str(current_user.id),
    )
    for orphaned in orphaned_runs:
        emit_event(
            db,
            orphaned.id,
            "run.failed",
            step="dispatch",
            progress=int(orphaned.progress_percent or 0),
            message="The run was never dispatched to Celery.",
            payload={"error_code": "task_dispatch_failed"},
        )
        crud.update_session(db, session_id, status="failed")

    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip()
        if not idempotency_key:
            raise HTTPException(400, "Idempotency-Key cannot be blank")
        existing = crud.get_run_by_idempotency_key(
            db,
            str(current_user.id),
            idempotency_key,
        )
        if existing is not None:
            if not _chat_request_matches(existing, session_id, payload):
                raise HTTPException(
                    status_code=409,
                    detail="This idempotency key was already used for a different run request.",
                )
            return TaskAcceptedResponse(
                run_id=existing.id,
                status=existing.status,
                status_url=f"/api/runs/{existing.id}",
            )

    active_run = crud.get_active_run_for_session(
        db,
        session_id,
        str(current_user.id),
    )
    if active_run is not None:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "An analysis is already active for this session.",
                "run_id": active_run.id,
                "status_url": f"/api/runs/{active_run.id}",
            },
        )

    from app.services.session_service import (
        DatasetQuotaExceeded,
        assert_storage_headroom,
    )

    try:
        assert_storage_headroom(db, str(current_user.id))
    except DatasetQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    if crud.count_active_runs_for_user(db, str(current_user.id)) >= settings.MAX_ACTIVE_RUNS_PER_USER:
        raise HTTPException(
            status_code=429,
            detail="Too many active analysis runs. Wait for one to finish or cancel it.",
        )

    try:
        run_id = str(uuid.uuid4())
        run = crud.create_run(
            db,
            id=run_id,
            session_id=session_id,
            requested_by=current_user.id,
            status="queued",
            idempotency_key=idempotency_key,
            task_id=run_id,
            config_json={
                "execution_kind": "agent",
                "message": payload.message,
                "mode": payload.mode,
                "analysis_options": (
                    payload.analysis_options.model_dump(exclude_none=True)
                    if payload.analysis_options
                    else {}
                ),
                "report_mode": payload.report_mode or "standard",
                "execution_provenance": new_execution_provenance(
                    run_id=run_id,
                    session_id=session.id,
                    origin="agent",
                    execution_provider_required=True,
                ),
            },
        )
    except IntegrityError:
        db.rollback()
        if idempotency_key is not None:
            existing = crud.get_run_by_idempotency_key(
                db,
                str(current_user.id),
                idempotency_key,
            )
            if existing is not None:
                if not _chat_request_matches(existing, session_id, payload):
                    raise HTTPException(
                        status_code=409,
                        detail="This idempotency key was already used for a different run request.",
                    ) from None
                return TaskAcceptedResponse(
                    run_id=existing.id,
                    status=existing.status,
                    status_url=f"/api/runs/{existing.id}",
                )
        raise HTTPException(status_code=409, detail="Duplicate run request") from None

    try:
        emit_event(
            db,
            run.id,
            "run.created",
            step="created",
            progress=0,
            message="Analysis run created.",
            payload={"mode": payload.mode},
        )
        emit_event(
            db,
            run.id,
            "run.queued",
            step="queued",
            progress=0,
            message="Analysis run queued.",
            payload={"mode": payload.mode},
        )
        run_agent_task.apply_async(
            args=[
                run.id,
                session_id,
                payload.message,
                payload.mode,
                payload.analysis_options.model_dump(exclude_none=True)
                if payload.analysis_options
                else {},
                payload.report_mode or "standard",
            ],
            task_id=run.id,
        )
    except Exception:
        logger.exception("Analysis task could not be queued (run_id=%s)", run.id)
        raise HTTPException(
            status_code=503,
            detail="The run remains queued and can be safely dispatched again.",
        ) from None

    return TaskAcceptedResponse(
        run_id=run.id,
        status_url=f"/api/runs/{run.id}"
    )

@router.get("/{session_id}/messages", response_model=list[MessageRead])
def list_messages(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=200)] = 200,
    before: Annotated[str | None, Query(max_length=36)] = None,
):
    """Newest ``limit`` messages, chronological; ``before`` pages older."""
    session = crud.get_session(db, session_id)
    if session is None or session.user_id != current_user.id:
        raise HTTPException(404, "Session not found")
    before_id = None
    if before is not None:
        try:
            before_id = str(uuid.UUID(before.strip()))
        except (ValueError, AttributeError, TypeError):
            raise HTTPException(400, "Invalid message cursor") from None
    rows = crud.list_messages(db, session_id, limit=limit, before_id=before_id)
    return to_public_chat_messages(rows)
