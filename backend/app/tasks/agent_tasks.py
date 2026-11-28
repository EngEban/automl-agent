from __future__ import annotations

import asyncio
import logging
import uuid

from celery.exceptions import Retry

from app.agents.pipeline_agent.agent import run_agent
from app.core.run_lifecycle import TERMINAL_RUN_STATUSES
from app.db.crud import get_run, get_session
from app.db.session import SessionLocal
from app.services.provider_runtime import ProviderRuntimeError, resolve_assigned_provider
from app.services.run_lease import RunExecutionLease
from app.services.run_service import claim_run, emit_event
from app.worker.worker import celery_app

logger = logging.getLogger(__name__)


class AgentExecutionFailed(RuntimeError):
    """The Pipeline Agent completed with an application-level failure."""


def _session_status_for_run(run_status: str) -> str:
    """Translate a persisted run status to the corresponding session status."""
    if run_status in {"succeeded", "partially_completed"}:
        return "completed"
    if run_status == "cancelled":
        return "cancelled"
    if run_status in {"awaiting_input", "awaiting_approval"}:
        return "waiting"
    if run_status == "failed":
        return "failed"
    return "failed"


@celery_app.task(name="run_agent_task")
def run_agent_task(
    run_id: str,
    session_id: str,
    user_message: str,
    mode: str = "simple",
    analysis_options: dict | None = None,
):
    """Run one queued AnalysisRun; duplicate Celery deliveries do no work."""
    db = SessionLocal()
    ownership_verified = False
    owner_id: str | None = None
    failure_event_emitted = False
    execution_claimed = False
    lease: RunExecutionLease | None = None

    try:
        run = get_run(db, run_id)
        if run is None:
            raise AgentExecutionFailed("Analysis run not found.")

        session = get_session(db, session_id)
        if (
            session is None
            or str(run.session_id) != str(session_id)
            or str(run.requested_by) != str(session.user_id)
        ):
            raise PermissionError(
                "Analysis run does not belong to the selected session owner."
            )

        # Do not update either record in the exception handler until this check
        # has succeeded. This prevents an invalid session_id from changing the
        # status of another user's session.
        owner_id = str(run.requested_by)
        ownership_verified = True

        if run.status != "queued":
            if run.status == "failed":
                raise AgentExecutionFailed("Analysis run had already failed.")
            if run.status == "succeeded":
                return {"status": "completed", "run_id": run_id}
            if run.status == "partially_completed":
                return {"status": "partial_success", "run_id": run_id}
            if run.status == "cancelled":
                return {"status": "cancelled", "run_id": run_id}
            return {"status": "already_running", "run_id": run_id}

        attempt_id = uuid.uuid4().hex
        lease = RunExecutionLease(run_id, run.task_id or run.id, attempt_id)
        if not lease.acquire():
            return {"status": "already_running", "run_id": run_id}

        run, claimed = claim_run(
            db,
            run_id,
            execution_attempt_id=attempt_id,
        )
        if run is None:
            raise AgentExecutionFailed("Analysis run could not be loaded.")

        if not claimed:
            lease.close()
            if run.status == "failed":
                raise AgentExecutionFailed("Analysis run had already failed.")
            if run.status == "succeeded":
                return {"status": "completed", "run_id": run_id}
            if run.status == "partially_completed":
                return {"status": "partial_success", "run_id": run_id}
            if run.status == "cancelled":
                return {"status": "cancelled", "run_id": run_id}
            return {"status": "already_running", "run_id": run_id}

        execution_claimed = True
        lease.start_heartbeat()

        session = get_session(db, session_id)
        if session is None or str(session.user_id) != owner_id:
            raise PermissionError("The selected session is no longer available.")

        session.status = "running"
        db.commit()

        result = asyncio.run(
            run_agent(
                session_id,
                user_message,
                db,
                run_id=run_id,
                mode=mode,
                analysis_options=analysis_options,
                user_id=owner_id,
                provider=resolve_assigned_provider(
                    db,
                    session_id=session_id,
                    expected_user_id=owner_id,
                    agent_role="pipeline_agent",
                    run_id=run_id,
                ),
            )
        )
        if not lease.renew_once():
            raise AgentExecutionFailed("The run execution lease was lost.")

        if not isinstance(result, dict):
            raise AgentExecutionFailed("The Pipeline Agent returned an invalid result.")

        current_run = get_run(db, run_id)
        if current_run is not None and current_run.status == "awaiting_approval":
            session = get_session(db, session_id)
            if session is not None and str(session.user_id) == owner_id:
                session.status = "waiting"
                db.commit()

            tool_results = result.get("tool_results", [])
            if not isinstance(tool_results, list):
                tool_results = []

            plan_id = next(
                (
                    item.get("result", {}).get("plan_id")
                    for item in tool_results
                    if isinstance(item, dict)
                    and isinstance(item.get("result"), dict)
                    and item["result"].get("plan_id")
                ),
                None,
            )
            return {
                "status": "awaiting_approval",
                "content": result.get("content", ""),
                "plan_id": plan_id,
            }

        agent_status = result.get("status")
        allowed_statuses = {
            "completed",
            "partial_success",
            "needs_input",
            "cancelled",
            "failed",
            "incomplete",
        }
        if agent_status not in allowed_statuses:
            raise AgentExecutionFailed(
                f"The Pipeline Agent returned an unsupported status: {agent_status!r}."
            )

        if agent_status in {"failed", "incomplete"}:
            current_run = get_run(db, run_id)
            progress = int(current_run.progress_percent or 0) if current_run else 0
            emit_event(
                db,
                run_id,
                "run.failed",
                step="agent",
                progress=progress,
                message=(
                    "The Agent could not complete this request. "
                    "Confirmed results remain available."
                ),
                payload={
                    "error_code": "agent_incomplete",
                    "agent_status": agent_status,
                    "analysis_status": result.get("analysis_status", "not_run"),
                },
            )
            failure_event_emitted = True
            raise AgentExecutionFailed("The Pipeline Agent did not complete this run.")

        if agent_status == "cancelled":
            event_type = "run.cancelled"
            message = "Run stopped at a safe cancellation checkpoint."
        elif agent_status == "partial_success":
            event_type = "run.partially_completed"
            message = "Analysis work completed partially; see the recorded results."
        elif agent_status == "needs_input":
            event_type = "run.awaiting_input"
            message = "The run needs additional user input."
        else:  # completed
            event_type = "run.succeeded"
            message = "The requested Agent operation completed."

        emit_event(
            db,
            run_id,
            event_type,
            step="finished" if agent_status != "needs_input" else "needs_input",
            progress=(
                100
                if agent_status in {"completed", "partial_success"}
                else int(run.progress_percent or 0)
            ),
            message=message,
            payload={
                "agent_status": agent_status,
                "analysis_status": result.get("analysis_status", "not_run"),
            },
        )

        session = get_session(db, session_id)
        if session is not None and str(session.user_id) == owner_id:
            session.status = (
                "failed"
                if agent_status in {"failed", "incomplete"}
                else "completed"
                if agent_status in {"completed", "partial_success"}
                else "waiting"
                if agent_status == "needs_input"
                else "cancelled"
            )
            db.commit()

        return {
            "status": agent_status,
            "analysis_status": result.get("analysis_status", "not_run"),
            "content": result.get("content", ""),
            "tool_results": result.get("tool_results", []),
        }

    except Retry:
        # Retry is Celery control flow, not an application failure.
        raise
    except Exception as exc:
        # A failed SQLAlchemy transaction must be rolled back before this
        # handler reads or writes any records again.
        try:
            db.rollback()
        except Exception:
            logger.exception("Could not roll back Agent task session (run_id=%s)", run_id)

        if isinstance(exc, ProviderRuntimeError):
            logger.warning(
                "Agent provider resolution failed (run_id=%s code=%s)", run_id, exc.code
            )
        else:
            logger.exception(
                "Agent task failed (run_id=%s error_type=%s)",
                run_id,
                type(exc).__name__,
            )

        # Never mutate a run/session after a failed ownership check.
        if ownership_verified and execution_claimed and lease is not None and lease.renew_once():
            try:
                run = get_run(db, run_id)
                session = get_session(db, session_id)
                run_is_owned = (
                    run is not None
                    and str(run.session_id) == str(session_id)
                    and str(run.requested_by) == owner_id
                )
                session_is_owned = (
                    run_is_owned
                    and session is not None
                    and str(session.user_id) == owner_id
                )

                if run_is_owned and not failure_event_emitted:
                    if run.status not in TERMINAL_RUN_STATUSES:
                        message = (
                            str(exc)
                            if isinstance(exc, ProviderRuntimeError)
                            else "The Agent task failed. Check server logs for details."
                        )
                        emit_event(
                            db,
                            run_id,
                            "run.failed",
                            step="error",
                            progress=int(run.progress_percent or 0),
                            message=message,
                            payload={
                                "error_code": (
                                    exc.code
                                    if isinstance(exc, ProviderRuntimeError)
                                    else "agent_task_failed"
                                )
                            },
                        )

                # Reload after emit_event because it may have changed run.status.
                if session_is_owned:
                    run = get_run(db, run_id)
                    session = get_session(db, session_id)
                    if (
                        run is not None
                        and session is not None
                        and str(run.session_id) == str(session_id)
                        and str(run.requested_by) == owner_id
                        and str(session.user_id) == owner_id
                    ):
                        session.status = _session_status_for_run(run.status)
                        db.commit()
            except Exception:
                db.rollback()
                logger.exception(
                    "Could not persist Agent task failure (run_id=%s)", run_id
                )

        raise
    finally:
        if lease is not None:
            lease.close()
        db.close()
