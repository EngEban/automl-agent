"""Transactional run lifecycle and append-only progress events."""
from __future__ import annotations

import copy
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session as DBSession

from app.core.run_lifecycle import (
    NONTERMINAL_RUN_STATUSES,
    TERMINAL_RUN_STATUSES,
    InvalidRunTransition,
    transition_run_status,
)
from app.config.settings import settings
from app.db.models import (
    AnalysisPlan,
    AnalysisRun,
    RunEvent,
    Session as SessionModel,
)
from app.db.session import SessionLocal
from app.services.agent_response import build_cancelled_agent_user_response
from app.services.run_lease import inspect_execution_lease

logger = logging.getLogger(__name__)

_EVENT_STATUS = {
    "run.created": "queued",
    "run.queued": "queued",
    "run.started": "running",
    "run.awaiting_input": "awaiting_input",
    "run.awaiting_approval": "awaiting_approval",
    "run.cancellation_requested": "cancelling",
    "run.succeeded": "succeeded",
    "run.partially_completed": "partially_completed",
    "run.failed": "failed",
    "run.cancelled": "cancelled",
}
_SENSITIVE_KEYS = re.compile(
    r"(api.?key|authorization|password|secret|token|dataset|records?|rows?|samples?|"
    r"source.?path|artifact.?uri|file.?path|absolute.?path)",
    re.IGNORECASE,
)
_MAX_EVENT_BYTES = 16_384
RUN_TASK_RECOVERY_MIN_AGE_SECONDS = 30


def provider_attributions_from_config(config_json: Any) -> list[dict[str, Any]]:
    if not isinstance(config_json, dict):
        return []
    attributions = config_json.get("_provider_attributions")
    if not isinstance(attributions, list):
        return []
    return [item for item in attributions if isinstance(item, dict)]


def _clean_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 5:
        return "[truncated]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:1000]
    if isinstance(value, dict):
        cleaned = {}
        for key, item in list(value.items())[:100]:
            safe_key = str(key)[:100]
            if _SENSITIVE_KEYS.search(safe_key):
                continue
            cleaned[safe_key] = _clean_value(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_clean_value(item, depth=depth + 1) for item in value[:100]]
    return str(value)[:1000]


def _safe_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    cleaned = _clean_value(payload or {})
    if not isinstance(cleaned, dict):
        cleaned = {}
    encoded = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > _MAX_EVENT_BYTES:
        return {"truncated": True}
    return cleaned


def _lock_run(db: DBSession, run_id: str) -> AnalysisRun | None:
    statement = (
        select(AnalysisRun)
        .where(AnalysisRun.id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    return db.scalars(statement).first()


def _same_as_latest(
    db: DBSession,
    run_id: str,
    event_type: str,
    step: str | None,
    progress: int,
    message: str | None,
    payload: dict[str, Any],
) -> RunEvent | None:
    latest = db.scalars(
        select(RunEvent)
        .where(RunEvent.run_id == run_id)
        .order_by(RunEvent.sequence.desc())
        .limit(1)
    ).first()
    if (
        latest is not None
        and latest.event_type == event_type
        and latest.step == step
        and latest.progress_percent == progress
        and latest.message == message
        and (latest.payload or {}) == payload
    ):
        return latest
    return None


def _latest_lifecycle_event(db: DBSession, run_id: str) -> RunEvent | None:
    return db.scalars(
        select(RunEvent)
        .where(
            RunEvent.run_id == run_id,
            RunEvent.event_type.in_(tuple(_EVENT_STATUS)),
        )
        .order_by(RunEvent.sequence.desc())
        .limit(1)
    ).first()


def _append_locked(
    db: DBSession,
    run: AnalysisRun,
    event_type: str,
    *,
    step: str | None,
    progress: int,
    message: str | None,
    payload: dict[str, Any],
) -> RunEvent:
    duplicate = _same_as_latest(
        db, run.id, event_type, step, progress, message, payload
    )
    if duplicate is not None:
        return duplicate

    terminal_snapshot = run.status in TERMINAL_RUN_STATUSES
    next_status = _EVENT_STATUS.get(event_type)
    if next_status is not None:
        latest_lifecycle = _latest_lifecycle_event(db, run.id)
        if next_status == run.status and latest_lifecycle is not None:
            retry_queue_event = event_type == "run.queued" and step == "retry"
            if (
                (latest_lifecycle.event_type == event_type and not retry_queue_event)
                or event_type == "run.created"
            ):
                return latest_lifecycle
    if terminal_snapshot:
        if next_status is None:
            raise InvalidRunTransition(
                f"Run is terminal ({run.status}) and cannot accept progress events."
            )
        if next_status is not None and next_status not in TERMINAL_RUN_STATUSES:
            raise InvalidRunTransition(
                f"Run is terminal ({run.status}) and cannot be reopened."
            )
        if next_status is not None:
            # Terminal lifecycle events are append-only once terminal.
            transition_run_status(run, next_status)
    elif next_status is not None:
        transition_run_status(run, next_status)
    if not terminal_snapshot:
        run.current_step = step
        run.progress_percent = max(
            int(run.progress_percent or 0), max(0, min(100, progress))
        )
        run.message = (message or "")[:1000] or None
    if event_type == "run.failed":
        run.error_code = str(payload.get("error_code") or "run_failed")[:50]
        run.error_message = run.message

    event = RunEvent(
        run_id=run.id,
        sequence=int(
            db.scalar(
                select(func.max(RunEvent.sequence)).where(RunEvent.run_id == run.id)
            )
            or 0
        ) + 1,
        event_type=event_type,
        step=step,
        progress_percent=run.progress_percent,
        message=run.message,
        payload=payload,
    )
    db.add(event)
    db.flush()
    return event


def emit_event(
    db: DBSession,
    run_id: str,
    event_type: str,
    step: str | None = None,
    progress: int = 0,
    message: str | None = None,
    payload: dict[str, Any] | None = None,
    run_updates: dict[str, Any] | None = None,
) -> RunEvent:
    """Persist an event and its run snapshot update in one short transaction."""
    safe_payload = _safe_payload(payload)
    safe_message = (message or "")[:1000] or None
    try:
        run = _lock_run(db, run_id)
        if run is None:
            raise ValueError("Analysis run not found.")
        for key, value in (run_updates or {}).items():
            if key != "task_id":
                raise ValueError("Unsupported run update for lifecycle event.")
            setattr(run, key, value)
        event = _append_locked(
            db,
            run,
            event_type,
            step=step,
            progress=progress,
            message=safe_message,
            payload=safe_payload,
        )
        db.commit()
        db.refresh(event)
        return event
    except Exception:
        db.rollback()
        raise


def claim_run(
    db: DBSession,
    run_id: str,
    *,
    execution_attempt_id: str | None = None,
) -> tuple[AnalysisRun | None, bool]:
    """Atomically claim a queued run so duplicate Celery deliveries do no work."""
    try:
        run = _lock_run(db, run_id)
        if run is None or run.status != "queued":
            return run, False
        if execution_attempt_id:
            config = dict(run.config_json or {})
            config["_execution_attempt_id"] = execution_attempt_id
            run.config_json = config
        event = _append_locked(
            db,
            run,
            "run.started",
            step="started",
            progress=max(1, int(run.progress_percent or 0)),
            message="Analysis run started.",
            payload={},
        )
        db.commit()
        db.refresh(run)
        db.refresh(event)
        return run, True
    except Exception:
        db.rollback()
        raise


def record_provider_attribution(
    db: DBSession,
    run_id: str,
    attribution: dict[str, Any],
) -> None:
    """Append one safe provider snapshot for a claimed execution attempt."""
    try:
        run = _lock_run(db, run_id)
        if run is None:
            raise ValueError("Analysis run not found while recording provider attribution.")
        config = copy.deepcopy(run.config_json or {})
        attributions = config.get("_provider_attributions", [])
        if not isinstance(attributions, list):
            raise ValueError("Analysis run provider attribution metadata is invalid.")
        attempt_id = attribution.get("execution_attempt_id")
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError("Provider attribution requires an execution attempt ID.")
        if any(
            isinstance(item, dict)
            and item.get("execution_attempt_id") == attempt_id
            for item in attributions
        ):
            db.rollback()
            return
        attributions.append(dict(attribution))
        config["_provider_attributions"] = attributions
        run.config_json = config
        db.commit()
        db.refresh(run)
    except Exception:
        db.rollback()
        raise


def append_execution_configuration_snapshot(
    db: DBSession,
    run_id: str,
    *,
    expected_owner_id: str,
    expected_session_id: str,
    snapshot: dict[str, Any],
    provenance_if_missing: dict[str, Any] | None = None,
) -> None:
    """Append one immutable effective configuration to an Agent run snapshot."""
    try:
        run = _lock_run(db, run_id)
        if (
            run is None
            or str(run.requested_by) != str(expected_owner_id)
            or str(run.session_id) != str(expected_session_id)
        ):
            raise ValueError("Execution provenance run ownership is invalid.")

        # JSON columns do not track nested mutations. A deep copy ensures this
        # append is a new top-level value and is persisted by the ORM.
        config = copy.deepcopy(run.config_json or {})
        provenance = config.get("execution_provenance")
        if not isinstance(provenance, dict):
            if not isinstance(provenance_if_missing, dict):
                raise ValueError("Execution provenance has not been initialized.")
            provenance = dict(provenance_if_missing)
        if (
            provenance.get("origin") != "agent"
            or str(provenance.get("run_id")) != str(run.id)
            or str(provenance.get("session_id")) != str(run.session_id)
        ):
            raise ValueError("Only an owned Agent execution can append this snapshot.")

        snapshots = provenance.get("effective_configurations", [])
        if not isinstance(snapshots, list):
            raise ValueError("Execution provenance snapshots are invalid.")
        execution_id = snapshot.get("execution_id")
        if not isinstance(execution_id, str) or not execution_id:
            raise ValueError("An effective configuration requires an execution ID.")
        for existing in snapshots:
            if isinstance(existing, dict) and existing.get("execution_id") == execution_id:
                if existing != snapshot:
                    raise ValueError("An immutable execution snapshot cannot be replaced.")
                db.rollback()
                return

        snapshots.append(dict(snapshot))
        provenance["effective_configurations"] = snapshots
        config["execution_provenance"] = provenance
        run.config_json = config
        db.commit()
        db.refresh(run)
    except Exception:
        db.rollback()
        raise


def schedule_run_retry(
    db: DBSession,
    run_id: str,
    task_id: str,
    expected_attempt_id: str,
    *,
    max_retries: int,
) -> int | None:
    """Queue one bounded retry only while the named attempt still owns the run."""
    try:
        run = _lock_run(db, run_id)
        if (
            run is None
            or run.status != "running"
            or run.task_id != task_id
            or not expected_attempt_id
        ):
            return None
        config = dict(run.config_json or {})
        if config.get("_execution_attempt_id") != expected_attempt_id:
            return None
        retry_count = config.get("_execution_retry_count", 0)
        if type(retry_count) is not int or retry_count < 0 or retry_count >= max_retries:
            return None

        retry_count += 1
        config["_execution_retry_count"] = retry_count
        run.config_json = config
        _append_locked(
            db,
            run,
            "run.queued",
            step="retry",
            progress=int(run.progress_percent or 0),
            message="A transient data-source timeout is being retried.",
            payload={"retry_number": retry_count, "retry_limit": max_retries},
        )
        _sync_session_status_for_run(db, run)
        db.commit()
        db.refresh(run)
        return retry_count
    except Exception:
        db.rollback()
        raise


def schedule_queued_dispatch_retry(
    db: DBSession,
    run_id: str,
    task_id: str,
    *,
    max_retries: int,
) -> int | None:
    """Record a bounded dispatch retry for a queued run not yet claimed by a worker."""
    try:
        run = _lock_run(db, run_id)
        if run is None or run.status != "queued" or run.task_id != task_id:
            return None
        config = dict(run.config_json or {})
        if config.get("_execution_attempt_id"):
            return None
        retry_count = config.get("_dispatch_retry_count", 0)
        if type(retry_count) is not int or retry_count < 0 or retry_count >= max_retries:
            return None

        retry_count += 1
        config["_dispatch_retry_count"] = retry_count
        run.config_json = config
        _append_locked(
            db,
            run,
            "run.queued",
            step="retry",
            progress=int(run.progress_percent or 0),
            message="The queued run is being dispatched again.",
            payload={"dispatch_retry_number": retry_count, "retry_limit": max_retries},
        )
        _sync_session_status_for_run(db, run)
        db.commit()
        db.refresh(run)
        return retry_count
    except Exception:
        db.rollback()
        raise


def revert_queued_to_waiting(
    db: DBSession,
    run_id: str,
    task_id: str,
    *,
    waiting_status: str,
    plan_id: str | None = None,
) -> bool:
    """Roll a just-queued run back to waiting after a dispatch failure.

    CR2-06/CR2-03: approval (or an input reply) commits run+plan before
    dispatch; if the broker rejects the task the plan must not stay
    approved and the run must not die. Only the exact task_id that
    failed is reverted, under the run (and plan) row locks, so a worker
    that somehow claimed it wins and no rollback happens.
    """
    if waiting_status not in {"awaiting_input", "awaiting_approval"}:
        raise ValueError(f"Unsupported waiting status: {waiting_status}")
    try:
        run = _lock_run(db, run_id)
        if run is None or run.status != "queued" or run.task_id != task_id:
            db.rollback()
            return False
        config = dict(run.config_json or {})
        if config.get("_execution_attempt_id"):
            db.rollback()
            return False
        if plan_id is not None:
            plan = db.scalars(
                select(AnalysisPlan)
                .where(AnalysisPlan.id == plan_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).first()
            if plan is not None and str(plan.run_id) == str(run_id):
                plan.approval_status = "pending"
                plan.approved_by = None
                plan.approved_at = None
        _append_locked(
            db,
            run,
            f"run.{waiting_status}",
            step="dispatch",
            progress=int(run.progress_percent or 0),
            message=(
                "The run could not be queued; it is waiting again so "
                "you can retry."
            ),
            payload={"error_code": "task_dispatch_failed", "reverted": True},
        )
        _sync_session_status_for_run(db, run)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise


def request_cancellation(
    db: DBSession,
    run_id: str,
) -> tuple[AnalysisRun | None, bool]:
    """Request cooperative cancellation; queued/waiting work is safe to stop now."""
    try:
        run = _lock_run(db, run_id)
        if run is None:
            return None, False
        if run.status in {"succeeded", "partially_completed", "failed", "cancelled", "cancelling"}:
            return run, False
        prior_response = (
            run.user_response_json
            if run.status in {"awaiting_input", "awaiting_approval"}
            else None
        )
        if run.status in {"queued", "awaiting_input", "awaiting_approval"}:
            event_type = "run.cancelled"
            message = "Run cancelled before another operation started."
        else:
            event_type = "run.cancellation_requested"
            message = "Cancellation requested; waiting for a safe execution checkpoint."
        event = _append_locked(
            db,
            run,
            event_type,
            step="cancellation",
            progress=int(run.progress_percent or 0),
            message=message,
            payload={"requested": True},
        )
        if event_type == "run.cancelled":
            run.user_response_json = build_cancelled_agent_user_response(
                previous_response=prior_response,
                session_id=str(run.session_id),
                run_id=str(run.id),
            ).model_dump(mode="json")
        if run.status == "cancelled":
            session = db.scalars(
                select(SessionModel)
                .where(
                    SessionModel.id == run.session_id,
                    SessionModel.user_id == run.requested_by,
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            ).first()
            if session is not None:
                session.status = "cancelled"
        db.commit()
        db.refresh(run)
        db.refresh(event)
        return run, True
    except Exception:
        db.rollback()
        raise


def is_cancellation_requested(run_id: str | None) -> bool:
    """Read cancellation state with a short-lived, independent DB session."""
    if not run_id:
        return False
    db = SessionLocal()
    try:
        # Read directly instead of using crud.get_run, which deliberately
        # collapses lookup errors to None for API convenience. A DB outage is
        # an execution failure, not a cancellation request.
        run = db.get(AnalysisRun, run_id)
        return run is None or run.status in {"cancelling", "cancelled"}
    finally:
        db.close()


def _read_celery_task_state(task_id: str) -> tuple[str, Any]:
    from celery.result import AsyncResult

    from app.worker.worker import celery_app

    result = AsyncResult(task_id, app=celery_app)
    return result.state, result.result


def _is_older_than_recovery_window(
    run: AnalysisRun,
    *,
    now: datetime,
    minimum_age_seconds: int,
) -> bool:
    updated_at = run.updated_at or run.created_at
    if updated_at is None:
        return False
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=timezone.utc)
    return now - updated_at >= timedelta(seconds=minimum_age_seconds)


def _recovery_status_from_result(result: Any) -> str | None:
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    return {
        "success": "succeeded",
        "succeeded": "succeeded",
        "completed": "succeeded",
        "partial_success": "partially_completed",
        "cancelled": "cancelled",
        "needs_input": "awaiting_input",
        "awaiting_input": "awaiting_input",
        "awaiting_approval": "awaiting_approval",
        "failed": "failed",
        "incomplete": "failed",
    }.get(status)


def _sync_session_status_for_run(db: DBSession, run: AnalysisRun) -> None:
    session = db.scalars(
        select(SessionModel)
        .where(
            SessionModel.id == run.session_id,
            SessionModel.user_id == run.requested_by,
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    ).first()
    if session is None:
        return
    session.status = {
        "queued": "queued",
        "succeeded": "completed",
        "partially_completed": "completed",
        "failed": "failed",
        "cancelled": "cancelled",
        "awaiting_input": "waiting",
        "awaiting_approval": "waiting",
    }.get(run.status, session.status)


def _execution_attempt_id(run: AnalysisRun) -> str | None:
    config = run.config_json if isinstance(run.config_json, dict) else {}
    attempt_id = config.get("_execution_attempt_id")
    return attempt_id if isinstance(attempt_id, str) and attempt_id else None


def reconcile_run_task_state(
    db: DBSession,
    run_id: str,
    *,
    task_state: str | None = None,
    task_result: Any = None,
    state_reader=None,
    lease_reader=None,
    now: datetime | None = None,
    minimum_age_seconds: int = RUN_TASK_RECOVERY_MIN_AGE_SECONDS,
) -> AnalysisRun | None:
    """Recover a stale run only from a definitive persisted Celery outcome.

    PENDING, RECEIVED, and RETRY remain untouched. A STARTED task is only
    abandoned after its attempt-specific Redis lease expires. A stale queued
    row with no task ID is definitive evidence that dispatch never began.
    """
    current_time = now or datetime.now(timezone.utc)
    try:
        candidate = db.scalars(
            select(AnalysisRun)
            .where(AnalysisRun.id == run_id)
            .execution_options(populate_existing=True)
        ).first()
        if candidate is None or candidate.status not in NONTERMINAL_RUN_STATUSES:
            return candidate
        if not _is_older_than_recovery_window(
            candidate,
            now=current_time,
            minimum_age_seconds=minimum_age_seconds,
        ):
            return candidate
        if candidate.status == "awaiting_approval":
            return candidate
        if candidate.status == "awaiting_input":
            # CR2-03: a reply resumes the run (POST /runs/{id}/input);
            # without one it expires after the configured window so it
            # cannot hold the session/quota forever.
            if not _is_older_than_recovery_window(
                candidate,
                now=current_time,
                minimum_age_seconds=settings.AWAITING_INPUT_TIMEOUT_SECONDS,
            ):
                return candidate
            run = _lock_run(db, run_id)
            if run is None or run.status != "awaiting_input":
                return run
            if not _is_older_than_recovery_window(
                run,
                now=current_time,
                minimum_age_seconds=settings.AWAITING_INPUT_TIMEOUT_SECONDS,
            ):
                return run
            _append_locked(
                db,
                run,
                "run.failed",
                step="needs_input",
                progress=int(run.progress_percent or 0),
                message=(
                    "The run expired while waiting for additional input. "
                    "Start a new analysis to continue."
                ),
                payload={"error_code": "input_timeout"},
            )
            _sync_session_status_for_run(db, run)
            db.commit()
            db.refresh(run)
            return run

        candidate_task_id = candidate.task_id
        if candidate.status == "queued" and not candidate_task_id:
            target_status = "failed"
            event_type = "run.failed"
            error_code = "task_dispatch_missing"
            message = "The run was never dispatched to a worker."
        else:
            if not candidate_task_id:
                return candidate
            if task_state is None:
                reader = state_reader or _read_celery_task_state
                task_state, task_result = reader(candidate_task_id)
            if task_state in {"PENDING", "RECEIVED", "STARTED", "RETRY"}:
                if task_state != "STARTED":
                    return candidate

            if task_state in {"STARTED", "FAILURE", "REVOKED", "SUCCESS"}:
                attempt_id = _execution_attempt_id(candidate)
                if attempt_id is None and candidate.status != "queued":
                    return candidate
                reader = lease_reader or inspect_execution_lease
                lease_status = reader(
                    run_id,
                    candidate_task_id,
                    attempt_id,
                )
                if lease_status.state == "active":
                    return candidate
                if (
                    candidate.status == "queued"
                    and attempt_id is None
                    and task_state == "FAILURE"
                    and lease_status.state == "missing"
                ):
                    # Keep a pre-claim delivery failure queued for the bounded,
                    # owner-authorized dispatch retry path.
                    return candidate
                missing_unstarted_revocation = (
                    candidate.status == "queued"
                    and attempt_id is None
                    and task_state == "REVOKED"
                    and lease_status.state == "missing"
                )
                if lease_status.state not in {"expired", "finished"} and not missing_unstarted_revocation:
                    # No lease record, a token mismatch, or a Redis failure is
                    # not evidence that the execution attempt has stopped.
                    return candidate
                lease_attempt_id = lease_status.attempt_id
                if attempt_id and lease_attempt_id != attempt_id:
                    return candidate
                attempt_id = attempt_id or lease_attempt_id

            if task_state == "STARTED":
                target_status = "failed"
                event_type = "run.failed"
                error_code = "worker_lease_expired"
                message = "The worker lease expired before the run recorded a final state."
            elif task_state == "FAILURE":
                target_status = "failed"
                event_type = "run.failed"
                error_code = "celery_task_failed"
                message = "The worker reported that this run failed."
            elif task_state == "REVOKED":
                target_status = "cancelled"
                event_type = "run.cancelled"
                error_code = None
                message = "The worker confirmed that this run was cancelled."
            elif task_state == "SUCCESS":
                target_status = _recovery_status_from_result(task_result)
                if target_status is None:
                    target_status = "failed"
                    if (
                        isinstance(task_result, dict)
                        and task_result.get("status") == "already_running"
                    ):
                        error_code = "worker_lease_expired"
                        message = "The worker lease expired before the run recorded a final state."
                    else:
                        error_code = "task_result_incomplete"
                        message = "The worker ended without recording a final run state."
                else:
                    error_code = "task_result_incomplete" if target_status == "failed" else None
                    message = {
                        "succeeded": "The worker confirmed that this run completed.",
                        "partially_completed": "The worker confirmed partial completion.",
                        "cancelled": "The worker confirmed that this run was cancelled.",
                        "awaiting_input": "The run is waiting for additional user input.",
                        "awaiting_approval": "The run is waiting for plan approval.",
                        "failed": "The worker ended without recording a final run state.",
                    }[target_status]
                event_type = {
                    "succeeded": "run.succeeded",
                    "partially_completed": "run.partially_completed",
                    "cancelled": "run.cancelled",
                    "awaiting_input": "run.awaiting_input",
                    "awaiting_approval": "run.awaiting_approval",
                    "failed": "run.failed",
                }[target_status]
            else:
                return candidate

        run = _lock_run(db, run_id)
        if run is None or run.status not in NONTERMINAL_RUN_STATUSES:
            return run
        if not _is_older_than_recovery_window(
            run,
            now=current_time,
            minimum_age_seconds=minimum_age_seconds,
        ):
            return run
        if run.status in {"awaiting_input", "awaiting_approval"}:
            return run
        if run.task_id != candidate_task_id:
            return run
        if candidate_task_id is not None and task_state in {
            "STARTED", "FAILURE", "REVOKED", "SUCCESS",
        }:
            latest_attempt_id = _execution_attempt_id(run)
            if latest_attempt_id is not None and latest_attempt_id != attempt_id:
                return run
            # Recheck while holding the run row lock. A newer attempt that
            # acquired the lease after the first read must prevent recovery.
            latest_lease = (lease_reader or inspect_execution_lease)(
                run_id,
                candidate_task_id,
                attempt_id,
            )
            if (
                run.status == "queued"
                and latest_attempt_id is None
                and task_state == "FAILURE"
                and latest_lease.state == "missing"
            ):
                return run
            latest_missing_unstarted_revocation = (
                run.status == "queued"
                and latest_attempt_id is None
                and task_state == "REVOKED"
                and latest_lease.state == "missing"
            )
            if latest_lease.state not in {"expired", "finished"} and not latest_missing_unstarted_revocation:
                return run
            if attempt_id and latest_lease.attempt_id != attempt_id:
                return run
        if candidate_task_id is None and (run.status != "queued" or run.task_id is not None):
            return run

        _append_locked(
            db,
            run,
            event_type,
            step="recovery",
            progress=100 if target_status in {"succeeded", "partially_completed"} else int(run.progress_percent or 0),
            message=message,
            payload={"error_code": error_code} if error_code else {"recovered": True},
        )
        _sync_session_status_for_run(db, run)
        db.commit()
        db.refresh(run)
        return run
    except Exception:
        db.rollback()
        logger.warning("Run state recovery deferred (run_id=%s)", run_id)
        return db.get(AnalysisRun, run_id)
