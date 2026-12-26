"""Dedicated Celery worker for explicit targetless executions."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from celery.exceptions import SoftTimeLimitExceeded
from app.config.settings import settings
from app.core.run_lifecycle import TERMINAL_RUN_STATUSES
from app.db import crud
from app.db.session import SessionLocal
from app.schemas.agent_response import AgentUserResponse
from app.schemas.execution_configuration import TargetlessExecutionConfiguration
from app.schemas.targetless_composition import CompositionProvenance, TargetlessCompositionConfiguration
from app.schemas.execution_provenance import ExecutionProvenance
from app.services.core_execution_service import OperationCancelled
from app.services.execution_provenance import canonical_configuration_digest
from app.services.run_lease import RunExecutionLease
from app.services.run_service import claim_run, emit_event, is_cancellation_requested
from app.services.targetless_execution_service import (
    TargetlessExecutionDeadlineExceeded,
    TargetlessExecutionError,
    execute_targetless_configuration,
)
from app.worker.worker import celery_app

logger = logging.getLogger(__name__)


def _user_response(
    outcome: str,
    artifact_id: str | None = None,
    *,
    dimensionality_reduction: bool = False,
) -> dict[str, Any]:
    if dimensionality_reduction and outcome == "completed":
        response_data = {
            "outcome": outcome,
            "summary": (
                "Dimensionality reduction completed and its fitted model and projection results were saved."
            ),
            "achievements": ["A Manifest V3 fitted model and source-aligned projection artifact were saved."],
            "results": [],
            "limitations": [],
            "next_action": "Review the projected rows in Results or transform new rows in Playground.",
        }
        return AgentUserResponse.model_validate(response_data).model_dump(mode="json")

    response_data: dict[str, Any] = {
        "outcome": outcome,
        "summary": {
            "completed": "Targetless execution completed.",
            "cancelled": "Targetless execution was cancelled at a safe checkpoint.",
            "failed": "Targetless execution could not be completed. Review the run details and try again.",
        }[outcome],
        "achievements": ["A targetless model artifact was saved."] if artifact_id else [],
        "results": [],
        "limitations": [],
        "next_action": "Review the run result and saved artifact.",
    }
    return AgentUserResponse.model_validate(response_data).model_dump(mode="json")


def _finish(
    db,
    *,
    run_id: str,
    session_id: str,
    owner_id: str,
    status: str,
    artifact_id: str | None = None,
    error_code: str | None = None,
) -> str:
    run = crud.get_run(db, run_id)
    if run is None:
        raise RuntimeError("Targetless run disappeared during execution.")
    if run.status in TERMINAL_RUN_STATUSES:
        return run.status
    config = run.config_json if isinstance(run.config_json, dict) else {}
    if status in {"cancelled", "failed"} and isinstance(config.get("composition_provenance"), dict):
        snapshot = CompositionProvenance.model_validate(config["composition_provenance"])
        if snapshot.status in {"pending", "running"}:
            stage = ("dimensionality_reduction" if snapshot.stages[0].status in {"pending", "running"}
                     else "clustering")
            index = 0 if stage == "dimensionality_reduction" else 1
            if snapshot.stages[index].status == "pending" and status == "failed":
                snapshot = snapshot.transition(stage, "running", datetime.now(timezone.utc))
            snapshot = snapshot.transition(stage, status, datetime.now(timezone.utc))
            run.config_json = {**config, "composition_provenance": snapshot.model_dump(mode="json")}
    targetless_result = (
        run.config_json.get("targetless_result")
        if isinstance(run.config_json, dict)
        else None
    )
    is_dimensionality_reduction = (
        status == "succeeded"
        and isinstance(targetless_result, dict)
        and targetless_result.get("task_type") == "dimensionality_reduction"
    )
    run.user_response_json = _user_response(
        {
            "succeeded": "completed",
            "cancelled": "cancelled",
            "failed": "failed",
        }[status],
        artifact_id,
        dimensionality_reduction=is_dimensionality_reduction,
    )
    db.commit()
    event_type, step, message, progress = {
        "succeeded": (
            "run.succeeded", "finished", "Targetless execution completed.", 100
        ),
        "cancelled": (
            "run.cancelled", "cancellation",
            "Targetless execution stopped at a safe checkpoint.",
            int(run.progress_percent or 0),
        ),
        "failed": (
            "run.failed", "targetless",
            "Targetless execution could not be completed.",
            int(run.progress_percent or 0),
        ),
    }[status]
    emit_event(
        db,
        run_id,
        event_type,
        step=step,
        progress=progress,
        message=message,
        payload={"error_code": error_code} if error_code else {},
    )
    session = crud.get_session(db, session_id)
    if session is not None and str(session.user_id) == owner_id:
        session.status = {
            "succeeded": "completed",
            "cancelled": "cancelled",
            "failed": "failed",
        }[status]
        db.commit()
    return status


def _validate_persisted_identity(run, config: dict[str, Any]) -> TargetlessExecutionConfiguration | TargetlessCompositionConfiguration:
    if config.get("execution_kind") != "targetless":
        raise ValueError("The run is not an explicit targetless execution.")
    raw = config.get("execution_configuration")
    if not isinstance(raw, dict):
        raise ValueError("The targetless execution configuration is missing.")
    if raw.get("operation_kind") == "targetless_composition":
        configuration = TargetlessCompositionConfiguration.model_validate(raw)
        identity = config.get("targetless_execution_identity")
        snapshot = CompositionProvenance.model_validate(config.get("composition_provenance"))
        expected = CompositionProvenance.from_configuration(configuration, str(run.id))
        if (configuration.session_id != str(run.session_id) or snapshot != expected
                or not isinstance(identity, dict) or identity.get("origin") != "targetless_manual"
                or identity.get("configuration_digest") != canonical_configuration_digest(configuration)):
            raise ValueError("The composition configuration does not match its run.")
        return configuration
    configuration = TargetlessExecutionConfiguration.model_validate(raw)
    if str(configuration.session_id) != str(run.session_id):
        raise ValueError("The targetless execution configuration does not match its run.")

    raw_provenance = config.get("execution_provenance")
    provenance = ExecutionProvenance.model_validate(raw_provenance)
    snapshots = provenance.effective_configurations
    raw_snapshots = (
        raw_provenance.get("effective_configurations")
        if isinstance(raw_provenance, dict)
        else None
    )
    raw_snapshot = (
        raw_snapshots[0]
        if isinstance(raw_snapshots, list) and len(raw_snapshots) == 1
        and isinstance(raw_snapshots[0], dict)
        else {}
    )
    if (
        provenance.origin != "targetless_manual"
        or provenance.execution_provider_required
        or provenance.run_id != str(run.id)
        or provenance.session_id != str(run.session_id)
        or len(snapshots) != 1
        or snapshots[0].configuration != configuration
    ):
        raise ValueError("Targetless execution provenance does not match its run.")
    identity = config.get("targetless_execution_identity")
    digest = canonical_configuration_digest(configuration)
    if (
        not isinstance(identity, dict)
        or identity.get("execution_id") != snapshots[0].execution_id
        or identity.get("configuration_digest") != digest
        or snapshots[0].configuration_digest != digest
        or identity.get("origin") != "targetless_manual"
        or not isinstance(identity.get("created_at"), str)
        or identity.get("created_at") != raw_snapshot.get("validated_at")
    ):
        raise ValueError("Targetless execution identity is missing or invalid.")
    return configuration


@celery_app.task(
    name="run_targetless_task",
    max_retries=0,
    # Runtime deadlines are enforced by the task checkpoints. These worker
    # limits are a final process-level ceiling for supported Celery pools.
    soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS,
    time_limit=max(
        settings.CELERY_TASK_TIME_LIMIT_SECONDS,
        settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
    ),
)
def run_targetless_task(run_id: str) -> dict[str, Any]:
    """Execute one independent targetless run under the shared lease lifecycle."""
    db = SessionLocal()
    lease: RunExecutionLease | None = None
    owner_id: str | None = None
    session_id: str | None = None
    claimed = False
    artifact_id: str | None = None
    try:
        run = crud.get_run(db, run_id)
        if run is None:
            raise RuntimeError("Targetless run was not found.")
        config_root = run.config_json if isinstance(run.config_json, dict) else {}
        if config_root.get("execution_kind") != "targetless":
            raise ValueError("The run is not a targetless execution.")
        session = crud.get_session(db, run.session_id)
        if session is None or str(session.user_id) != str(run.requested_by):
            raise PermissionError("Targetless run ownership is invalid.")
        owner_id = str(run.requested_by)
        session_id = str(run.session_id)
        if run.status != "queued":
            return {"status": run.status, "run_id": run_id}

        attempt_id = uuid.uuid4().hex
        lease = RunExecutionLease(run_id, run.task_id or run.id, attempt_id)
        if not lease.acquire():
            return {"status": "already_running", "run_id": run_id}
        run, claimed = claim_run(db, run_id, execution_attempt_id=attempt_id)
        if run is None or not claimed:
            return {
                "status": getattr(run, "status", "already_running"),
                "run_id": run_id,
            }
        lease.start_heartbeat()

        session = crud.get_session(db, session_id)
        if session is None or str(session.user_id) != owner_id:
            raise PermissionError("Targetless dataset ownership changed before execution.")
        if session.archived_at is not None:
            raise TargetlessExecutionError(
                "The dataset was archived before execution. Restore it and submit a new run."
            )
        session.status = "running"
        db.commit()

        configuration = _validate_persisted_identity(run, config_root)
        if is_cancellation_requested(run_id):
            status = _finish(
                db,
                run_id=run_id,
                session_id=session_id,
                owner_id=owner_id,
                status="cancelled",
            )
            return {"status": status, "run_id": run_id}

        if not lease.renew_once():
            raise RuntimeError("The targetless execution lease was lost.")

        def progress(step: str, percent: int, message: str) -> None:
            if is_cancellation_requested(run_id):
                raise OperationCancelled("Cancellation was requested before the next targetless stage.")
            if not lease.renew_once():
                raise RuntimeError("The targetless execution lease was lost.")
            emit_event(
                db,
                run_id,
                "run.progress",
                step=step,
                progress=percent,
                message=message,
                payload={"execution_kind": "targetless"},
            )

        result = execute_targetless_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=owner_id,
            cancellation_requested=lambda: is_cancellation_requested(run_id),
            progress=progress,
        )
        # Composite publication is the final cancellation checkpoint. Once its
        # transaction commits, both stages and their artifacts are complete.
        if is_cancellation_requested(run_id) and not isinstance(configuration, TargetlessCompositionConfiguration):
            status = _finish(
                db,
                run_id=run_id,
                session_id=session_id,
                owner_id=owner_id,
                status="cancelled",
            )
            return {"status": status, "run_id": run_id}
        if not lease.renew_once():
            raise RuntimeError("The targetless execution lease was lost.")
        run = crud.get_run(db, run_id)
        if run is None:
            raise RuntimeError("Targetless run disappeared while saving its result.")
        result_payload = {
            key: value for key, value in result.items()
        }
        run_config = dict(run.config_json or {})
        run_config["targetless_result"] = result_payload
        run.config_json = run_config
        db.commit()
        raw_artifact_id = result.get("artifact_id")
        artifact_id = str(raw_artifact_id) if raw_artifact_id is not None else None
        status = _finish(
            db,
            run_id=run_id,
            session_id=session_id,
            owner_id=owner_id,
            status="succeeded",
            artifact_id=artifact_id,
        )
        return {"status": "success" if status == "succeeded" else status, "run_id": run_id}
    except OperationCancelled:
        if claimed and owner_id is not None and session_id is not None:
            status = _finish(
                db,
                run_id=run_id,
                session_id=session_id,
                owner_id=owner_id,
                status="cancelled",
            )
            return {"status": status, "run_id": run_id}
        return {"status": "cancelled", "run_id": run_id}
    except SoftTimeLimitExceeded:
        logger.warning("Targetless Celery soft time limit reached (run_id=%s)", run_id)
        if claimed and owner_id is not None and session_id is not None:
            status = _finish(
                db,
                run_id=run_id,
                session_id=session_id,
                owner_id=owner_id,
                status="failed",
                error_code="targetless_worker_time_limit",
            )
            return {"status": status, "run_id": run_id}
        return {"status": "failed", "run_id": run_id}
    except Exception as exc:
        error_code = (
            "targetless_execution_deadline_exceeded"
            if isinstance(exc, TargetlessExecutionDeadlineExceeded)
            else "targetless_execution_failed"
        )
        logger.exception("Targetless execution failed (run_id=%s)", run_id)
        if claimed and owner_id is not None and session_id is not None:
            try:
                if lease is None or not lease.renew_once():
                    raise RuntimeError("The targetless execution lease was lost.")
                status = _finish(
                    db,
                    run_id=run_id,
                    session_id=session_id,
                    owner_id=owner_id,
                    status=(
                        "cancelled"
                        if is_cancellation_requested(run_id)
                        else "failed"
                    ),
                    error_code=error_code,
                )
                return {"status": status, "run_id": run_id}
            except Exception:
                db.rollback()
                logger.exception("Targetless run could not be finalized (run_id=%s)", run_id)
        return {"status": "failed", "run_id": run_id}
    finally:
        if lease is not None:
            lease.close()
        db.close()
