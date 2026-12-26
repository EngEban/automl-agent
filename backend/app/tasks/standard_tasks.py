"""Provider-free Standard AutoML execution on the shared AnalysisRun lifecycle."""
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from celery.exceptions import SoftTimeLimitExceeded
from app.config.settings import settings
from app.core.data_loader import describe
from app.core.run_lifecycle import TERMINAL_RUN_STATUSES
from app.db import crud
from app.db.session import SessionLocal
from app.schemas.agent_response import AgentResultLink, AgentUserResponse
from app.schemas.execution_configuration import ExecutionConfiguration
from app.services.core_execution_service import (
    OperationCancelled,
    execute_training_configuration,
    generate_and_register_report,
    load_dataset,
)
from app.services.report_training_state import load_report_training_state
from app.services.run_lease import RunExecutionLease
from app.services.run_service import (
    claim_run,
    emit_event,
    is_cancellation_requested,
)
from app.workflows.tabular_workflow import TabularWorkflow
from app.worker.worker import celery_app

logger = logging.getLogger(__name__)


def _result_links(session_id: str, run_id: str, *, trained: bool, report_ready: bool) -> list[AgentResultLink]:
    links: list[AgentResultLink] = []
    if trained:
        links.append(AgentResultLink(
            label="View results",
            href=(
                f"/workspace/results?session_id={quote(session_id, safe='')}&"
                f"run_id={quote(run_id, safe='')}"
            ),
        ))
    if report_ready:
        links.append(AgentResultLink(
            label="View report",
            href=(
                f"/workspace/reports?session_id={quote(session_id, safe='')}&"
                f"run_id={quote(run_id, safe='')}"
            ),
        ))
    return links


def _response(
    outcome: str,
    session_id: str,
    run_id: str,
    *,
    trained: bool,
    report_ready: bool,
    report_status: str | None = None,
) -> AgentUserResponse:
    links = _result_links(
        session_id, run_id, trained=trained, report_ready=report_ready
    )
    achievements = ["Model training and evaluation completed."] if trained else []
    if report_ready:
        achievements.append("Standard report generated and registered.")

    if outcome == "completed":
        summary = "Standard AutoML training, evaluation, and report generation completed."
        limitations: list[str] = []
        next_action = "Review the available results."
    elif outcome == "partial":
        summary = (
            "Standard AutoML training and evaluation completed, but the report could not be fully generated."
        )
        limitations = [
            "Training results remain available; the standard report is unavailable or incomplete."
        ]
        next_action = "Review the training results and retry report generation if needed."
    elif outcome == "cancelled":
        summary = (
            "Standard AutoML was cancelled. Completed training results remain available."
            if trained
            else "Standard AutoML was cancelled before training completed."
        )
        limitations = []
        next_action = "Review any completed results." if trained else "Start another run when ready."
    else:
        summary = "Standard AutoML could not be completed. Review the run details and try again."
        limitations = []
        next_action = "Review the saved settings and start another run."

    if report_status == "html_only" and outcome == "cancelled":
        limitations = ["The report is available in HTML, but its PDF export could not be generated."]
        summary = "Standard AutoML was cancelled after training. An HTML report is available; PDF export failed."
        next_action = "Review any completed results and the HTML report."
    elif report_status == "html_only":
        limitations = ["The report is available in HTML, but its PDF export could not be generated."]
        summary = "Standard AutoML training completed and an HTML report is available; PDF export failed."
        outcome = "partial"
        next_action = "Review the results and HTML report."

    return AgentUserResponse(
        outcome=outcome,
        summary=summary,
        achievements=achievements,
        results=links,
        limitations=limitations,
        next_action=next_action,
    )


def _finalize(
    db,
    *,
    run_id: str,
    session_id: str,
    owner_id: str,
    status: str,
    trained: bool,
    report_ready: bool = False,
    report_status: str | None = None,
) -> str:
    """Persist a run outcome and its matching owner session status."""
    run = crud.get_run(db, run_id)
    if run is None:
        raise RuntimeError("Standard AutoML run disappeared during execution.")
    if run.status in TERMINAL_RUN_STATUSES:
        return run.status

    outcome = {
        "succeeded": "completed",
        "partially_completed": "partial",
        "cancelled": "cancelled",
        "failed": "failed",
    }[status]
    response = _response(
        outcome,
        session_id,
        run_id,
        trained=trained,
        report_ready=report_ready,
        report_status=report_status,
    )
    # HTML-only is a truthful partial result even though a report artifact exists.
    if report_status == "html_only":
        status = "partially_completed"
    run.user_response_json = response.model_dump(mode="json")
    db.commit()

    event_type, step, message, progress, payload = {
        "succeeded": (
            "run.succeeded", "finished", "Standard AutoML completed successfully.", 100, {}
        ),
        "partially_completed": (
            "run.partially_completed", "finished",
            "Standard AutoML training completed with an unavailable or incomplete report.",
            100, {"error_code": "standard_report_incomplete"},
        ),
        "cancelled": (
            "run.cancelled", "cancellation",
            "Standard AutoML stopped at a safe cancellation checkpoint.",
            int(run.progress_percent or 0), {},
        ),
        "failed": (
            "run.failed", "standard_automl",
            "Standard AutoML could not be completed.",
            int(run.progress_percent or 0), {"error_code": "standard_execution_failed"},
        ),
    }[status]
    emit_event(
        db,
        run_id,
        event_type,
        step=step,
        progress=progress,
        message=message,
        payload=payload,
    )
    session = crud.get_session(db, session_id)
    if session is not None and str(session.user_id) == owner_id:
        session.status = {
            "succeeded": "completed",
            "partially_completed": "completed",
            "cancelled": "cancelled",
            "failed": "failed",
        }[status]
        db.commit()
    return status


def _finalize_claimed(lease: RunExecutionLease, db, **kwargs) -> str:
    """Fence every terminal database write with the current execution lease."""
    if not lease.renew_once():
        raise RuntimeError("The Standard AutoML execution lease was lost.")
    return _finalize(db, **kwargs)


def _safe_training_payload(training: dict[str, Any], configuration: ExecutionConfiguration) -> dict[str, Any]:
    return {
        "results": training.get("results", []),
        "best_model_name": training.get("best_model"),
        "best_score": training.get("best_score"),
        "metric": training.get("metric"),
        "metric_names": training.get("metric_names", []),
        "cv_selection_score": training.get("cv_selection_score", training.get("best_score")),
        "selection_metric": training.get("selection_metric", training.get("metric")),
        "evaluation": training.get("evaluation"),
        "final_test_metrics": training.get("final_test_metrics"),
        "preprocessing_operations": training.get("preprocessing_operations", []),
        "feature_selection": training.get("feature_selection", {"enabled": False}),
        "feature_selection_config": training.get("feature_selection_config"),
        "feature_selection_execution": training.get("feature_selection_execution"),
        "feature_selection_shadow": training.get("feature_selection_shadow"),
        "training_controls": training.get("training_controls", {}),
        "preprocessing_config": training.get("preprocessing_config", {}),
        "memory_summary": training.get("memory_summary", {}),
        "failures": training.get("failures", []),
        "loading_metadata": training.get("loading_metadata", {}),
        "task_type": configuration.task_type,
        "target_column": configuration.target_column,
        "tuning_params": training.get("tuning_params", {}),
    }


def _generate_report_inputs(db, session_id: str, run_id: str, configuration: ExecutionConfiguration, training: dict[str, Any]) -> dict[str, Any]:
    frame = load_dataset(db, session_id)
    eda = TabularWorkflow().run_eda(
        frame,
        configuration.target_column,
        task_type=configuration.task_type,
    )
    report_state = load_report_training_state(session_id, run_id) or {}
    report_figures = report_state.get("report_figures")
    if isinstance(report_figures, dict):
        eda["figures"].update(report_figures)

    session_dir = (Path(settings.STORAGE_DIR) / "sessions" / session_id).resolve()
    sessions_root = (Path(settings.STORAGE_DIR) / "sessions").resolve()
    session_dir.relative_to(sessions_root)
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "eda_summary.json").write_text(
        json.dumps(eda["summary"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (session_dir / "eda_figures.json").write_text(
        json.dumps(eda["figures"], ensure_ascii=False), encoding="utf-8"
    )
    crud.create_operation(
        db,
        session_id=session_id,
        op_type="eda",
        details={
            "target": configuration.target_column,
            "task_type": configuration.task_type,
            "run_id": run_id,
        },
    )

    data_description = describe(frame)
    session = crud.get_session(db, session_id)
    metadata = session.dataset_meta if session and isinstance(session.dataset_meta, dict) else {}
    if not data_description.get("loading_metadata") and metadata.get("loading_metadata"):
        data_description["loading_metadata"] = metadata["loading_metadata"]
    profile_path = session_dir / "dataset_profile.json"
    if profile_path.exists():
        data_description["profile"] = json.loads(profile_path.read_text(encoding="utf-8"))

    # Scope operations to this run: prefer the snapshot captured at training
    # time, then operations tagged with this run id. Older untagged session
    # operations are never attributed to this run.
    snapshot_operations = report_state.get("operations")
    if isinstance(snapshot_operations, list) and snapshot_operations:
        operations = [
            item for item in snapshot_operations if isinstance(item, dict)
        ]
        operations_scope = "training_run_snapshot"
    else:
        operations = [
            {"type": operation.op_type, "details": operation.details}
            for operation in crud.list_operations(db, session_id)
            if isinstance(operation.details, dict)
            and str(operation.details.get("run_id")) == str(run_id)
        ]
        operations_scope = "training_run_tagged"
    versions = crud.list_model_versions(db, session_id)
    version = next(
        (
            item for item in versions
            if getattr(getattr(item, "experiment", None), "run_id", None) == run_id
        ),
        None,
    )
    experiment = getattr(version, "experiment", None) if version is not None else None
    return {
        "report_type": "machine_learning_analysis",
        "language": "English",
        "data": data_description,
        "eda": eda,
        "operations": operations,
        "scope_notes": {
            "operations": operations_scope,
            "eda": "regenerated_for_this_run",
            "registry": "training_run" if version is not None else "unavailable",
        },
        "training": _safe_training_payload(training, configuration),
        "task_type": configuration.task_type,
        "target_column": configuration.target_column,
        "experiment": {
            "id": getattr(experiment, "id", None),
            "name": getattr(experiment, "name", None),
        },
        "model_registry": {
            "version_id": getattr(version, "id", None),
            "model_name": getattr(version, "model_name", None),
            "lifecycle_status": getattr(version, "lifecycle_status", None),
        },
        "expected_user_id": str(session.user_id) if session is not None else None,
    }


@celery_app.task(name="run_standard_automl_task", soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS, time_limit=max(settings.CELERY_TASK_TIME_LIMIT_SECONDS, settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10))
def run_standard_automl_task(run_id: str) -> dict[str, Any]:
    """Execute one Standard run without Pipeline Agent or provider resolution."""
    db = SessionLocal()
    lease: RunExecutionLease | None = None
    owner_id: str | None = None
    session_id: str | None = None
    claimed = False
    trained = False
    report_ready = False
    report_status: str | None = None
    try:
        run = crud.get_run(db, run_id)
        if run is None:
            raise RuntimeError("Standard AutoML run was not found.")
        config = run.config_json if isinstance(run.config_json, dict) else {}
        if config.get("execution_kind") != "standard_automl":
            raise ValueError("The run is not a Standard AutoML execution.")
        session = crud.get_session(db, run.session_id)
        if session is None or str(session.user_id) != str(run.requested_by):
            raise PermissionError("Standard AutoML run ownership is invalid.")
        owner_id = str(run.requested_by)
        session_id = str(run.session_id)

        if run.status != "queued":
            return {
                "status": {
                    "succeeded": "success",
                    "partially_completed": "partial_success",
                }.get(run.status, run.status),
                "run_id": run_id,
            }

        raw_configuration = config.get("execution_configuration")
        if not isinstance(raw_configuration, dict):
            raise ValueError("Standard AutoML execution configuration is missing.")
        configuration = ExecutionConfiguration.model_validate(raw_configuration)
        if configuration.session_id != session_id or configuration.report_mode != "standard":
            raise ValueError("Standard AutoML execution configuration does not match its run.")

        attempt_id = uuid.uuid4().hex
        lease = RunExecutionLease(run_id, run.task_id or run.id, attempt_id)
        if not lease.acquire():
            return {"status": "already_running", "run_id": run_id}
        run, claimed = claim_run(db, run_id, execution_attempt_id=attempt_id)
        if run is None or not claimed:
            lease.close()
            return {
                "status": {
                    "succeeded": "success",
                    "partially_completed": "partial_success",
                }.get(getattr(run, "status", ""), getattr(run, "status", "already_running")),
                "run_id": run_id,
            }
        lease.start_heartbeat()

        session = crud.get_session(db, session_id)
        if session is None or str(session.user_id) != owner_id:
            raise PermissionError("Standard AutoML session ownership changed.")
        session.status = "running"
        db.commit()
        if is_cancellation_requested(run_id):
            status = _finalize_claimed(
                lease,
                db, run_id=run_id, session_id=session_id, owner_id=owner_id,
                status="cancelled", trained=False,
            )
            return {"status": status, "run_id": run_id}

        result = execute_training_configuration(
            configuration,
            db,
            run_id=run_id,
            user_id=owner_id,
        )
        if not isinstance(result, dict):
            raise RuntimeError("Core execution returned an invalid result.")
        if result.get("status") == "cancelled" or is_cancellation_requested(run_id):
            status = _finalize_claimed(
                lease,
                db, run_id=run_id, session_id=session_id, owner_id=owner_id,
                status="cancelled", trained=False,
            )
            return {"status": status, "run_id": run_id}
        if result.get("status") == "needs_input" or not result.get("best_model"):
            raise ValueError("The validated execution configuration is no longer usable.")
        trained = True
        if not lease.renew_once():
            raise RuntimeError("The Standard AutoML execution lease was lost.")
        try:
            if is_cancellation_requested(run_id):
                status = _finalize_claimed(
                    lease,
                    db, run_id=run_id, session_id=session_id, owner_id=owner_id,
                    status="cancelled", trained=trained,
                )
                return {"status": status, "run_id": run_id}
            report_inputs = _generate_report_inputs(
                db, session_id, run_id, configuration, result
            )
            report_result = generate_and_register_report(
                db,
                session_id=session_id,
                run_id=run_id,
                report_mode="standard",
                storage_id=uuid.uuid4().hex,
                report_inputs=report_inputs,
                emit_events=True,
                user_id=owner_id,
            )
            report_status = str(report_result.get("status", "failed"))
            report_ready = (
                report_status in {"success", "html_only"}
                and report_result.get("artifact_registered") is True
            )
        except OperationCancelled:
            status = _finalize_claimed(
                lease,
                db, run_id=run_id, session_id=session_id, owner_id=owner_id,
                status="cancelled", trained=trained,
            )
            return {"status": status, "run_id": run_id}
        except SoftTimeLimitExceeded:
            raise
        except Exception as exc:
            logger.warning(
                "Standard AutoML report generation failed (run_id=%s error_type=%s)",
                run_id,
                type(exc).__name__,
            )
            report_status = "failed"
            report_ready = False
            try:
                emit_event(
                    db,
                    run_id,
                    "report.failed",
                    step="report",
                    progress=0,
                    message="Report generation failed; completed training results remain available.",
                    payload={"report_status": "failed"},
                )
            except Exception:
                logger.warning("Could not record Standard AutoML report failure (run_id=%s)", run_id)

        if is_cancellation_requested(run_id):
            status = _finalize_claimed(
                lease,
                db, run_id=run_id, session_id=session_id, owner_id=owner_id,
                status="cancelled", trained=trained, report_ready=report_ready,
                report_status=report_status,
            )
            return {"status": status, "run_id": run_id}

        final_status = (
            "succeeded"
            if report_ready and report_status == "success"
            else "partially_completed"
        )
        status = _finalize_claimed(
            lease,
            db,
            run_id=run_id,
            session_id=session_id,
            owner_id=owner_id,
            status=final_status,
            trained=trained,
            report_ready=report_ready,
            report_status=report_status,
        )
        return {
            "status": "success" if status == "succeeded" else "partial_success",
            "run_id": run_id,
        }
    except OperationCancelled:
        if claimed and owner_id is not None and session_id is not None:
            if lease is None:
                raise RuntimeError("The Standard AutoML execution lease is unavailable.") from None
            status = _finalize_claimed(
                lease,
                db, run_id=run_id, session_id=session_id, owner_id=owner_id,
                status="cancelled", trained=trained, report_ready=report_ready,
                report_status=report_status,
            )
            return {"status": status, "run_id": run_id}
        return {"status": "cancelled", "run_id": run_id}
    except Exception:
        logger.exception("Standard AutoML execution failed (run_id=%s)", run_id)
        if claimed and owner_id is not None and session_id is not None:
            try:
                if is_cancellation_requested(run_id):
                    status = "cancelled"
                else:
                    status = "failed"
                if lease is None:
                    raise RuntimeError("The Standard AutoML execution lease is unavailable.")
                status = _finalize_claimed(
                    lease,
                    db,
                    run_id=run_id,
                    session_id=session_id,
                    owner_id=owner_id,
                    status=status,
                    trained=trained,
                    report_ready=report_ready,
                    report_status=report_status,
                )
                return {"status": status, "run_id": run_id}
            except Exception:
                db.rollback()
                logger.exception("Standard AutoML run could not be finalized (run_id=%s)", run_id)
        raise
    finally:
        if lease is not None:
            lease.close()
        db.close()
