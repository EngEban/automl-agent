"""Safe, allowlisted public representations of internal run records."""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from app.schemas.agent_response import AgentUserResponse
from app.schemas.chat import MessageRead
from app.schemas.run import (
    AnalysisRunRead,
    ExecutionProvenanceRead,
    ProviderAttributionRead,
    RunEventRead,
)
from app.services.agent_response import sanitize_agent_text

_LIFECYCLE_MESSAGES = {
    "run.created": "Run created.",
    "run.queued": "Run queued.",
    "run.started": "Analysis started.",
    "run.awaiting_input": "More information is needed.",
    "run.awaiting_approval": "Approval is needed to continue.",
    "run.cancellation_requested": "Cancellation requested.",
    "run.succeeded": "Run completed.",
    "run.partially_completed": "Run partially completed.",
    "run.failed": "Run failed.",
    "run.cancelled": "Run cancelled.",
}
_STAGE_ALIASES = {
    "planning": "planning",
    "thinking": "response",
    "chat": "response",
    "agent": "response",
    "train_models": "training",
    "rerun_pipeline": "training",
    "training": "training",
    "image_training": "training",
    "image_evaluation": "evaluation",
    "generate_report": "report",
    "report": "report",
    "run_preprocessing": "preprocessing",
    "preprocessing": "preprocessing",
    "run_eda": "exploration",
    "eda": "exploration",
    "inspect_dataset": "dataset_review",
    "get_session_status": "dataset_review",
    "load_from_kaggle": "data_import",
    "set_target_column": "configuration",
    "apply_preprocessing": "preprocessing",
    "get_operations_log": "history",
    "create_visualization": "visualization",
    "queued": "queued",
    "created": "queued",
    "started": "queued",
    "finished": "completed",
    "needs_input": "waiting",
    "approval": "waiting",
    "cancellation": "cancellation",
    "dispatch": "run",
    "error": "run",
    "run": "run",
    "run_failed": "run",
    "profiling": "analysis",
    "analysis": "analysis",
    "artifacts": "report",
    "reporting": "report",
    "interpretation": "analysis",
}
_RUN_STATUS_MESSAGES = {
    "queued": "The run is queued.",
    "running": "The run is in progress.",
    "cancelling": "Cancellation is waiting for a safe checkpoint.",
    "awaiting_input": "More information is needed before the run can continue.",
    "awaiting_approval": "The run is waiting for plan approval.",
    "succeeded": "The run completed successfully.",
    "partially_completed": "The run partially completed.",
    "failed": "The run could not be completed. Review the run details and try again.",
    "cancelled": "The run was cancelled.",
}


def public_stage(value: str | None) -> str | None:
    if value is None:
        return None
    return _STAGE_ALIASES.get(str(value).casefold(), "working")


def public_agent_response(value: Any, run_status: str | None = None) -> AgentUserResponse | None:
    """Validate and sanitize persisted response text at the public API boundary."""
    try:
        response = AgentUserResponse.model_validate(value)
    except (ValidationError, TypeError):
        return None
    payload = response.model_dump(mode="json")
    status_outcome = {
        "failed": "failed",
        "partially_completed": "partial",
        "cancelled": "cancelled",
        "awaiting_input": "awaiting_input",
        "awaiting_approval": "awaiting_approval",
    }.get(str(run_status or "").casefold())
    if status_outcome is not None and payload["outcome"] != status_outcome:
        payload.update({
            "outcome": status_outcome,
            "summary": {
                "failed": "The run could not be completed. Review the run details and try again.",
                "partial": "The run partially completed. Review the available results.",
                "cancelled": "The run was cancelled.",
                "awaiting_input": "More information is needed before the run can continue.",
                "awaiting_approval": "The analysis plan is waiting for your approval.",
            }[status_outcome],
            "achievements": [],
            "results": [],
            "limitations": [],
            "next_action": {
                "failed": "Check the saved settings and try again.",
                "partial": "Review the run details and available results.",
                "cancelled": "Start another run when you are ready.",
                "awaiting_input": "Provide the requested details to continue.",
                "awaiting_approval": "Review and approve the plan to continue.",
            }[status_outcome],
        })
    elif str(run_status or "").casefold() == "succeeded" and payload["outcome"] in {
        "partial", "failed", "cancelled", "awaiting_input", "awaiting_approval",
    }:
        payload.update({
            "outcome": "completed",
            "summary": "The run completed successfully.",
            "achievements": [],
            "results": [],
            "limitations": [],
            "next_action": "Review the available results.",
        })
    payload["summary"] = sanitize_agent_text(payload["summary"])[:500]
    payload["achievements"] = [sanitize_agent_text(item)[:300] for item in payload["achievements"]]
    payload["limitations"] = [sanitize_agent_text(item)[:300] for item in payload["limitations"]]
    if payload["next_action"] is not None:
        payload["next_action"] = sanitize_agent_text(payload["next_action"])[:300]
    for result in payload["results"]:
        safe_label = sanitize_agent_text(result["label"])[:80]
        result["label"] = safe_label or "View result"
    try:
        return AgentUserResponse.model_validate(payload)
    except ValidationError:
        return None


_IMAGE_EVENT_MESSAGES = {
    "image.training_started": "Image training started.",
    "image.epoch": "Image training epoch completed.",
    "image.evaluation": "Image model evaluation completed.",
}
_IMAGE_EPOCH_NUMERIC_KEYS = (
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
    "learning_rate", "duration_seconds",
)
_IMAGE_EPOCH_BOOL_KEYS = ("backbone_frozen", "is_best")
_IMAGE_EVALUATION_NUMERIC_KEYS = (
    "accuracy", "macro_precision", "macro_recall", "macro_f1",
    "weighted_f1", "loss", "roc_auc", "pr_auc", "sample_count",
)


def _finite_number(value: Any) -> int | float | None:
    if type(value) is bool or not isinstance(value, (int, float)):
        return None
    return value if value == value and abs(value) != float("inf") else None


def _public_image_event_payload(raw_type: str, raw_payload: dict) -> dict:
    """Allowlisted numeric image-training facts for the public event feed.

    Resource snapshots, device details, and any other persisted payload
    fields stay internal; only the epoch curve / evaluation headline the
    UI renders is exposed, with strict type checks.
    """
    if raw_type == "image.epoch":
        history = raw_payload.get("history")
        if not isinstance(history, dict):
            return {}
        public_history: dict[str, Any] = {}
        for key in _IMAGE_EPOCH_NUMERIC_KEYS:
            number = _finite_number(history.get(key))
            if number is not None:
                public_history[key] = number
        for key in _IMAGE_EPOCH_BOOL_KEYS:
            if type(history.get(key)) is bool:
                public_history[key] = history[key]
        return {"history": public_history} if public_history else {}
    if raw_type == "image.evaluation":
        payload: dict[str, Any] = {}
        if raw_payload.get("evaluated_on") in {"test", "val", "validation"}:
            payload["evaluated_on"] = raw_payload["evaluated_on"]
        for key in _IMAGE_EVALUATION_NUMERIC_KEYS:
            number = _finite_number(raw_payload.get(key))
            if number is not None:
                payload[key] = number
        return payload
    if raw_type == "image.training_started":
        payload = {}
        for key in ("architecture", "training_mode", "device"):
            value = raw_payload.get(key)
            if isinstance(value, str) and len(value) <= 64:
                payload[key] = value
        for key in ("epochs", "batch_size"):
            number = _finite_number(raw_payload.get(key))
            if number is not None:
                payload[key] = number
        return payload
    return {}


def to_public_run_event(event: Any) -> RunEventRead:
    raw_type = str(event.event_type or "")
    if raw_type in _LIFECYCLE_MESSAGES:
        event_type = raw_type
        message = _LIFECYCLE_MESSAGES[raw_type]
    elif raw_type in _IMAGE_EVENT_MESSAGES:
        event_type = raw_type
        message = _IMAGE_EVENT_MESSAGES[raw_type]
    else:
        suffix = raw_type.rsplit(".", 1)[-1]
        event_type = f"stage.{suffix}" if suffix in {"started", "completed", "failed", "cancelled"} else "stage.progress"
        message = {
            "stage.started": "This stage started.",
            "stage.completed": "This stage completed.",
            "stage.failed": "This stage could not be completed.",
            "stage.cancelled": "This stage was cancelled.",
            "stage.progress": "Run activity updated.",
        }[event_type]

    raw_payload = event.payload if isinstance(event.payload, dict) else {}
    payload = {
        key: value
        for key in ("success", "operation_still_running")
        if type((value := raw_payload.get(key))) is bool
    }
    if raw_type in _IMAGE_EVENT_MESSAGES:
        payload.update(_public_image_event_payload(raw_type, raw_payload))
    return RunEventRead(
        id=str(event.id),
        run_id=str(event.run_id),
        sequence=int(event.sequence),
        event_type=event_type,
        step=public_stage(event.step),
        progress_percent=int(event.progress_percent or 0),
        message=message,
        payload=payload,
        created_at=event.created_at,
    )


def to_public_run_status(
    run: Any,
    *,
    event_sequence: int,
    provider_attributions: list[dict[str, Any]],
    execution_provenance: ExecutionProvenanceRead | None = None,
    targetless_result: dict[str, Any] | None = None,
    composition_provenance=None,
    pending_dimensionality_reduction_plan=None,
    pending_composition_plan=None,
    pending_image_plan=None,
) -> AnalysisRunRead:
    status = str(run.status)
    response = public_agent_response(getattr(run, "user_response_json", None), status)
    public_message = response.summary if response is not None else _RUN_STATUS_MESSAGES.get(status, "The run status was updated.")
    public_error = public_message if status in {"failed", "partially_completed"} else None
    safe_attributions = [ProviderAttributionRead.model_validate(item) for item in provider_attributions]
    return AnalysisRunRead(
        id=str(run.id),
        session_id=str(run.session_id),
        status=status,
        current_step=public_stage(run.current_step),
        progress_percent=int(run.progress_percent or 0),
        message=public_message,
        error_message=public_error,
        error_code=None,
        created_at=run.created_at,
        updated_at=run.updated_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        user_response=response,
        event_sequence=event_sequence,
        provider_attributions=safe_attributions,
        execution_provenance=execution_provenance,
        targetless_result=targetless_result,
        composition_provenance=composition_provenance,
        pending_dimensionality_reduction_plan=pending_dimensionality_reduction_plan,
        pending_composition_plan=pending_composition_plan,
        pending_image_plan=pending_image_plan,
    )


def to_public_chat_messages(rows: list[Any]) -> list[MessageRead]:
    messages: list[MessageRead] = []
    for row in rows:
        if row.role not in {"user", "assistant"}:
            continue
        if getattr(row, "tool_calls", None) is not None or getattr(row, "tool_results", None) is not None:
            continue
        content = str(row.content or "")
        if row.role == "assistant":
            content = sanitize_agent_text(content)
        messages.append(MessageRead(
            id=str(row.id), role=str(row.role), content=content, created_at=row.created_at
        ))
    return messages
