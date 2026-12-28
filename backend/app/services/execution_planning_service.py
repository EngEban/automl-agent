"""Optional, side-effect-free AI planning for Standard AutoML."""
from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping
from typing import Any

import pandas as pd
from pydantic import ValidationError
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import Session as DatasetSession
from app.schemas.execution_configuration import ExecutionNeedsInput
from app.schemas.execution_planning import (
    ExecutionPlanResponse,
    ExecutionPlanSuggestion,
)
from app.services import provider_runtime
from app.services.execution_configuration import validate_execution_configuration
from app.services.execution_provenance import issue_planning_approval_receipt

logger = logging.getLogger(__name__)
_MAX_CONTEXT_COLUMNS = 250


class ExecutionPlanningError(RuntimeError):
    """Safe planning error exposed by the API with its intended HTTP status."""

    def __init__(self, status_code: int, detail: dict[str, Any]) -> None:
        super().__init__(str(detail.get("message", "Execution planning failed.")))
        self.status_code = status_code
        self.detail = detail


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Make every JSON Schema object closed and require all nullable fields."""
    if isinstance(schema, dict):
        schema.pop("default", None)
        properties = schema.get("properties")
        if isinstance(properties, dict):
            schema["additionalProperties"] = False
            schema["required"] = list(properties)
        for value in schema.values():
            if isinstance(value, dict):
                _strict_schema(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        _strict_schema(item)
    return schema


def _response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "standard_execution_plan",
            "strict": True,
            "schema": _strict_schema(ExecutionPlanSuggestion.model_json_schema()),
        },
    }


def _dataset_metadata(
    frame: pd.DataFrame,
    *,
    stored_target: str | None,
    stored_task_type: str | None,
) -> dict[str, Any]:
    columns = [
        {"name": str(column)[:256], "dtype": str(frame.dtypes.iloc[index])[:64]}
        for index, column in enumerate(frame.columns[:_MAX_CONTEXT_COLUMNS])
    ]
    return {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns": columns,
        "omitted_column_count": max(0, len(frame.columns) - len(columns)),
        "saved_target": stored_target,
        "saved_task_type": (
            stored_task_type
            if stored_task_type in {"classification", "regression"}
            else None
        ),
    }


def _messages(request_text: str, metadata: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You are an optional AutoML planning assistant. Suggest only settings from the "
        "provided schema. Do not claim that training or analysis was performed. The "
        "dataset context contains metadata only; never invent data values or columns. "
        "Choose a target only from the listed columns. If the request and metadata do "
        "not identify a target or task confidently, leave that option null so the "
        "backend can ask the user. Explain each material setting briefly. Return only "
        "the required structured output."
    )
    user = json.dumps(
        {"request": request_text, "dataset_metadata": metadata},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _parse_suggestion(response: Any) -> ExecutionPlanSuggestion:
    choices = _value(response, "choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        raise ExecutionPlanningError(
            502,
            {
                "code": "malformed_provider_proposal",
                "message": "The planning provider returned no structured proposal. Try again.",
            },
        )
    message = _value(choices[0], "message")
    content = _value(message, "content") if message is not None else None
    if isinstance(content, Mapping):
        data = dict(content)
    elif isinstance(content, str):
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            data = None
    else:
        data = None
    if not isinstance(data, dict):
        raise ExecutionPlanningError(
            502,
            {
                "code": "malformed_provider_proposal",
                "message": "The planning provider returned malformed structured output. Try again.",
            },
        )
    try:
        return ExecutionPlanSuggestion.model_validate(data)
    except ValidationError as exc:
        option_errors = [
            error
            for error in exc.errors()
            if error.get("loc", ())[:1] == ("options",)
        ]
        if option_errors and any(
            error.get("type") in {
                "extra_forbidden",
                "literal_error",
                "greater_than",
                "greater_than_equal",
                "less_than",
                "less_than_equal",
                "value_error",
            }
            for error in option_errors
        ):
            raise ExecutionPlanningError(
                422,
                {
                    "code": "unsupported_configuration",
                    "message": "The proposal includes unsupported or incompatible execution settings. Revise the request and try again.",
                },
            ) from None
        raise ExecutionPlanningError(
            502,
            {
                "code": "malformed_provider_proposal",
                "message": "The planning provider returned an incomplete or unsupported proposal. Try again.",
            },
        ) from None


def generate_execution_plan(
    db: DBSession,
    *,
    session: DatasetSession,
    user_id: str,
    request_text: str,
    frame: pd.DataFrame,
) -> ExecutionPlanResponse:
    """Return a validated suggestion without creating or dispatching a run."""
    # Snapshot plain fields first: the caller must not hold row locks
    # (or even an open transaction) across the LLM call (CR2-02).
    session_id = str(session.id)
    stored_target = session.target_column
    stored_task_type = session.task_type
    try:
        provider = provider_runtime.resolve_assigned_provider(
            db,
            session_id=session_id,
            expected_user_id=str(user_id),
            agent_role="pipeline_agent",
        )
        # Provider resolution is a frozen snapshot; end the read
        # transaction so no pooled connection is held during the
        # potentially minutes-long provider call.
        db.rollback()
        raw_response = provider_runtime.complete_sync(
            provider,
            role="pipeline_agent",
            messages=_messages(
                request_text,
                _dataset_metadata(
                    frame,
                    stored_target=stored_target,
                    stored_task_type=stored_task_type,
                ),
            ),
            tools=None,
            response_format=_response_format(),
            timeout=float(settings.AGENT_LLM_TIMEOUT_SECONDS),
        )
    except provider_runtime.ProviderRuntimeError as exc:
        if exc.code in {
            "incompatible_provider_capabilities",
            "provider_capability_rejected",
        }:
            raise ExecutionPlanningError(
                422,
                {
                    "code": "unsupported_provider_capability",
                    "message": str(exc),
                },
            ) from None
        logger.info("Execution planning provider unavailable (code=%s)", exc.code)
        raise ExecutionPlanningError(
            503,
            {
                "code": "provider_unavailable",
                "message": str(exc),
            },
        ) from None

    suggestion = _parse_suggestion(raw_response)
    try:
        configuration = validate_execution_configuration(
            session_id,
            suggestion.options,
            frame,
            stored_target=stored_target,
            report_mode="standard",
        )
    except (TypeError, ValueError) as exc:
        raise ExecutionPlanningError(
            422,
            {
                "code": "unsupported_configuration",
                "message": str(exc),
            },
        ) from None

    if isinstance(configuration, ExecutionNeedsInput):
        raise ExecutionPlanningError(
            422,
            {
                "code": "target_selection_required",
                "message": configuration.error,
                "target_candidates": configuration.target_candidates,
            },
        )

    # The resolved provider object is intentionally not returned to the caller;
    # only its safe, credential-free attribution is placed in the signed receipt.
    plan_id = str(uuid.uuid4())
    provider_snapshot = provider.attribution(execution_attempt_id=plan_id)
    provider_snapshot.pop("execution_attempt_id", None)
    approval_token, _signed_plan_id = issue_planning_approval_receipt(
        plan_id=plan_id,
        user_id=str(user_id),
        session_id=session_id,
        configuration=configuration,
        provider_attribution=provider_snapshot,
    )
    return ExecutionPlanResponse(
        summary=suggestion.summary,
        suggested_options=suggestion.options,
        validated_configuration=configuration,
        setting_explanations=suggestion.setting_explanations,
        approval_token=approval_token,
        plan_id=plan_id,
        planning_provider=provider_snapshot,
    )
