"""Validation for safe replay of saved Agent requests."""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from app.schemas.chat import ChatRequest

RERUNNABLE_STATUSES = frozenset({"succeeded", "partially_completed", "failed"})


def reusable_agent_request(config_json: Any) -> dict[str, Any] | None:
    """Return only validated user-selected request fields from a saved run."""
    if not isinstance(config_json, dict) or config_json.get("legacy_analysis") is True:
        return None
    options = config_json.get("analysis_options", {})
    if not isinstance(options, dict):
        return None
    report_mode = config_json.get("report_mode", "standard")
    if report_mode is None:
        report_mode = "standard"
    try:
        request = ChatRequest.model_validate({
            "message": config_json.get("message"),
            "mode": config_json.get("mode"),
            "analysis_options": options if options else None,
            "report_mode": report_mode,
        })
    except ValidationError:
        return None
    return {
        "message": request.message,
        "mode": request.mode,
        "analysis_options": (
            request.analysis_options.model_dump(exclude_none=True)
            if request.analysis_options is not None
            else {}
        ),
        "report_mode": request.report_mode or "standard",
    }


def reusable_image_config(config_json: Any) -> dict[str, Any] | None:
    if not isinstance(config_json, dict):
        return None
    if config_json.get("execution_kind") != "image_classification":
        return None
    raw = config_json.get("image")
    if not isinstance(raw, dict):
        return None
    try:
        from app.schemas.image_classification import ImageTrainingConfig

        return ImageTrainingConfig.model_validate(raw).model_dump(mode="json")
    except Exception:
        return None


def can_rerun_run(status: str, config_json: Any) -> bool:
    return status in RERUNNABLE_STATUSES and (
        reusable_agent_request(config_json) is not None
        or reusable_image_config(config_json) is not None
    )
