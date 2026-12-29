"""HTTP and provider-output schemas for optional execution planning."""
from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from app.schemas.execution_configuration import ExecutionConfiguration, ExecutionOptions
from app.schemas.execution_provenance import ProvenanceProviderAttribution


PlanSetting = Literal[
    "target_column",
    "task_type",
    "feature_selection",
    "preprocessing",
    "model_selection",
    "cv_folds",
    "cv_scoring",
    "tuning_enabled",
    "tuning_trials",
    "random_state",
]


class ExecutionPlanExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    setting: PlanSetting
    explanation: StrictStr = Field(min_length=1, max_length=500)


class ExecutionPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: StrictStr = Field(min_length=1, max_length=128)
    request: StrictStr = Field(min_length=1, max_length=2000)

    @field_validator("session_id")
    @classmethod
    def session_id_must_be_uuid(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError("session_id must be a valid UUID") from None

    @field_validator("request")
    @classmethod
    def request_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("request must not be blank")
        return value


class ExecutionPlanSuggestion(BaseModel):
    """Strict structured provider result using the existing options schema."""

    model_config = ConfigDict(extra="forbid")

    options: ExecutionOptions
    summary: StrictStr = Field(min_length=1, max_length=800)
    setting_explanations: list[ExecutionPlanExplanation] = Field(
        default_factory=list, max_length=12
    )


class ExecutionPlanResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: StrictStr = Field(min_length=1, max_length=800)
    suggested_options: ExecutionOptions
    validated_configuration: ExecutionConfiguration
    setting_explanations: list[ExecutionPlanExplanation] = Field(max_length=12)
    approval_token: StrictStr = Field(min_length=1, max_length=8192)
    plan_id: StrictStr
    planning_provider: ProvenanceProviderAttribution
