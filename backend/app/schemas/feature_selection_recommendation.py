"""Versioned request and response contracts for Advanced recommendations."""
from __future__ import annotations

from typing import Any, Literal
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from app.schemas.execution_configuration import ExecutionOptions
from app.schemas.feature_selection import FeatureSelectionConfig, FeatureSelectionRequest


class FeatureSelectionRecommendationRequest(BaseModel):
    """Read-only recommendation input, separate from executable Core options."""

    model_config = ConfigDict(extra="forbid")

    session_id: StrictStr = Field(min_length=1, max_length=128)
    selection_request: FeatureSelectionRequest
    options: ExecutionOptions = Field(default_factory=ExecutionOptions)

    @field_validator("session_id")
    @classmethod
    def session_id_must_be_uuid(cls, value: str) -> str:
        try:
            return str(UUID(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError("session_id must be a valid UUID") from None

    @model_validator(mode="after")
    def reject_ambiguous_legacy_selector(self):
        if self.options.feature_selection is not None:
            raise ValueError(
                "Put manual selection in selection_request.config; options.feature_selection "
                "is reserved for the legacy training contract."
            )
        return self


class DatasetFingerprintRead(BaseModel):
    """Safe content identity summary; never includes dataset values."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["available", "unavailable"]
    algorithm: StrictStr
    sha256: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reason: StrictStr | None = None
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_status_payload(self):
        if self.status == "available" and (self.sha256 is None or self.reason is not None):
            raise ValueError("Available fingerprints require a digest and no reason.")
        if self.status == "unavailable" and (self.sha256 is not None or not self.reason):
            raise ValueError("Unavailable fingerprints require a reason and no digest.")
        return self


class PlannedFallbackAttempt(BaseModel):
    """One materialized attempt of the approved fallback plan.

    The configurations are derived deterministically by the server from the
    proposed configuration and the planned chain, and are exactly what
    training may execute after explicit approval — nothing beyond this list.
    """

    model_config = ConfigDict(extra="forbid")

    method: StrictStr
    configuration: FeatureSelectionConfig | None = None
    policy_selected: bool = False


class FeatureSelectionRecommendationResponse(BaseModel):
    """A proposal only; it cannot be passed to Core as an execution receipt."""

    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["melyron.feature_selection.recommendation.v2"] = (
        "melyron.feature_selection.recommendation.v2"
    )
    recommendation_id: StrictStr = Field(
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
    )
    context_digest: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    request_mode: Literal["manual", "auto"]
    proposed_configuration: FeatureSelectionConfig | None
    policy_version: StrictStr | None
    policy_rule_id: StrictStr | None
    decision_reason: StrictStr
    decision_inputs: dict[str, Any]
    estimated_transformed_width: int | None = Field(default=None, ge=0)
    planned_fallback_chain: list[StrictStr] = Field(default_factory=list)
    planned_fallback_attempts: list[PlannedFallbackAttempt] = Field(
        default_factory=list
    )
    dataset_fingerprint: DatasetFingerprintRead
    applicability_status: Literal["applicable", "not_applicable", "unresolved"]
    applicability_reason: StrictStr
    proposal_status: Literal["proposal_only"] = "proposal_only"
    execution_status: Literal[
        "not_executed", "reserved_for_training", "authorization_consumed"
    ] = "not_executed"
    lifecycle_status: Literal[
        "pending",
        "approved",
        "reserved",
        "rejected",
        "expired",
        "stale",
        "consumed",
    ] = "pending"
    created_at: datetime | None = None
    expires_at: datetime | None = None
    approved_at: datetime | None = None
    approved_by: StrictStr | None = None
    rejected_at: datetime | None = None
    rejected_by: StrictStr | None = None
    expired_at: datetime | None = None
    stale_at: datetime | None = None
    stale_reason: StrictStr | None = None
    consumed_at: datetime | None = None
    reserved_at: datetime | None = None
    released_at: datetime | None = None
    release_reason: StrictStr | None = None
    reservation_count: int = Field(default=0, ge=0)
    training_run_id: StrictStr | None = None
    last_training_run_id: StrictStr | None = None
