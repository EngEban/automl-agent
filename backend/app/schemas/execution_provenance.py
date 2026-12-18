"""Strict public representation of persisted execution provenance."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from app.schemas.execution_configuration import CanonicalExecutionConfiguration


ExecutionOrigin = Literal[
    "standard_manual", "standard_ai_assisted", "targetless_manual", "agent"
]


class ProvenanceProviderAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_role: StrictStr
    provider_id: StrictStr
    provider_name: StrictStr
    profile_id: StrictStr | None = None
    profile_name: StrictStr | None = None
    model_identifier: StrictStr
    resolved_at: datetime


class PlanningAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: StrictStr
    provider: ProvenanceProviderAttribution


class EffectiveConfigurationSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_id: StrictStr
    validated_at: datetime
    # The union is additive: existing supervised snapshots still validate
    # unchanged, while a future targetless run can persist its separate contract.
    configuration: CanonicalExecutionConfiguration
    execution_provider: ProvenanceProviderAttribution | None = None
    # Added for explicit targetless execution identity. Kept optional so saved
    # supervised provenance snapshots retain their original shape and meaning.
    configuration_digest: StrictStr | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )


class ExecutionProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: StrictStr
    session_id: StrictStr
    origin: ExecutionOrigin
    created_at: datetime
    execution_provider_required: bool
    planning: PlanningAttribution | None = None
    rerun_of: StrictStr | None = None
    effective_configurations: list[EffectiveConfigurationSnapshot] = Field(
        default_factory=list, max_length=20
    )

    @model_validator(mode="after")
    def validate_origin_contract(self):
        is_agent = self.origin == "agent"
        if self.execution_provider_required != is_agent:
            raise ValueError("Execution provider requirement does not match run origin.")
        if (self.origin == "standard_ai_assisted") != (self.planning is not None):
            raise ValueError("Planning attribution does not match run origin.")
        if not is_agent and self.rerun_of is not None:
            raise ValueError("Only Agent runs can carry rerun lineage.")
        if not is_agent and len(self.effective_configurations) != 1:
            raise ValueError("Standard runs require exactly one effective configuration.")
        execution_ids = [item.execution_id for item in self.effective_configurations]
        if len(execution_ids) != len(set(execution_ids)):
            raise ValueError("Effective configuration IDs must be unique.")
        if any(
            item.configuration.session_id != self.session_id
            for item in self.effective_configurations
        ):
            raise ValueError("Effective configuration session does not match the run.")
        return self


class ExecutionProvenanceRead(ExecutionProvenance):
    """Owner-scoped public snapshot enriched from the existing Experiment FK."""

    experiment_ids: list[StrictStr] = Field(default_factory=list, max_length=100)
