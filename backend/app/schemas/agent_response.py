from __future__ import annotations

from typing import Literal
from urllib.parse import parse_qsl, urlsplit
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DimensionalityReductionAgentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    session_id: str
    status: str
    estimator_id: str
    estimator_name: str
    fitted_row_count: int = Field(ge=0)
    raw_selected_feature_count: int = Field(ge=1)
    prepared_feature_count: int = Field(ge=1)
    output_component_count: int = Field(ge=1)
    output_component_names: list[str] = Field(default_factory=list, max_length=50)
    diagnostics: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    resource_usage: dict[str, int | float] = Field(default_factory=dict)
    model_artifact_id: str | None = None
    result_artifact_id: str | None = None
    report_available: bool = False
    notebook_available: bool = False


class CompositionAgentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    session_id: str
    status: str
    dr_estimator_id: str
    clustering_estimator_id: str
    fitted_row_count: int | None = Field(default=None, ge=0)
    prepared_feature_count: int | None = Field(default=None, ge=1)
    dr_component_count: int | None = Field(default=None, ge=1)
    cluster_summary: dict[str, int | float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    stages: list[dict] = Field(default_factory=list, max_length=2)
    report_available: bool = False
    notebook_available: bool = False


class AgentResultLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=80)
    href: str = Field(min_length=1, max_length=500)

    @field_validator("href")
    @classmethod
    def href_must_be_an_internal_workspace_link(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.path not in {"/workspace/results", "/workspace/reports"} or parsed.scheme or parsed.netloc or parsed.fragment:
            raise ValueError("Result links must point to a workspace result page.")
        if "\\" in value or any(char in value for char in "\r\n"):
            raise ValueError("Result link is invalid.")
        query = parse_qsl(parsed.query, keep_blank_values=True)
        if len(query) != 2 or {name for name, _ in query} != {"session_id", "run_id"}:
            raise ValueError("Result links must identify one session and run.")
        try:
            for name, identifier in query:
                if name in {"session_id", "run_id"}:
                    uuid.UUID(identifier)
        except (ValueError, TypeError):
            raise ValueError("Result links must use valid workspace identifiers.") from None
        return value


class AgentUserResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimensionality_reduction: DimensionalityReductionAgentSummary | None = None
    composition: CompositionAgentSummary | None = None

    outcome: Literal[
        "answered",
        "completed",
        "partial",
        "failed",
        "cancelled",
        "awaiting_input",
        "awaiting_approval",
    ]
    summary: str = Field(min_length=1, max_length=500)
    achievements: list[str] = Field(default_factory=list, max_length=20)
    results: list[AgentResultLink] = Field(default_factory=list, max_length=10)
    limitations: list[str] = Field(default_factory=list, max_length=20)
    next_action: str | None = Field(default=None, max_length=300)
