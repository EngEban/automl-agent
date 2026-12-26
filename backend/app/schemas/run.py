from __future__ import annotations
from datetime import datetime
from typing import Optional, Any
from pydantic import BaseModel, Field
from app.schemas.agent_response import AgentUserResponse
from app.schemas.execution_provenance import ExecutionProvenanceRead
from app.schemas.execution_configuration import TargetlessExecutionOptions, TargetlessExecutionResultRead
from app.schemas.targetless_composition import CompositionProvenance, TargetlessCompositionConfiguration


class PendingDimensionalityReductionPlan(BaseModel):
    plan_id: str
    options: TargetlessExecutionOptions


class PendingCompositionPlan(BaseModel):
    plan_id: str
    configuration: TargetlessCompositionConfiguration


class PendingImagePlan(BaseModel):
    plan_id: str
    architecture: str
    epochs: int
    batch_size: int
    image_size: int
    class_names: list[str] = Field(default_factory=list)
    training_mode: str
    augmentation: dict[str, Any] = Field(default_factory=dict)

class AnalysisRunCreate(BaseModel):
    session_id: str


class ProviderAttributionRead(BaseModel):
    agent_role: str
    provider_id: str
    provider_name: str
    profile_id: str | None = None
    profile_name: str | None = None
    model_identifier: str
    resolved_at: datetime

class AnalysisRunRead(BaseModel):
    id: str
    session_id: str
    status: str
    current_step: Optional[str]
    progress_percent: int
    message: Optional[str]
    error_message: Optional[str]
    error_code: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    user_response: Optional[AgentUserResponse] = None
    event_sequence: int = 0
    provider_attributions: list[ProviderAttributionRead] = Field(default_factory=list)
    execution_provenance: ExecutionProvenanceRead | None = None
    targetless_result: TargetlessExecutionResultRead | None = None
    composition_provenance: CompositionProvenance | None = None
    pending_dimensionality_reduction_plan: PendingDimensionalityReductionPlan | None = None
    pending_composition_plan: PendingCompositionPlan | None = None
    pending_image_plan: PendingImagePlan | None = None

    model_config = {"from_attributes": True}

class RunEventRead(BaseModel):
    id: str
    run_id: str
    sequence: int
    event_type: str
    step: Optional[str]
    progress_percent: int
    message: Optional[str]
    payload: dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True}


class DimensionalityReductionHistorySummary(BaseModel):
    estimator_name: str
    fitted_row_count: int
    raw_selected_feature_count: int
    prepared_feature_count: int
    output_component_count: int
    output_component_names: list[str] = Field(default_factory=list, max_length=50)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float
    warnings: list[str] = Field(default_factory=list, max_length=20)
    resource_usage: dict[str, int | float] = Field(default_factory=dict)
    model_artifact_id: str | None = None
    result_artifact_id: str | None = None
    report_artifact_id: str | None = None
    notebook_artifact_id: str | None = None


class RunHistoryItemRead(BaseModel):
    id: str
    session_id: str
    dataset_name: str
    session_archived: bool = False
    status: str
    progress_percent: int
    operation_kind: Optional[str] = None
    task_type: Optional[str]
    estimator_id: Optional[str] = None
    anomaly_summary: dict[str, Any] | None = None
    dimensionality_reduction_summary: DimensionalityReductionHistorySummary | None = None
    composition_summary: dict[str, Any] | None = None
    target_column: Optional[str]
    created_at: datetime
    updated_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    current_step: Optional[str] = None
    error_summary: Optional[str] = None
    can_rerun: bool = False
    user_response: Optional[AgentUserResponse] = None
    provider_attributions: list[ProviderAttributionRead] = Field(default_factory=list)


class RunHistoryPageRead(BaseModel):
    items: list[RunHistoryItemRead]
    page: int
    page_size: int
    total: int
    total_pages: int
    has_next: bool
    has_previous: bool
