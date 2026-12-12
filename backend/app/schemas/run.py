from __future__ import annotations
from datetime import datetime
from typing import Optional, Any
from pydantic import BaseModel, Field
from app.schemas.agent_response import AgentUserResponse
from app.schemas.execution_provenance import ExecutionProvenanceRead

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


class RunHistoryItemRead(BaseModel):
    id: str
    session_id: str
    dataset_name: str
    status: str
    progress_percent: int
    task_type: Optional[str]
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
