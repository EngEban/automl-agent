"""Pydantic schemas for API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from app.schemas.reports import ReportMode


class AnalyzeURLRequest(BaseModel):
    url: str = Field(..., description="Direct URL to CSV/JSON/Excel")
    target_column: Optional[str] = None
    report_mode: ReportMode = "standard"


class TaskResponse(BaseModel):
    task_id: str
    status: str = "queued"


class TaskStatus(BaseModel):
    task_id: str
    status: str
    event_sequence: int = 0
    step: Optional[str] = None
    progress: Optional[int] = None
    result: Optional[dict] = None
    error: Optional[str] = None
