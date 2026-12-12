"""Typed response contracts for bounded, session-owned visualizations."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class VisualizationColumn(BaseModel):
    name: str
    dtype: str
    kind: str
    missing_count: int = Field(ge=0)
    unique_count: int = Field(ge=0)


class VisualizationResponse(BaseModel):
    session_id: str
    run_id: str | None = None
    row_count: int = Field(ge=0)
    sample_count: int = Field(ge=0)
    sampled: bool = False
    target_column: str | None = None
    task_type: str | None = None
    columns: list[VisualizationColumn] = Field(default_factory=list)
    available_charts: list[str] = Field(default_factory=list)
    chart_type: str
    x: str | None = None
    y: str | None = None
    group: str | None = None
    size: str | None = None
    data: list[dict[str, Any]] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
