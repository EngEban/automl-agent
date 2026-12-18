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


class ClusteringVisualizationResponse(BaseModel):
    session_id: str
    run_id: str
    estimator_id: str
    x: str
    y: str
    row_count: int = Field(ge=0)
    sample_count: int = Field(ge=0)
    sampled: bool
    source_row_scope: str
    features: list[str] = Field(default_factory=list)
    cluster_summary: dict[str, Any] = Field(default_factory=dict)
    center_dimensions: list[str] = Field(default_factory=list)
    centers: list[dict[str, Any]] = Field(default_factory=list)
    centers_truncated: bool = False
    data: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DimensionalityReductionVisualizationResponse(BaseModel):
    session_id: str
    run_id: str
    result_artifact_id: str
    estimator_id: str
    estimator_name: str
    row_count: int = Field(ge=0)
    sample_count: int = Field(ge=0, le=2000)
    sampled: bool
    source_row_scope: str
    component_names: list[str] = Field(max_length=10_000)
    x_index: int
    y_index: int | None
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    data: list[dict[str, Any]] = Field(default_factory=list, max_length=2000)


class CompositeVisualizationResponse(DimensionalityReductionVisualizationResponse):
    clustering_estimator_id: str
    dr_model_artifact_id: str
    clustering_result_artifact_id: str
