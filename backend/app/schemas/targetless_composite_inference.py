"""Contracts for inference on a completed targetless composition."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CompositeInferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    records: list[dict[str, Any]] = Field(min_length=1, max_length=1_000)


class CompositeModelRead(BaseModel):
    run_id: str
    dr_model_artifact_id: str
    dr_result_artifact_id: str
    clustering_model_artifact_id: str
    clustering_result_artifact_id: str
    dr_estimator_id: str
    clustering_estimator_id: str
    input_columns: list[str]
    input_feature_schema: dict[str, str]
    feature_metadata: dict[str, dict[str, str]] = Field(default_factory=dict)
    prepared_feature_names: list[str]
    component_names: list[str]
    clustering_input_columns: list[str]
    dr_operations: list[str]
    clustering_operations: list[str]
    prediction_available: bool
    dependency_versions: dict[str, str]


class CompositeInferenceResponse(BaseModel):
    operation: Literal["composite_prediction"] = "composite_prediction"
    run_id: str
    dr_estimator_id: str
    clustering_estimator_id: str
    row_count: int
    component_names: list[str]
    coordinates: list[list[float]]
    cluster_assignments: list[int]
    row_indices: list[int]
    duration_seconds: float
    chunked: bool
    batch_size: int
    estimated_workspace_bytes: int
    warnings: list[str] = Field(default_factory=list)
    prediction_available: bool = True
