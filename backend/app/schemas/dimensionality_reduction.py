"""Bounded result, manifest, and playground contracts for DR artifacts."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictStr


class DimensionalityReductionSummaryRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    estimator_id: StrictStr
    manifest_schema_version: int = 3
    fitted_row_count: int = Field(ge=1)
    input_shape: list[int] = Field(min_length=2, max_length=2)
    output_shape: list[int] = Field(min_length=2, max_length=2)
    input_feature_count: int = Field(ge=1)
    prepared_feature_count: int = Field(ge=1)
    component_count: int = Field(ge=1)
    output_feature_names: list[StrictStr] = Field(min_length=1, max_length=10_000)
    source_row_scope: StrictStr
    source_row_id_kind: StrictStr
    estimator_statistics: dict[str, Any] = Field(default_factory=dict)
    resource_estimates: dict[str, int] = Field(default_factory=dict)


class DimensionalityReductionRowRead(BaseModel):
    row_index: int = Field(ge=0)
    source_row_id: str | int | float | bool | None
    values: dict[str, float]


class DimensionalityReductionResultsPageRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str = "dimensionality_reduction_results"
    output_scope: str = "fitted_rows"
    source_row_scope: StrictStr
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=200)
    total: int = Field(ge=0)
    component_names: list[StrictStr] = Field(min_length=1, max_length=50)
    items: list[DimensionalityReductionRowRead] = Field(max_length=200)


class DimensionalityReductionManifestRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_schema_version: int = 3
    estimator_id: StrictStr
    estimator_parameters: dict[str, Any]
    input_columns: list[StrictStr] = Field(min_length=1, max_length=500)
    input_feature_schema: dict[str, str]
    prepared_feature_names: list[StrictStr] = Field(min_length=1, max_length=25_000)
    output_feature_names: list[StrictStr] = Field(min_length=1, max_length=10_000)
    input_shape: list[int] = Field(min_length=2, max_length=2)
    output_shape: list[int] = Field(min_length=2, max_length=2)
    preprocessing: dict[str, Any]
    capabilities: dict[str, bool]
    estimator_statistics: dict[str, Any]
    dependency_versions: dict[str, str]
    dependency_compatibility: str


class DimensionalityReductionTransformRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1, max_length=1_000)


class DimensionalityReductionTransformResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str = "transform"
    estimator_id: StrictStr
    output_feature_names: list[StrictStr] = Field(min_length=1, max_length=10_000)
    records: list[dict[str, float]] = Field(max_length=1_000)


class DimensionalityReductionInverseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, float]] = Field(min_length=1, max_length=1_000)


class DimensionalityReductionInverseResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str = "inverse_transform"
    estimator_id: StrictStr
    output_space: str = "prepared_feature_space"
    output_feature_names: list[StrictStr] = Field(min_length=1, max_length=25_000)
    records: list[dict[str, float]] = Field(max_length=1_000)
