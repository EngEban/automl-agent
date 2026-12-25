from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.image_classification import (
    ImageEvaluationSummary,
    ImageModelMetadata,
    ImageTrainingConfig,
)


class ModelRegistryItemRead(BaseModel):
    id: str
    model_name: str | None
    version: int
    lifecycle_status: str
    modality: Literal["tabular", "image"] = "tabular"
    experiment_id: str
    experiment_name: str | None
    experiment_created_at: datetime
    run_id: str
    session_id: str
    dataset_name: str | None
    task_type: str | None
    target_column: str | None
    created_at: datetime
    metrics: dict[str, Any]
    version_count: int = Field(default=1, ge=1)
    artifact_available: bool
    bundle_format_version: int | None
    artifact_format_version: int | None = None
    manifest_schema_version: int | None = None
    estimator_id: str | None = None
    legacy_model_name: str | None = None
    supported_operations: dict[str, list[str]] = Field(default_factory=dict)
    output_semantics: dict[str, str] = Field(default_factory=dict)
    probability_available: bool | None = None
    new_row_inference: bool = False
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    dependency_compatibility: Literal["verified", "unverified", "incompatible"] = "unverified"
    # Image models only (modality="image"): architecture and ordered class
    # names for selection UIs; full contracts live on the detail response.
    image_architecture: str | None = None
    image_class_names: list[str] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class ModelFeatureMetadataRead(BaseModel):
    logical_type: Literal["date_like"]


class ModelRegistryDetailRead(ModelRegistryItemRead):
    feature_schema: dict[str, str]
    feature_metadata: dict[str, ModelFeatureMetadataRead] = Field(default_factory=dict)
    training_configuration: dict[str, Any]
    hyperparameters: dict[str, Any]
    versions: list[ModelRegistryItemRead] = Field(default_factory=list)
    # Image models only: the full recorded contracts (architecture,
    # preprocessing, state_dict checkpoint identity, provenance, training
    # config, evaluation).  None for tabular models, and None with
    # dependency_compatibility="incompatible" when the stored image
    # metadata no longer validates.
    image_model: ImageModelMetadata | None = None
    image_config: ImageTrainingConfig | None = None
    image_evaluation: ImageEvaluationSummary | None = None


class ModelRegistryPageRead(BaseModel):
    items: list[ModelRegistryItemRead]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_more: bool
