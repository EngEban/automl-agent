from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class ModelRegistryItemRead(BaseModel):
    id: str
    model_name: str | None
    version: int
    lifecycle_status: str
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
    artifact_available: bool
    bundle_format_version: int | None

    model_config = ConfigDict(from_attributes=True)


class ModelRegistryDetailRead(ModelRegistryItemRead):
    feature_schema: dict[str, str]
    training_configuration: dict[str, Any]
    hyperparameters: dict[str, Any]


class ModelRegistryPageRead(BaseModel):
    items: list[ModelRegistryItemRead]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_more: bool
