from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from app.api.deps import CurrentUser, DB
from app.schemas.model_registry import ModelRegistryDetailRead, ModelRegistryPageRead
from app.services.model_registry import get_model_registry_detail, list_model_registry

router = APIRouter()


@router.get("", response_model=ModelRegistryPageRead)
def list_registered_models(
    db: DB,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    run_id: UUID | None = None,
    search: str | None = Query(default=None, max_length=100),
    task_type: Literal["classification", "regression"] | None = None,
    sort_by: Literal["created_at", "model_name", "version"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
) -> ModelRegistryPageRead:
    return list_model_registry(
        db,
        str(current_user.id),
        page=page,
        page_size=page_size,
        run_id=str(run_id) if run_id is not None else None,
        search=search,
        task_type=task_type,
        sort_by=sort_by,
        sort_order=sort_order,
    )


@router.get("/{model_version_id}", response_model=ModelRegistryDetailRead)
def get_registered_model(
    model_version_id: UUID,
    db: DB,
    current_user: CurrentUser,
) -> ModelRegistryDetailRead:
    model = get_model_registry_detail(db, str(current_user.id), str(model_version_id))
    if model is None:
        raise HTTPException(status_code=404, detail="Model version not found.")
    return model
