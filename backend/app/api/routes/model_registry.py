from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.api.deps import CurrentUser, DB
from app.schemas.model_registry import (
    ModelRegistryDetailRead,
    ModelRegistryItemRead,
    ModelRegistryPageRead,
)
from app.schemas.model_catalog import ModelCatalogEntryRead
from app.services.model_registry import (
    InvalidModelLifecycleTransition,
    archive_model_version,
    get_model_registry_artifact_path,
    get_model_registry_detail,
    list_model_registry,
    promote_model_version,
    restore_model_version,
)
from app.services.image_model_registry import ImageModelError
from app.services.model_catalog import list_model_catalog

router = APIRouter()


@router.get("/catalog", response_model=list[ModelCatalogEntryRead])
def list_available_estimators(
    current_user: CurrentUser,
    task_type: Literal[
        "classification",
        "regression",
        "clustering",
        "anomaly_detection",
        "dimensionality_reduction",
        "image_classification",
    ] | None = None,
) -> list[ModelCatalogEntryRead]:
    """Return capabilities for the currently supported estimator catalog."""
    del current_user  # Authentication protects the model options like other /models routes.
    return list_model_catalog(task_type)


@router.get("", response_model=ModelRegistryPageRead)
def list_registered_models(
    db: DB,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1, le=1_000_000),
    page_size: int = Query(default=25, ge=1, le=100),
    run_id: UUID | None = None,
    session_id: UUID | None = None,
    search: str | None = Query(default=None, max_length=100),
    task_type: Literal[
        "classification", "regression", "image_classification"
    ] | None = None,
    modality: Literal["tabular", "image"] | None = None,
    active_only: bool = False,
    sort_by: Literal["created_at", "model_name", "version"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
) -> ModelRegistryPageRead:
    return list_model_registry(
        db,
        str(current_user.id),
        page=page,
        page_size=page_size,
        run_id=str(run_id) if run_id is not None else None,
        session_id=str(session_id) if session_id is not None else None,
        search=search,
        task_type=task_type,
        modality=modality,
        active_only=active_only,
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


@router.get("/{model_version_id}/download")
def download_registered_model_artifact(
    model_version_id: UUID,
    db: DB,
    current_user: CurrentUser,
) -> FileResponse:
    model_id = str(model_version_id)
    model = get_model_registry_detail(db, str(current_user.id), model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model version not found.")
    try:
        artifact_path = get_model_registry_artifact_path(
            db, str(current_user.id), model_id
        )
    except ImageModelError as exc:
        # Integrity/metadata failure on an image checkpoint: fail closed.
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if artifact_path is None:
        raise HTTPException(status_code=404, detail="Model artifact is unavailable.")
    # Image checkpoints are PyTorch state_dict files (.pt); tabular
    # bundles keep their historical .pkl download name.
    suffix = ".pt" if model.modality == "image" else ".pkl"
    return FileResponse(
        artifact_path,
        media_type="application/octet-stream",
        filename=f"model_{model_id}{suffix}",
    )


def _apply_lifecycle_action(action, model_version_id: UUID, db: DB, current_user: CurrentUser) -> ModelRegistryItemRead:
    try:
        model = action(db, str(current_user.id), str(model_version_id))
    except InvalidModelLifecycleTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if model is None:
        raise HTTPException(status_code=404, detail="Model version not found.")
    return model


@router.post("/{model_version_id}/promote", response_model=ModelRegistryItemRead)
def promote_registered_model(
    model_version_id: UUID,
    db: DB,
    current_user: CurrentUser,
) -> ModelRegistryItemRead:
    return _apply_lifecycle_action(
        promote_model_version, model_version_id, db, current_user
    )


@router.post("/{model_version_id}/archive", response_model=ModelRegistryItemRead)
def archive_registered_model(
    model_version_id: UUID,
    db: DB,
    current_user: CurrentUser,
) -> ModelRegistryItemRead:
    return _apply_lifecycle_action(
        archive_model_version, model_version_id, db, current_user
    )


@router.post("/{model_version_id}/restore", response_model=ModelRegistryItemRead)
def restore_registered_model(
    model_version_id: UUID,
    db: DB,
    current_user: CurrentUser,
) -> ModelRegistryItemRead:
    return _apply_lifecycle_action(
        restore_model_version, model_version_id, db, current_user
    )


# Activate/deactivate are the lifecycle verbs image (and tabular) UIs use:
# activate promotes a version to production within its family (demoting
# the previous production version), deactivate archives it.  Archived
# versions must be restored before they can be activated again.
@router.post("/{model_version_id}/activate", response_model=ModelRegistryItemRead)
def activate_registered_model(
    model_version_id: UUID,
    db: DB,
    current_user: CurrentUser,
) -> ModelRegistryItemRead:
    return _apply_lifecycle_action(
        promote_model_version, model_version_id, db, current_user
    )


@router.post("/{model_version_id}/deactivate", response_model=ModelRegistryItemRead)
def deactivate_registered_model(
    model_version_id: UUID,
    db: DB,
    current_user: CurrentUser,
) -> ModelRegistryItemRead:
    return _apply_lifecycle_action(
        archive_model_version, model_version_id, db, current_user
    )
