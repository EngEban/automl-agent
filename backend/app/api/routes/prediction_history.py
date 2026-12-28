from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response, status

from app.api.deps import CurrentUser, DB
from app.db.models import PredictionHistoryOperation
from app.schemas.prediction_history import (
    PredictionHistoryBatchSummary,
    PredictionHistoryCreate,
    PredictionHistoryDetail,
    PredictionHistoryModelFilterPage,
    PredictionHistoryPage,
)
from app.services import prediction_history as history_service

router = APIRouter()


def _model_summary(model) -> dict:
    return {
        "model_version_id": model.model_version_ref,
        "model_name": model.model_name,
        "model_version": model.model_version,
        "status": model.status,
    }


def _history_item(operation: PredictionHistoryOperation) -> dict:
    raw_summary = dict(operation.summary_json or {})
    raw_summary.pop("_source", None)
    summary = (
        PredictionHistoryBatchSummary.model_validate(raw_summary)
        if operation.operation_type == "batch"
        else None
    )
    return {
        "id": operation.id,
        "operation_type": operation.operation_type,
        "status": operation.status,
        "created_at": operation.created_at,
        "duration_ms": operation.duration_ms,
        "batch_summary": summary,
        "models": [_model_summary(model) for model in operation.models],
    }


def _history_detail(operation: PredictionHistoryOperation) -> dict:
    return {
        **_history_item(operation),
        "models": [
            {
                **_model_summary(model),
                "duration_ms": model.duration_ms,
                "result": model.result_json,
                "error_code": model.error_code,
            }
            for model in operation.models
        ],
    }


@router.post("", response_model=PredictionHistoryDetail, status_code=status.HTTP_201_CREATED)
def create_history(
    payload: PredictionHistoryCreate,
    db: DB,
    current_user: CurrentUser,
) -> PredictionHistoryDetail:
    """Store prediction outputs only after verifying every model belongs to the user."""
    try:
        operation = history_service.create_prediction_history(
            db,
            owner_id=str(current_user.id),
            payload=payload,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Model version not found.") from exc
    return PredictionHistoryDetail.model_validate(_history_detail(operation))


@router.get("/model-versions", response_model=PredictionHistoryModelFilterPage)
def get_history_model_versions(
    db: DB,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1, le=1_000_000),
    page_size: int = Query(default=100, ge=1, le=100),
) -> PredictionHistoryModelFilterPage:
    """List bounded model-version snapshots already present in this user's history."""
    data = history_service.list_prediction_history_model_versions(
        db,
        owner_id=str(current_user.id),
        page=page,
        page_size=page_size,
    )
    return PredictionHistoryModelFilterPage.model_validate(data)


@router.get("", response_model=PredictionHistoryPage)
def get_history(
    db: DB,
    current_user: CurrentUser,
    page: int = Query(default=1, ge=1, le=1_000_000),
    page_size: int = Query(default=20, ge=1, le=100),
    operation_type: Literal["single", "comparison", "batch"] | None = Query(default=None),
    model_version_id: str | None = Query(default=None, min_length=36, max_length=36),
) -> PredictionHistoryPage:
    """Return one bounded page of current-user prediction history."""
    if model_version_id is not None:
        try:
            model_version_id = str(uuid.UUID(model_version_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=422, detail="Invalid model version filter.") from exc
    data = history_service.list_prediction_history(
        db,
        owner_id=str(current_user.id),
        page=page,
        page_size=page_size,
        operation_type=operation_type,
        model_version_id=model_version_id,
    )
    data["items"] = [_history_item(item) for item in data["items"]]
    return PredictionHistoryPage.model_validate(data)


@router.get("/{history_id}", response_model=PredictionHistoryDetail)
def get_history_detail(
    history_id: str,
    db: DB,
    current_user: CurrentUser,
) -> PredictionHistoryDetail:
    operation = history_service.get_prediction_history(
        db,
        owner_id=str(current_user.id),
        history_id=history_id,
    )
    if operation is None:
        raise HTTPException(status_code=404, detail="Prediction history record not found.")
    return PredictionHistoryDetail.model_validate(_history_detail(operation))


@router.delete("/{history_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_history(
    history_id: str,
    db: DB,
    current_user: CurrentUser,
) -> Response:
    deleted = history_service.delete_prediction_history(
        db,
        owner_id=str(current_user.id),
        history_id=history_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Prediction history record not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
