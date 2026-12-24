"""Authenticated Feature Selection recommendation lifecycle endpoints."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Header, HTTPException

from app.api.deps import CurrentUser, DB
from app.db import crud
from app.schemas.feature_selection_recommendation import (
    FeatureSelectionRecommendationRequest,
    FeatureSelectionRecommendationResponse,
)
from app.services.core_execution_service import load_dataset
from app.services.feature_selection_recommendation import (
    RecommendationGenerationError,
    RecommendationLifecycleError,
    approve_recommendation,
    create_persisted_recommendation,
    get_recommendation,
    reject_recommendation,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/recommendation",
    response_model=FeatureSelectionRecommendationResponse,
)
def recommend_feature_selection(
    payload: FeatureSelectionRecommendationRequest,
    db: DB,
    current_user: CurrentUser,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", max_length=255
    ),
) -> FeatureSelectionRecommendationResponse:
    """Persist a pending proposal without creating a run or fitting a selector."""
    session = crud.get_session(db, payload.session_id)
    if session is None or str(session.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    if session.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before requesting a recommendation.",
        )
    try:
        frame = load_dataset(db, session.id)
    except Exception as exc:
        logger.warning(
            "Feature-selection recommendation dataset could not be loaded (error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=409,
            detail="The saved dataset is unavailable for recommendation.",
        ) from None
    try:
        return create_persisted_recommendation(
            db,
            owner_id=str(current_user.id),
            request=payload,
            frame=frame,
            stored_target=session.target_column,
            idempotency_key=idempotency_key,
        )
    except RecommendationGenerationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RecommendationLifecycleError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.detail},
        ) from None


def _raise_lifecycle_error(exc: RecommendationLifecycleError) -> None:
    raise HTTPException(
        status_code=exc.status_code,
        detail={"code": exc.code, "message": exc.detail},
    ) from None


@router.get(
    "/recommendations/{recommendation_id}",
    response_model=FeatureSelectionRecommendationResponse,
)
def read_feature_selection_recommendation(
    recommendation_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FeatureSelectionRecommendationResponse:
    response = get_recommendation(
        db, recommendation_id=recommendation_id, owner_id=str(current_user.id)
    )
    if response is None:
        raise HTTPException(status_code=404, detail="Recommendation not found")
    return response


@router.post(
    "/recommendations/{recommendation_id}/approve",
    response_model=FeatureSelectionRecommendationResponse,
)
def approve_feature_selection_recommendation(
    recommendation_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FeatureSelectionRecommendationResponse:
    try:
        return approve_recommendation(
            db,
            recommendation_id=recommendation_id,
            owner_id=str(current_user.id),
            dataset_loader=load_dataset,
        )
    except RecommendationLifecycleError as exc:
        _raise_lifecycle_error(exc)


@router.post(
    "/recommendations/{recommendation_id}/reject",
    response_model=FeatureSelectionRecommendationResponse,
)
def reject_feature_selection_recommendation(
    recommendation_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FeatureSelectionRecommendationResponse:
    try:
        return reject_recommendation(
            db, recommendation_id=recommendation_id, owner_id=str(current_user.id)
        )
    except RecommendationLifecycleError as exc:
        _raise_lifecycle_error(exc)
