"""Authenticated, read-only Feature Selection recommendation endpoint."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.api.deps import CurrentUser, DB
from app.db import crud
from app.schemas.feature_selection_recommendation import (
    FeatureSelectionRecommendationRequest,
    FeatureSelectionRecommendationResponse,
)
from app.services.core_execution_service import load_dataset
from app.services.feature_selection_recommendation import (
    RecommendationGenerationError,
    generate_feature_selection_recommendation,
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
) -> FeatureSelectionRecommendationResponse:
    """Return a proposal without creating a run or changing session state."""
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
        return generate_feature_selection_recommendation(
            payload,
            frame,
            stored_target=session.target_column,
        )
    except RecommendationGenerationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
