from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.api.deps import CurrentUser, DB
from app.db.crud import (
    get_experiment,
    get_model_version,
    get_session,
    list_model_versions,
)
from app.schemas.predict import PredictRequest, PredictResponse, PredictSingleRequest
from app.services import inference_service

logger = logging.getLogger(__name__)
router = APIRouter()

_MAX_PREDICT_RECORDS = 10_000


def _owned_session_or_404(db: DB, session_id: str, user_id: str):
    session = get_session(db, session_id)
    if session is None or str(session.user_id) != str(user_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


def _predict_records(
    model_version_id: str,
    records: list[dict],
    db: DB,
    current_user: CurrentUser,
    *,
    strict_schema: bool = False,
) -> PredictResponse:
    """Run inference only for a model owned by the authenticated user."""
    model_version = get_model_version(db, model_version_id)
    if model_version is None:
        raise HTTPException(status_code=404, detail="Model version not found.")

    experiment = get_experiment(db, model_version.experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Model version not found.")

    try:
        _owned_session_or_404(db, experiment.session_id, current_user.id)
    except HTTPException as exc:
        # Keep this response identical to an absent model version so the API
        # does not reveal whether another user's model identifier is valid.
        raise HTTPException(status_code=404, detail="Model version not found.") from exc
    
    if len(records) > _MAX_PREDICT_RECORDS:
        raise HTTPException(
            status_code=413,
            detail=f"Too many records. Maximum {_MAX_PREDICT_RECORDS} per request.",
        )

    try:
        if strict_schema:
            return inference_service.run_inference(
                db,
                model_version_id,
                records,
                strict_schema=True,
            )
        return inference_service.run_inference(db, model_version_id, records)
    except inference_service.ModelArtifactUnavailable as exc:
        raise HTTPException(status_code=409, detail="The selected model artifact is unavailable.") from exc
    except inference_service.InvalidPredictionInput as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Model version not found.") from exc
    except Exception as exc:
        logger.exception("Prediction failed for model version %s", model_version_id)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc


@router.post("/{model_version_id}", response_model=PredictResponse)
def predict(
    model_version_id: str,
    payload: PredictRequest,
    db: DB,
    current_user: CurrentUser,
) -> PredictResponse:
    """Compatibility batch endpoint; the Model Playground uses the single-record route."""
    return _predict_records(model_version_id, payload.records, db, current_user)


@router.post("/{model_version_id}/single", response_model=PredictResponse)
def predict_single(
    model_version_id: str,
    payload: PredictSingleRequest,
    db: DB,
    current_user: CurrentUser,
) -> PredictResponse:
    """Predict one record after exact schema and value validation."""
    return _predict_records(
        model_version_id,
        [payload.record],
        db,
        current_user,
        strict_schema=True,
    )


@router.get("/models/{session_id}", response_model=list[dict])
def list_models_for_session(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
) -> list[dict]:
    """List registered models only for a session owned by the user."""
    _owned_session_or_404(db, session_id, current_user.id)
    models = list_model_versions(db, session_id)
    return [
        {
            "id": model.id,
            "model_name": model.model_name,
            "version": model.version,
            "metrics": model.metrics_json,
            "status": model.lifecycle_status,
        }
        for model in models
    ]
