"""Owned, read-only visualization data endpoints for the Results workspace."""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.db import crud
from app.schemas.visualizations import VisualizationResponse
from app.services.report_training_state import load_report_training_state
from app.services.visualization_service import CHART_TYPES, build_visualization, column_summaries

logger = logging.getLogger(__name__)
router = APIRouter()


def _owned_session(session_id: str, db: DB, current_user: CurrentUser):
    try:
        canonical_id = str(uuid.UUID(session_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    session = crud.get_session(db, canonical_id)
    if session is None or str(session.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    return session, canonical_id


def _load_owned_frame(session_id: str) -> pd.DataFrame:
    sessions_root = Path(settings.STORAGE_DIR, "sessions").resolve()
    try:
        session_dir = (sessions_root / session_id).resolve(strict=True)
        session_dir.relative_to(sessions_root)
        raw_path = (session_dir / "raw.pkl").resolve(strict=True)
        raw_path.relative_to(session_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.") from exc
    if not raw_path.is_file():
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.")
    try:
        frame = pd.read_pickle(raw_path)
    except Exception as exc:
        logger.warning("Visualization dataset could not be read (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.") from exc
    if not isinstance(frame, pd.DataFrame):
        raise HTTPException(status_code=409, detail="The saved dataset is unavailable for visualization.")
    return frame


@router.get("/{session_id}", response_model=VisualizationResponse)
def get_visualization(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    chart: Literal["histogram", "density", "category_frequency", "box", "scatter", "correlation", "missingness", "evaluation"] = "histogram",
    x: str | None = Query(default=None, max_length=255),
    y: str | None = Query(default=None, max_length=255),
    group: str | None = Query(default=None, max_length=255),
    size: str | None = Query(default=None, max_length=255),
    bins: int = Query(default=24, ge=5, le=80),
    bin_width: float | None = Query(default=None, gt=0, allow_inf_nan=False),
    histogram_mode: Literal["count", "density"] = "count",
    value_min: float | None = Query(default=None, allow_inf_nan=False),
    value_max: float | None = Query(default=None, allow_inf_nan=False),
    x_min: float | None = Query(default=None, allow_inf_nan=False),
    x_max: float | None = Query(default=None, allow_inf_nan=False),
    y_min: float | None = Query(default=None, allow_inf_nan=False),
    y_max: float | None = Query(default=None, allow_inf_nan=False),
    group_a: str | None = Query(default=None, max_length=255),
    group_b: str | None = Query(default=None, max_length=255),
    fit: Literal["none", "normal"] = "none",
    features: list[str] | None = Query(default=None, max_length=255),
    limit: int = Query(default=2000, ge=100, le=2000),
    run_id: str | None = Query(default=None, max_length=128),
) -> VisualizationResponse:
    session, canonical_id = _owned_session(session_id, db, current_user)
    if run_id is not None:
        run = crud.get_run(db, run_id)
        if run is None or str(run.session_id) != canonical_id or str(run.requested_by) != str(current_user.id):
            raise HTTPException(status_code=404, detail="Analysis run not found")
    frame = _load_owned_frame(canonical_id)
    training_state = load_report_training_state(canonical_id, run_id) if run_id else None
    try:
        chart_result = build_visualization(
            frame,
            chart=chart,
            x=x,
            y=y,
            group=group,
            size=size,
            bins=bins,
            bin_width=bin_width,
            histogram_mode=histogram_mode,
            value_min=value_min,
            value_max=value_max,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            group_a=group_a,
            group_b=group_b,
            fit=fit,
            limit=limit,
            features=[item.strip() for item in features if item.strip()] if features is not None else None,
            training_state=training_state,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return VisualizationResponse(
        session_id=canonical_id,
        run_id=run_id,
        target_column=session.target_column,
        task_type=session.task_type,
        columns=column_summaries(frame),
        available_charts=list(CHART_TYPES),
        **chart_result,
    )
