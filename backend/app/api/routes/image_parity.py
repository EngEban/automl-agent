"""Image AutoML parity endpoints: recommendation, benchmark, compare."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.api.deps import DB, CurrentUser
from app.schemas.image_classification import ImageSplitConfig
from app.services import image_automl_service, image_dataset_service
from app.services.image_run_service import ImageRunError
from app.tasks.image_tasks import run_image_training_task

router = APIRouter()


class ImageBenchmarkRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    max_candidates: int = Field(default=4, ge=2, le=6)
    epochs: int = Field(default=8, ge=1, le=50)
    image_size: int = Field(default=160, ge=32, le=384)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    splits: Optional[ImageSplitConfig] = None
    # Explicit approval gate: benchmark training is expensive.
    confirm: bool = False


class ImageBenchmarkAdoptRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=64)


def _owned_session(db, session_id: str, user_id: str):
    session = image_dataset_service.get_owned_image_session(
        db, session_id=session_id, user_id=user_id
    )
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.archived_at is not None:
        raise HTTPException(409, "Restore this archived dataset first.")
    return session


@router.get("/sessions/{session_id}/image-automl/recommendation")
def image_automl_recommendation(
    session_id: str, db: DB, current_user: CurrentUser,
    max_candidates: int = Query(default=6, ge=2, le=6),
    epochs: int = Query(default=8, ge=1, le=50),
    image_size: int = Query(default=160, ge=32, le=384),
):
    session = _owned_session(db, session_id, str(current_user.id))
    try:
        return image_automl_service.recommend_candidates(
            session, max_candidates=max_candidates, epochs=epochs,
            image_size=image_size,
        )
    except Exception as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/image-automl/benchmark", status_code=202)
def create_image_benchmark(
    payload: ImageBenchmarkRequest, db: DB, current_user: CurrentUser
):
    if not payload.confirm:
        raise HTTPException(
            422,
            "Benchmark training requires explicit confirmation (confirm=true).",
        )
    session = _owned_session(db, payload.session_id, str(current_user.id))
    try:
        return image_automl_service.create_benchmark(
            db,
            session=session,
            user_id=str(current_user.id),
            max_candidates=payload.max_candidates,
            epochs=payload.epochs,
            image_size=payload.image_size,
            seed=payload.seed,
            splits=payload.splits,
            dispatch=lambda run_id: run_image_training_task.apply_async(
                args=[run_id], task_id=run_id
            ),
        )
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.get("/image-automl/compare")
def compare_image_runs(
    db: DB, current_user: CurrentUser,
    benchmark_id: str | None = Query(default=None, max_length=64),
    session_id: str | None = Query(default=None, max_length=64),
    run_ids: str | None = Query(default=None, max_length=1024),
):
    parsed = [r.strip() for r in run_ids.split(",") if r.strip()] if run_ids else None
    return image_automl_service.compare_runs(
        db, user_id=str(current_user.id), run_ids=parsed,
        benchmark_id=benchmark_id, session_id=session_id,
    )


@router.post("/image-automl/benchmark/{benchmark_id}/adopt")
def adopt_image_benchmark_run(
    benchmark_id: str, payload: ImageBenchmarkAdoptRequest,
    db: DB, current_user: CurrentUser,
):
    try:
        return image_automl_service.adopt_benchmark_run(
            db, user_id=str(current_user.id),
            benchmark_id=benchmark_id, run_id=payload.run_id,
        )
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
