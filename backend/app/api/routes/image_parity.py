"""Image AutoML parity endpoints: recommendation, benchmark, compare."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.api.deps import DB, CurrentUser
from app.schemas.image_classification import ImageSplitConfig
from app.services import image_automl_service, image_dataset_service, image_error_analysis, image_onnx_service
from app.services.image_run_service import ImageRunError, queue_resume_run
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
    augmentation_label_safety_confirmed: bool = False


class ImageBenchmarkAdoptRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=64)
    # M3: explicit, recorded override to adopt a non-validation-best run.
    override_non_best: bool = False


class ImageAdaptiveSearchRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    max_trials: int = Field(default=4, ge=2, le=12)
    epochs: int = Field(default=6, ge=1, le=12)
    image_size: int = Field(default=128, ge=32, le=384)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    time_budget_minutes: int = Field(default=60, ge=5, le=1440)
    splits: Optional[ImageSplitConfig] = None
    confirm: bool = False
    augmentation_label_safety_confirmed: bool = False


def _owned_session(db, session_id: str, user_id: str):
    session = image_dataset_service.get_owned_image_session(
        db, session_id=session_id, user_id=user_id
    )
    if session is None:
        raise HTTPException(404, "Session not found")
    if session.archived_at is not None:
        raise HTTPException(409, "Restore this archived dataset first.")
    return session


@router.get("/sessions/{session_id}/image-automl/recommendation", response_model=dict)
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


@router.post("/image-automl/benchmark", status_code=202, response_model=dict)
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
            augmentation_label_safety_confirmed=payload.augmentation_label_safety_confirmed,
            dispatch=lambda run_id: run_image_training_task.apply_async(
                args=[run_id], task_id=run_id
            ),
        )
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.get("/image-automl/compare", response_model=dict)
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


@router.post("/image-automl/benchmark/{benchmark_id}/adopt", response_model=dict)
def adopt_image_benchmark_run(
    benchmark_id: str, payload: ImageBenchmarkAdoptRequest,
    db: DB, current_user: CurrentUser,
):
    try:
        return image_automl_service.adopt_benchmark_run(
            db, user_id=str(current_user.id),
            benchmark_id=benchmark_id, run_id=payload.run_id,
            override_non_best=payload.override_non_best,
        )
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.post("/image-automl/adaptive-search", status_code=202, response_model=dict)
def create_image_adaptive_search(payload: ImageAdaptiveSearchRequest, db: DB, current_user: CurrentUser):
    if not payload.confirm:
        raise HTTPException(422, "Adaptive search training requires explicit confirmation (confirm=true).")
    session = _owned_session(db, payload.session_id, str(current_user.id))
    try:
        return image_automl_service.create_adaptive_search(
            db, session=session, user_id=str(current_user.id),
            max_trials=payload.max_trials, epochs=payload.epochs,
            image_size=payload.image_size, seed=payload.seed,
            time_budget_minutes=payload.time_budget_minutes, splits=payload.splits,
            augmentation_label_safety_confirmed=payload.augmentation_label_safety_confirmed,
            dispatch=lambda run_id: run_image_training_task.apply_async(args=[run_id], task_id=run_id),
        )
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None


@router.post("/image-automl/adaptive-search/{search_id}/cancel", response_model=dict)
def cancel_image_adaptive_search(search_id: str, db: DB, current_user: CurrentUser):
    try:
        return image_automl_service.cancel_adaptive_search(
            db, user_id=str(current_user.id), search_id=search_id)
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None



class ImageGradCAMRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    relative_path: str = Field(min_length=1, max_length=1024)
    target_class: int | None = Field(default=None, ge=0, le=10000)


@router.get("/image-automl/runs/{run_id}/errors", response_model=dict)
def image_run_errors(run_id: str, db: DB, current_user: CurrentUser,
                     true_class: str | None = Query(default=None, max_length=255),
                     predicted_class: str | None = Query(default=None, max_length=255),
                     min_confidence: float = Query(default=0.0, ge=0, le=1),
                     max_confidence: float = Query(default=1.0, ge=0, le=1),
                     only_errors: bool = Query(default=True),
                     limit: int = Query(default=100, ge=1, le=200),
                     offset: int = Query(default=0, ge=0, le=100_000)):
    try:
        return image_error_analysis.get_run_error_analysis(
            db, user_id=str(current_user.id), run_id=run_id, true_class=true_class,
            predicted_class=predicted_class, min_confidence=min_confidence,
            max_confidence=max_confidence, only_errors=only_errors,
            limit=limit, offset=offset)
    except image_error_analysis.ImageExplanationError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None


@router.post("/image-automl/models/{model_version_id}/gradcam", response_model=dict)
def image_model_gradcam(model_version_id: str, payload: ImageGradCAMRequest,
                        db: DB, current_user: CurrentUser):
    session = _owned_session(db, payload.session_id, str(current_user.id))
    try:
        return image_error_analysis.explain_model_image(
            db, user_id=str(current_user.id), model_version_id=model_version_id,
            session=session, relative_path=payload.relative_path,
            target_class=payload.target_class)
    except image_error_analysis.ImageExplanationError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    except Exception as exc:
        raise HTTPException(422, str(exc)) from None



@router.post("/image-automl/runs/{run_id}/resume", status_code=202, response_model=dict)
def resume_image_run(run_id: str, db: DB, current_user: CurrentUser):
    from app.db.models import AnalysisRun
    original = db.get(AnalysisRun, run_id)
    if original is None or str(original.requested_by) != str(current_user.id):
        raise HTTPException(404, "Run not found")
    session = _owned_session(db, str(original.session_id), str(current_user.id))
    try:
        run = queue_resume_run(
            db, original_run=original, session=session, user_id=str(current_user.id),
            dispatch=lambda rid: run_image_training_task.apply_async(args=[rid], task_id=rid),
        )
    except ImageRunError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    return {"run_id": str(run.id), "resumed_from_run_id": run_id, "status": run.status}



@router.post("/image-automl/models/{model_version_id}/onnx", response_model=dict)
def export_image_model_onnx(model_version_id: str, db: DB, current_user: CurrentUser):
    try:
        return image_onnx_service.export_registered_model(
            db, user_id=str(current_user.id), model_version_id=model_version_id)
    except image_onnx_service.ImageExportError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None


@router.get("/image-automl/models/{model_version_id}/deployment", response_model=dict)
def image_model_deployment(model_version_id: str, db: DB, current_user: CurrentUser):
    try:
        return image_onnx_service.deployment_readiness(
            db, user_id=str(current_user.id), model_version_id=model_version_id)
    except image_onnx_service.ImageExportError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None


@router.get("/image-automl/models/{model_version_id}/onnx/download")
def download_image_model_onnx(model_version_id: str, db: DB, current_user: CurrentUser):
    from fastapi.responses import FileResponse
    try:
        readiness = image_onnx_service.deployment_readiness(
            db, user_id=str(current_user.id), model_version_id=model_version_id)
    except image_onnx_service.ImageExportError as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    # Resolve through the owned model record again inside export service path rules.
    from app.services.image_model_registry import get_image_model_record
    record = get_image_model_record(db, str(current_user.id), model_version_id, require_active=False)
    path = image_onnx_service.export_path_for(str(record.run.id), model_version_id)
    if not readiness["onnx_exported"] or not path.is_file():
        raise HTTPException(404, "ONNX export has not been created yet.")
    return FileResponse(path, media_type="application/octet-stream", filename="model.onnx")
