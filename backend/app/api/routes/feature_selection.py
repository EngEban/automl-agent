"""Authenticated Feature Selection recommendation and benchmark endpoints."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi import status as http_status

from app.api.deps import CurrentUser, DB
from app.db import crud
from app.schemas.feature_selection_benchmark import (
    BenchmarkAdoptionResponse,
    BenchmarkStatus,
    FeatureSelectionBenchmarkListResponse,
    FeatureSelectionBenchmarkRequest,
    FeatureSelectionBenchmarkResponse,
)
from app.schemas.feature_selection_recommendation import (
    FeatureSelectionRecommendationRequest,
    FeatureSelectionRecommendationResponse,
)
from app.services.core_execution_service import load_dataset
from app.services.feature_selection_benchmark import (
    BenchmarkError,
    adopt_candidate,
    cancel_benchmark,
    create_benchmark,
    get_benchmark,
    list_benchmarks,
)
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


# ---------------------------------------------------------------------------
# P3 Benchmark Backend
#
# POST   /benchmarks                                  create + queue (202)
# GET    /benchmarks                                  list (owner-scoped)
# GET    /benchmarks/{benchmark_id}                   status + results
# POST   /benchmarks/{benchmark_id}/cancel            cooperative cancel
# POST   /benchmarks/{benchmark_id}/candidates/{candidate_id}/adopt
#        convert a completed candidate into a pending P2 recommendation
#
# Creating a benchmark never trains a production model and adopting a
# candidate never executes a selector: approval still goes through the
# P2 recommendation lifecycle above. All mutating paths are covered by
# the existing expensive-endpoint rate limit ("/api/feature-selection/").
# ---------------------------------------------------------------------------



def _raise_benchmark_error(exc: BenchmarkError) -> None:
    raise HTTPException(
        status_code=exc.status_code,
        detail={"code": exc.code, "message": exc.detail},
    )


def _dispatch_benchmark(benchmark_id: str) -> None:
    from app.tasks.feature_selection_benchmark_tasks import (
        run_feature_selection_benchmark_task,
    )

    run_feature_selection_benchmark_task.apply_async(
        args=[benchmark_id], task_id=benchmark_id
    )


@router.post(
    "/benchmarks",
    response_model=FeatureSelectionBenchmarkResponse,
    status_code=http_status.HTTP_202_ACCEPTED,
)
def create_feature_selection_benchmark(
    payload: FeatureSelectionBenchmarkRequest,
    db: DB,
    current_user: CurrentUser,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", max_length=255
    ),
) -> FeatureSelectionBenchmarkResponse:
    """Queue a fair selector comparison; the baseline is added server-side."""
    session = crud.get_session(db, payload.session_id)
    if session is None or str(session.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Session not found")
    if session.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="Restore this archived dataset before running a benchmark.",
        )
    try:
        frame = load_dataset(db, session.id)
    except Exception as exc:
        logger.warning(
            "Feature-selection benchmark dataset could not be loaded "
            "(error_type=%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=409,
            detail="The saved dataset is unavailable for benchmarking.",
        ) from None
    try:
        response, _created = create_benchmark(
            db,
            owner_id=str(current_user.id),
            request=payload,
            frame=frame,
            stored_target=session.target_column,
            idempotency_key=idempotency_key,
            dispatcher=_dispatch_benchmark,
        )
        return response
    except BenchmarkError as exc:
        _raise_benchmark_error(exc)


@router.get(
    "/benchmarks",
    response_model=FeatureSelectionBenchmarkListResponse,
)
def list_feature_selection_benchmarks(
    db: DB,
    current_user: CurrentUser,
    session_id: str | None = Query(default=None, max_length=128),
    status: BenchmarkStatus | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=100_000),
) -> FeatureSelectionBenchmarkListResponse:
    """List the caller's benchmarks, newest first, without fold rows."""
    if session_id is not None:
        session = crud.get_session(db, session_id)
        if session is None or str(session.user_id) != str(current_user.id):
            raise HTTPException(status_code=404, detail="Session not found")
    return FeatureSelectionBenchmarkListResponse(
        benchmarks=list_benchmarks(
            db,
            owner_id=str(current_user.id),
            session_id=session_id,
            status=status,
            limit=limit,
            offset=offset,
        )
    )


@router.get(
    "/benchmarks/{benchmark_id}",
    response_model=FeatureSelectionBenchmarkResponse,
)
def read_feature_selection_benchmark(
    benchmark_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FeatureSelectionBenchmarkResponse:
    """Read benchmark status/progress/results including per-fold rows."""
    response = get_benchmark(
        db, benchmark_id=benchmark_id, owner_id=str(current_user.id)
    )
    if response is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    return response


@router.post(
    "/benchmarks/{benchmark_id}/cancel",
    response_model=FeatureSelectionBenchmarkResponse,
)
def cancel_feature_selection_benchmark(
    benchmark_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FeatureSelectionBenchmarkResponse:
    """Cancel queued work immediately; running work stops cooperatively."""
    try:
        return cancel_benchmark(
            db, benchmark_id=benchmark_id, owner_id=str(current_user.id)
        )
    except BenchmarkError as exc:
        _raise_benchmark_error(exc)


@router.post(
    "/benchmarks/{benchmark_id}/candidates/{candidate_id}/adopt",
    response_model=BenchmarkAdoptionResponse,
)
def adopt_feature_selection_benchmark_candidate(
    benchmark_id: str,
    candidate_id: str,
    db: DB,
    current_user: CurrentUser,
) -> BenchmarkAdoptionResponse:
    """Convert a completed candidate into a pending P2 recommendation.

    This never executes the selector and never approves anything; the
    returned recommendation must go through the explicit approval flow.
    """
    try:
        return adopt_candidate(
            db,
            benchmark_id=benchmark_id,
            candidate_id=candidate_id,
            owner_id=str(current_user.id),
            dataset_loader=load_dataset,
        )
    except BenchmarkError as exc:
        _raise_benchmark_error(exc)
