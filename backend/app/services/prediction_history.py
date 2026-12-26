"""Persistent, owner-scoped Playground prediction history without input retention."""
from __future__ import annotations

from typing import Literal

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session as DBSession, selectinload

from app.db.models import (
    Experiment,
    ModelVersion,
    PredictionHistoryModelResult,
    PredictionHistoryOperation,
    Session as DatasetSession,
)
from app.config.settings import settings
from app.schemas.prediction_history import PredictionHistoryCreate

HistoryType = Literal["single", "comparison", "batch"]
_MAX_PAGE = 1_000_000
_MAX_PAGE_SIZE = 100


def _owned_model_snapshot(db: DBSession, model_version_id: str, owner_id: str) -> ModelVersion:
    model = db.get(ModelVersion, model_version_id)
    if model is None:
        raise LookupError("Model version not found.")
    experiment = db.get(Experiment, model.experiment_id)
    if experiment is None:
        raise LookupError("Model version not found.")
    dataset_session = db.get(DatasetSession, experiment.session_id)
    if dataset_session is None or str(dataset_session.user_id) != str(owner_id):
        raise LookupError("Model version not found.")
    return model


def create_prediction_history(
    db: DBSession,
    *,
    owner_id: str,
    payload: PredictionHistoryCreate,
) -> PredictionHistoryOperation:
    """Persist bounded result metadata after verifying ownership of every version."""
    model_snapshots = [
        _owned_model_snapshot(db, item.model_version_id, owner_id)
        for item in payload.models
    ]
    # Bounded retention (CR2-16): rotate the oldest operations beyond
    # the per-user cap instead of growing without limit.
    total = int(
        db.scalar(
            select(func.count(PredictionHistoryOperation.id)).where(
                PredictionHistoryOperation.user_id == str(owner_id)
            )
        )
        or 0
    )
    excess = total - settings.PREDICTION_HISTORY_MAX_PER_USER + 1
    if excess > 0:
        oldest = db.scalars(
            select(PredictionHistoryOperation.id)
            .where(PredictionHistoryOperation.user_id == str(owner_id))
            .order_by(
                PredictionHistoryOperation.created_at.asc(),
                PredictionHistoryOperation.id.asc(),
            )
            .limit(excess)
        ).all()
        if oldest:
            db.execute(
                delete(PredictionHistoryOperation).where(
                    PredictionHistoryOperation.id.in_(oldest)
                )
            )
            db.flush()
    operation = PredictionHistoryOperation(
        user_id=str(owner_id),
        operation_type=payload.operation_type,
        status=payload.status,
        duration_ms=payload.duration_ms,
        # Results are client-reported, not server-verified; mark the
        # provenance so the record is never mistaken for an audit log.
        summary_json={
            **(
                payload.batch_summary.model_dump()
                if payload.batch_summary is not None
                else {}
            ),
            "_source": "client_reported",
        },
        models=[
            PredictionHistoryModelResult(
                position=position,
                model_version_ref=str(model.id),
                model_name=model.model_name,
                model_version=model.version,
                status=model_input.status,
                duration_ms=model_input.duration_ms,
                result_json=(
                    model_input.result.model_dump(exclude_none=True)
                    if model_input.result is not None
                    else None
                ),
                error_code=model_input.error_code,
            )
            for position, (model, model_input) in enumerate(zip(model_snapshots, payload.models, strict=True))
        ],
    )
    db.add(operation)
    db.commit()
    db.refresh(operation)
    return operation


def get_prediction_history(
    db: DBSession,
    *,
    owner_id: str,
    history_id: str,
) -> PredictionHistoryOperation | None:
    statement = (
        select(PredictionHistoryOperation)
        .options(selectinload(PredictionHistoryOperation.models))
        .where(
            PredictionHistoryOperation.id == history_id,
            PredictionHistoryOperation.user_id == str(owner_id),
        )
    )
    return db.scalar(statement)


def list_prediction_history(
    db: DBSession,
    *,
    owner_id: str,
    page: int = 1,
    page_size: int = 20,
    operation_type: HistoryType | None = None,
    model_version_id: str | None = None,
) -> dict:
    if not 1 <= page <= _MAX_PAGE or not 1 <= page_size <= _MAX_PAGE_SIZE:
        raise ValueError("Invalid prediction history page.")

    filters = [PredictionHistoryOperation.user_id == str(owner_id)]
    if operation_type is not None:
        filters.append(PredictionHistoryOperation.operation_type == operation_type)
    if model_version_id is not None:
        filters.append(
            select(PredictionHistoryModelResult.id)
            .where(
                PredictionHistoryModelResult.operation_id == PredictionHistoryOperation.id,
                PredictionHistoryModelResult.model_version_ref == model_version_id,
            )
            .exists()
        )

    total = int(
        db.scalar(
            select(func.count(PredictionHistoryOperation.id)).where(*filters)
        )
        or 0
    )
    statement = (
        select(PredictionHistoryOperation)
        .options(selectinload(PredictionHistoryOperation.models))
        .where(*filters)
        .order_by(
            PredictionHistoryOperation.created_at.desc(),
            PredictionHistoryOperation.id.desc(),
        )
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    total_pages = (total + page_size - 1) // page_size
    return {
        "items": list(db.scalars(statement).all()),
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "has_next": page < total_pages,
        "has_previous": page > 1,
    }


def list_prediction_history_model_versions(
    db: DBSession,
    *,
    owner_id: str,
    page: int = 1,
    page_size: int = 100,
) -> dict:
    if not 1 <= page <= _MAX_PAGE or not 1 <= page_size <= _MAX_PAGE_SIZE:
        raise ValueError("Invalid prediction history model page.")

    owner_filter = PredictionHistoryOperation.user_id == str(owner_id)
    total = int(
        db.scalar(
            select(func.count(func.distinct(PredictionHistoryModelResult.model_version_ref)))
            .join(
                PredictionHistoryOperation,
                PredictionHistoryOperation.id == PredictionHistoryModelResult.operation_id,
            )
            .where(owner_filter)
        )
        or 0
    )
    rows = db.execute(
        select(
            PredictionHistoryModelResult.model_version_ref,
            PredictionHistoryModelResult.model_name,
            PredictionHistoryModelResult.model_version,
        )
        .join(
            PredictionHistoryOperation,
            PredictionHistoryOperation.id == PredictionHistoryModelResult.operation_id,
        )
        .where(owner_filter)
        .group_by(
            PredictionHistoryModelResult.model_version_ref,
            PredictionHistoryModelResult.model_name,
            PredictionHistoryModelResult.model_version,
        )
        .order_by(
            PredictionHistoryModelResult.model_name,
            PredictionHistoryModelResult.model_version,
            PredictionHistoryModelResult.model_version_ref,
        )
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    total_pages = (total + page_size - 1) // page_size
    return {
        "items": [
            {
                "model_version_id": model_ref,
                "model_name": model_name,
                "model_version": model_version,
            }
            for model_ref, model_name, model_version in rows
        ],
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "has_next": page < total_pages,
        "has_previous": page > 1,
    }


def delete_prediction_history(
    db: DBSession,
    *,
    owner_id: str,
    history_id: str,
) -> bool:
    operation = db.scalar(
        select(PredictionHistoryOperation).where(
            PredictionHistoryOperation.id == history_id,
            PredictionHistoryOperation.user_id == str(owner_id),
        )
    )
    if operation is None:
        return False
    db.delete(operation)
    db.commit()
    return True
