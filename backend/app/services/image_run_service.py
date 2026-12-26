"""Queueing and persistence for image training runs (Phase 4).

An image training run is an ordinary ``AnalysisRun`` whose
``config_json`` carries ``execution_kind="image_classification"`` plus
the versioned image config snapshot (class order + dataset fingerprint
pinned at queue time).  The worker refuses to train if the dataset
changed under the snapshot.  Results register as an ordinary
Experiment + candidate ModelVersion with ``modality="image"``.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import func, select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db import crud
from app.db.models import Experiment, ModelVersion, Session as SessionModel
from app.schemas.image_classification import (
    ImageEvaluationSummary,
    ImageModelMetadata,
    ImageProvenance,
    ImageTrainingConfig,
)
from app.services.image_contracts import model_version_payloads, parse_dataset_meta
from app.services.image_dataset_service import (
    IMAGES_DIRNAME,
    ImageDatasetError,
    load_manifest,
)
from app.services.image_preprocessing import library_versions
from app.services.image_training import (
    ImageTrainingError,
    TrainingResult,
    validate_training_config,
)
from app.services.run_service import emit_event
from app.services.session_service import SESSIONS_DIR

EXECUTION_KIND = "image_classification"


class ImageRunError(ValueError):
    """Queue-time rejection with an HTTP-ish status for the route layer."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def images_root_for(session: SessionModel) -> Path:
    return (SESSIONS_DIR / str(session.id) / IMAGES_DIRNAME).resolve()


def checkpoint_path_for(run_id: str) -> Path:
    """Best-checkpoint location under MODEL_DIR, keyed by run."""
    return Path(settings.MODEL_DIR) / "image" / str(run_id) / "best.pt"


def resume_checkpoint_path_for(run_id: str) -> Path:
    return Path(settings.MODEL_DIR) / "image" / str(run_id) / "resume.pt"


def queue_resume_run(db, *, original_run, session, user_id, dispatch=None):
    """Queue a new run resuming an interrupted run's exact config/version."""
    from app.services.image_contracts import parse_run_config
    config_json = original_run.config_json if isinstance(original_run.config_json, dict) else {}
    if config_json.get("execution_kind") != EXECUTION_KIND:
        raise ImageRunError("Only image training runs can be resumed.", 422)
    if str(original_run.requested_by) != str(user_id) or str(original_run.session_id) != str(session.id):
        raise ImageRunError("Run not found.", 404)
    if original_run.status not in {"failed", "cancelled", "partially_completed"}:
        raise ImageRunError("Only interrupted image runs can be resumed.", 409)
    resume_path = resume_checkpoint_path_for(str(original_run.id))
    if not resume_path.is_file():
        raise ImageRunError("No resume checkpoint is available for this run.", 409)
    config = parse_run_config(config_json)
    return queue_image_training_run(
        db, session=session, user_id=user_id, config=config, dispatch=dispatch,
        extra_config={"image_resume": {"source_run_id": str(original_run.id),
                                       "dataset_version_id": str(original_run.dataset_version_id) if original_run.dataset_version_id else None}},
    )


def snapshot_config(
    session: SessionModel, config: ImageTrainingConfig
) -> ImageTrainingConfig:
    """Pin class order + dataset fingerprint from the stored dataset."""
    if getattr(session, "modality", "tabular") != "image":
        raise ImageRunError("This dataset is not an image dataset.", 409)
    try:
        meta = parse_dataset_meta(session.dataset_meta)
        manifest = load_manifest(session)
    except Exception as exc:
        raise ImageRunError(f"Image dataset is unavailable: {exc}", 409) from exc
    if manifest.get("dataset_fingerprint") != meta.dataset_fingerprint:
        raise ImageRunError(
            "Image dataset manifest does not match its metadata.", 409
        )
    if config.class_names and config.class_names != meta.class_names:
        raise ImageRunError(
            "Training config class_names do not match the dataset classes."
        )
    if (
        config.dataset_fingerprint
        and config.dataset_fingerprint != meta.dataset_fingerprint
    ):
        raise ImageRunError(
            "Training config dataset_fingerprint does not match the dataset."
        )
    snapshot = config.model_copy(
        update={
            "class_names": list(meta.class_names),
            "dataset_fingerprint": meta.dataset_fingerprint,
        }
    )
    try:
        validate_training_config(
            snapshot,
            class_names=meta.class_names,
            total_images=meta.total_images,
        )
    except ImageTrainingError as exc:
        raise ImageRunError(str(exc)) from exc
    return snapshot


def count_active_image_runs(db: DBSession, user_id: str) -> int:
    from app.db.models import AnalysisRun

    rows = db.scalars(
        select(AnalysisRun).where(
            AnalysisRun.requested_by == user_id,
            AnalysisRun.status.in_(("queued", "running", "cancelling")),
        )
    ).all()
    return sum(
        1
        for row in rows
        if isinstance(row.config_json, dict)
        and row.config_json.get("execution_kind") == EXECUTION_KIND
    )


def queue_image_training_run(
    db: DBSession,
    *,
    session: SessionModel,
    user_id: str,
    config: ImageTrainingConfig,
    idempotency_key: str | None = None,
    dispatch: Callable[[str], None] | None = None,
    exclude_run_id: str | None = None,
    extra_config: dict | None = None,
) -> Any:
    """Create the queued AnalysisRun snapshot and dispatch the task.

    ``dispatch`` is injectable for tests; production passes the Celery
    task's ``apply_async`` wrapper from the route layer.
    ``exclude_run_id`` ignores one active run (the unified Agent run
    handing off to a separate training run after plan approval); it
    never ignores any other active work.
    """
    if str(session.user_id) != str(user_id):
        raise ImageRunError("Session not found.", 404)
    if session.archived_at is not None:
        raise ImageRunError(
            "Restore this archived dataset before starting training.", 409
        )
    if idempotency_key is not None:
        existing = crud.get_run_by_idempotency_key(db, user_id, idempotency_key)
        if existing is not None:
            existing_config = (
                existing.config_json if isinstance(existing.config_json, dict) else {}
            )
            if (
                existing_config.get("execution_kind") != EXECUTION_KIND
                or str(existing.session_id) != str(session.id)
            ):
                raise ImageRunError(
                    "This idempotency key was already used for a different "
                    "run request.",
                    409,
                )
            return existing
    benchmark_id = (extra_config or {}).get("image_benchmark", {}).get("benchmark_id") \
        if isinstance((extra_config or {}).get("image_benchmark"), dict) else None
    active = crud.get_active_run_for_session(db, session.id, user_id)
    active_same_benchmark = bool(
        benchmark_id and active is not None
        and isinstance(active.config_json, dict)
        and (active.config_json.get("image_benchmark") or {}).get("benchmark_id") == benchmark_id
    )
    if active is not None and str(active.id) != str(exclude_run_id) and not active_same_benchmark:
        raise ImageRunError(
            "An analysis is already active for this dataset.", 409
        )
    if not benchmark_id and count_active_image_runs(db, user_id) >= settings.IMAGE_TRAIN_MAX_ACTIVE_PER_USER:
        raise ImageRunError(
            "Too many active image training runs. Wait for one to finish "
            "or cancel it.",
            429,
        )
    active_for_user = crud.count_active_runs_for_user(db, user_id)
    if exclude_run_id is not None and active is not None:
        # The handing-off Agent run completes as soon as training is
        # queued, so it must not consume the user's active-run budget.
        active_for_user -= 1
    if not benchmark_id and active_for_user >= settings.MAX_ACTIVE_RUNS_PER_USER:
        raise ImageRunError(
            "Too many active analysis runs. Wait for one to finish or cancel it.",
            429,
        )
    snapshot = snapshot_config(session, config)
    run_id = str(uuid.uuid4())
    run_config = {
        "execution_kind": EXECUTION_KIND,
        "image": snapshot.model_dump(mode="json"),
        "image_provenance": {
            "queued_config_snapshot": True,
            "dataset_fingerprint": snapshot.dataset_fingerprint,
            "class_names": list(snapshot.class_names),
            "seed": snapshot.seed,
            "library_versions": library_versions(),
        },
    }
    if extra_config:
        run_config.update(extra_config)
    run = crud.create_run(
        db,
        id=run_id,
        session_id=session.id,
        requested_by=user_id,
        status="queued",
        idempotency_key=idempotency_key,
        task_id=run_id,
        config_json=run_config,
    )
    emit_event(
        db,
        run.id,
        "run.created",
        step="created",
        progress=0,
        message="Image classification training run created.",
        payload={"execution_kind": EXECUTION_KIND, "architecture": snapshot.architecture},
    )
    emit_event(
        db,
        run.id,
        "run.queued",
        step="queued",
        progress=0,
        message="Image classification training run queued.",
        payload={"execution_kind": EXECUTION_KIND},
    )
    if dispatch is not None:
        dispatch(run.id)
    return run


def register_image_model(
    db: DBSession,
    *,
    run: Any,
    session: SessionModel,
    config: ImageTrainingConfig,
    result: TrainingResult,
    evaluation: ImageEvaluationSummary | None = None,
    selection_evaluation: ImageEvaluationSummary | None = None,
) -> ModelVersion:
    """Register the best checkpoint as a candidate image ModelVersion.

    ``evaluation`` is the final held-out report (test when available);
    ``selection_evaluation`` is the validation-split summary that model
    selection (benchmark ranking, adaptive search) is allowed to use.
    The test summary is never a selection input.
    """
    metadata = ImageModelMetadata(
        architecture=config.architecture,
        class_names=list(result.class_names),
        preprocessing=config.preprocessing,
        checkpoint=result.checkpoint,
        provenance=ImageProvenance(
            dataset_fingerprint=config.dataset_fingerprint or "0" * 64,
            session_id=str(session.id),
            run_id=str(run.id),
            seed=config.seed,
            pretrained=bool(result.provenance.get("pretrained", {}).get("loaded")),
            pretrained_weights=(
                config.pretrained_weights
                if result.provenance.get("pretrained", {}).get("loaded")
                else None
            ),
            library_versions=library_versions(),
        ),
    )
    # Registry gate (Phase 7): only a checkpoint that already lives in
    # this run's MODEL_DIR/image/<run_id>/ directory, with matching
    # filename/size/SHA-256, may be registered.  A tampered or misplaced
    # file fails here instead of becoming an unloadable registry row.
    from app.services.image_model_registry import (
        verify_checkpoint_for_registration,
    )

    verify_checkpoint_for_registration(
        checkpoint_path=result.checkpoint_path,
        run_id=str(run.id),
        metadata=metadata,
    )
    schema_json, parameters_json, metrics_json = model_version_payloads(
        metadata, evaluation, config
    )
    # Training history/provenance ride in parameters_json next to the
    # config so results/reports can render curves without event scans.
    parameters_json["image_training"] = {
        "history": result.history_dicts(),
        "best_epoch": result.best_epoch,
        "best_metric_name": result.best_metric_name,
        "best_metric_value": result.best_metric_value,
        "stopped_early": result.stopped_early,
        "device": result.device,
        "device_info": result.provenance.get("device_info"),
        "effective_batch_size": result.effective_batch_size,
        "split_provenance": result.split_provenance,
        "provenance": result.provenance,
    }
    if evaluation is not None:
        metrics_json["image_evaluation"] = evaluation.model_dump(mode="json")
    if selection_evaluation is not None:
        # Selection metrics live under their own key so ranking code can
        # never silently fall back to the final (test) evaluation.
        metrics_json["image_selection"] = selection_evaluation.model_dump(
            mode="json"
        )
    experiment = crud.create_experiment(
        db,
        run_id=run.id,
        session_id=session.id,
        name=f"Image_{config.architecture}",
        config_json={
            "task_type": "image_classification",
            "target": "image_label",
            "image": config.model_dump(mode="json"),
        },
        commit=False,
    )
    # Serialize version assignment per dataset like tabular registration.
    db.execute(
        select(SessionModel.id)
        .where(SessionModel.id == session.id)
        .with_for_update()
    ).scalar_one()
    latest = db.scalar(
        select(func.max(ModelVersion.version))
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .where(
            Experiment.session_id == session.id,
            ModelVersion.model_name == config.architecture,
            ModelVersion.modality == "image",
        )
    )
    version = crud.create_model_version(
        db,
        experiment_id=experiment.id,
        version=int(latest or 0) + 1,
        modality="image",
        model_name=config.architecture,
        artifact_uri=str(result.checkpoint_path),
        schema_json=schema_json,
        metrics_json=metrics_json,
        parameters_json=parameters_json,
        lifecycle_status="candidate",
        commit=False,
    )
    db.commit()
    db.refresh(version)
    return version


__all__ = [
    "EXECUTION_KIND",
    "ImageDatasetError",
    "ImageRunError",
    "checkpoint_path_for",
    "count_active_image_runs",
    "images_root_for",
    "queue_image_training_run",
    "register_image_model",
    "persist_evaluation_artifact",
    "snapshot_config",
]


def persist_evaluation_artifact(
    db: DBSession,
    *,
    session: SessionModel,
    run: Any,
    payload: dict[str, Any],
) -> Any:
    """Store the evaluation document as a session artifact (reports)."""
    report_dir = Path(settings.REPORT_DIR) / "image" / str(run.id)
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "evaluation.json"
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp_path, path)
    artifact = crud.create_artifact(
        db,
        session_id=session.id,
        artifact_type="image_evaluation",
        file_path=str(path),
        meta={
            "run_id": str(run.id),
            "architecture": payload.get("architecture"),
            "model_version_id": payload.get("model_version_id"),
            "evaluated_on": payload.get("evaluation", {}).get("evaluated_on"),
            "accuracy": payload.get("evaluation", {}).get("accuracy"),
            "macro_f1": payload.get("evaluation", {}).get("macro_f1"),
        },
    )
    return artifact
