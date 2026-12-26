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


_ALLOWED_EXTRA_CONFIG_KEYS = frozenset({
    "image_benchmark", "image_adaptive_search", "image_resume", "_rerun_of",
})
# Sequential benchmark reservations are bounded; adaptive trials queue
# one at a time under the same benchmark identity.
_MAX_ACTIVE_SAME_BENCHMARK = 6


def _benchmark_identity(config_json: Any) -> tuple[str | None, Any]:
    if not isinstance(config_json, dict):
        return None, None
    benchmark = config_json.get("image_benchmark")
    if not isinstance(benchmark, dict):
        return None, None
    return benchmark.get("benchmark_id"), benchmark.get("candidate_index")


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

    CR3-17: caps are checked under the user+session row locks so
    concurrent queues cannot race past them; a benchmark's sequential
    candidates count as one unit against the caps (bounded, and never
    a bypass when other work already fills the budget); idempotency
    replay must carry the identical config snapshot; a dispatch
    failure fails the run instead of leaving it queued forever.
    """
    if str(session.user_id) != str(user_id):
        raise ImageRunError("Session not found.", 404)
    if session.archived_at is not None:
        raise ImageRunError(
            "Restore this archived dataset before starting training.", 409
        )
    extra_config = dict(extra_config or {})
    unknown_keys = set(extra_config) - _ALLOWED_EXTRA_CONFIG_KEYS
    if unknown_keys:
        raise ImageRunError(
            f"Unsupported run config keys: {sorted(unknown_keys)}", 422
        )
    benchmark = extra_config.get("image_benchmark")
    benchmark_id = benchmark.get("benchmark_id") if isinstance(benchmark, dict) else None
    candidate_index = (
        benchmark.get("candidate_index") if isinstance(benchmark, dict) else None
    )
    # Snapshot (file/manifest reads) before taking row locks.
    snapshot = snapshot_config(session, config)
    snapshot_dump = snapshot.model_dump(mode="json")

    from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
    from app.db.models import AnalysisRun, User

    locked_user = db.scalars(
        select(User).where(User.id == str(user_id)).with_for_update()
        .execution_options(populate_existing=True)
    ).first()
    if locked_user is None or not locked_user.is_active or locked_user.deactivated_at is not None:
        db.rollback()
        raise ImageRunError("This account is not active.", 403)
    locked_session = db.scalars(
        select(SessionModel).where(SessionModel.id == str(session.id))
        .with_for_update().execution_options(populate_existing=True)
    ).first()
    if locked_session is None or str(locked_session.user_id) != str(user_id):
        db.rollback()
        raise ImageRunError("Session not found.", 404)
    if locked_session.archived_at is not None:
        db.rollback()
        raise ImageRunError(
            "Restore this archived dataset before starting training.", 409
        )
    session = locked_session

    if idempotency_key is not None:
        existing = crud.get_run_by_idempotency_key(db, user_id, idempotency_key)
        if existing is not None:
            existing_config = (
                existing.config_json if isinstance(existing.config_json, dict) else {}
            )
            if (
                existing_config.get("execution_kind") != EXECUTION_KIND
                or str(existing.session_id) != str(session.id)
                or existing_config.get("image") != snapshot_dump
            ):
                db.rollback()
                raise ImageRunError(
                    "This idempotency key was already used for a different "
                    "run request.",
                    409,
                )
            db.rollback()
            return existing

    active_runs = list(db.scalars(
        select(AnalysisRun).where(
            AnalysisRun.requested_by == str(user_id),
            AnalysisRun.status.in_(tuple(ACTIVE_RUN_STATUSES)),
        )
    ).all())

    def _same_benchmark(run: Any) -> bool:
        return bool(
            benchmark_id
            and _benchmark_identity(run.config_json)[0] == benchmark_id
        )

    same_benchmark_runs = [r for r in active_runs if _same_benchmark(r)]
    if len(same_benchmark_runs) >= _MAX_ACTIVE_SAME_BENCHMARK:
        db.rollback()
        raise ImageRunError(
            "This benchmark already has the maximum active candidates.", 429
        )
    if candidate_index is not None and any(
        _benchmark_identity(r.config_json)[1] == candidate_index
        for r in same_benchmark_runs
    ):
        db.rollback()
        raise ImageRunError(
            "This benchmark candidate is already queued.", 409
        )
    if "image_adaptive_search" in extra_config and same_benchmark_runs:
        db.rollback()
        raise ImageRunError(
            "An adaptive trial is already active for this search.", 409
        )
    session_active = [
        r for r in active_runs
        if str(r.session_id) == str(session.id)
        and str(r.id) != str(exclude_run_id)
        and not _same_benchmark(r)
    ]
    if session_active:
        db.rollback()
        raise ImageRunError(
            "An analysis is already active for this dataset.", 409
        )
    # Caps: same-benchmark sequential reservations count as one unit,
    # but other active work always counts, benchmark or not.
    counted = [
        r for r in active_runs
        if str(r.id) != str(exclude_run_id) and not _same_benchmark(r)
    ]
    image_counted = [
        r for r in counted
        if isinstance(r.config_json, dict)
        and r.config_json.get("execution_kind") == EXECUTION_KIND
    ]
    if len(image_counted) >= settings.IMAGE_TRAIN_MAX_ACTIVE_PER_USER:
        db.rollback()
        raise ImageRunError(
            "Too many active image training runs. Wait for one to finish "
            "or cancel it.",
            429,
        )
    if len(counted) >= settings.MAX_ACTIVE_RUNS_PER_USER:
        db.rollback()
        raise ImageRunError(
            "Too many active analysis runs. Wait for one to finish or "
            "cancel it.",
            429,
        )
    from app.services.session_service import (
        DatasetQuotaExceeded,
        assert_storage_headroom,
    )

    try:
        assert_storage_headroom(db, str(user_id))
    except DatasetQuotaExceeded as exc:
        db.rollback()
        raise ImageRunError(str(exc), 429) from None
    run_id = str(uuid.uuid4())
    run_config = {
        "execution_kind": EXECUTION_KIND,
        "image": snapshot_dump,
        "image_provenance": {
            "queued_config_snapshot": True,
            "dataset_fingerprint": snapshot.dataset_fingerprint,
            "class_names": list(snapshot.class_names),
            "seed": snapshot.seed,
            "library_versions": library_versions(),
        },
    }
    run_config.update(extra_config)
    # create_run commits, releasing the user/session locks with the
    # caps check and the insert in one transaction.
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
        try:
            dispatch(run.id)
        except Exception as exc:
            # Never leave an undispatched run holding the session and
            # quota: fail it terminally so the user can start again.
            emit_event(
                db,
                run.id,
                "run.failed",
                step="dispatch",
                progress=0,
                message="The image training run could not be queued.",
                payload={"error_code": "task_dispatch_failed"},
            )
            failed_session = crud.get_session(db, session.id)
            if failed_session is not None and str(failed_session.user_id) == str(user_id):
                failed_session.status = "failed"
                db.commit()
            raise ImageRunError(
                "The image training run could not be queued. "
                "Please try again.",
                503,
            ) from exc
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
    # Idempotent registration (CR3-17): a retry after a crash between
    # registration and finalize returns the existing version for this
    # run instead of creating duplicate experiments/versions.
    existing = db.scalars(
        select(ModelVersion)
        .join(Experiment, ModelVersion.experiment_id == Experiment.id)
        .where(Experiment.run_id == run.id,
               ModelVersion.modality == "image")
        .order_by(ModelVersion.version.desc())
    ).first()
    if existing is not None:
        return existing
    if not config.dataset_fingerprint:
        raise ImageRunError(
            "Cannot register a model without a dataset fingerprint.", 409)
    metadata = ImageModelMetadata(
        architecture=config.architecture,
        class_names=list(result.class_names),
        preprocessing=config.preprocessing,
        checkpoint=result.checkpoint,
        provenance=ImageProvenance(
            dataset_fingerprint=config.dataset_fingerprint,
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
