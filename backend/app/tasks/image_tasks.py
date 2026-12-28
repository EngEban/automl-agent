"""Celery execution for image classification training (Phase 4).

Runs on the shared AnalysisRun lifecycle exactly like Standard AutoML:
execution lease + heartbeat, atomic claim, cooperative cancellation
polled per batch, epoch history as RunEvents, and terminal finalize
fenced by the lease.  A failed/cancelled run never registers a model.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any
from urllib.parse import quote

from celery.exceptions import SoftTimeLimitExceeded

from app.config.settings import settings
from app.core.run_lifecycle import TERMINAL_RUN_STATUSES
from app.db import crud
from app.db.session import SessionLocal
from app.schemas.agent_response import AgentResultLink, AgentUserResponse
from app.services.image_contracts import parse_dataset_meta, parse_run_config
from app.services.image_dataset_service import load_manifest
from app.services.image_evaluation import (
    evaluate_predictions,
    evaluation_report_payload,
    training_curves,
)
from app.services.image_preprocessing import (
    ImageClassificationDataset,
    build_eval_transform,
    manifest_images,
    split_images,
)
from app.services.image_run_service import (
    EXECUTION_KIND,
    checkpoint_path_for,
    images_root_for,
    persist_evaluation_artifact,
    register_image_model,
    resume_checkpoint_path_for,
)
from app.services.image_resources import plan_training_resources, resource_snapshot
from app.services.image_training import (
    EpochRecord,
    ImageTrainingError,
    TrainingCancelled,
    make_loader,
    build_model,
    collect_predictions,
    load_checkpoint,
    train_image_classifier,
)
from app.services.run_lease import RunExecutionLease
from app.services.run_service import (
    claim_run,
    emit_event,
    is_cancellation_requested,
)
from app.worker.worker import celery_app

logger = logging.getLogger(__name__)


def _finalize(
    db,
    *,
    run_id: str,
    session_id: str,
    owner_id: str,
    status: str,
    summary: str,
    trained: bool = False,
    error_code: str | None = None,
    payload: dict[str, Any] | None = None,
) -> str:
    run = crud.get_run(db, run_id)
    if run is None:
        raise RuntimeError("Image training run disappeared during execution.")
    if run.status in TERMINAL_RUN_STATUSES:
        return run.status
    outcome = {
        "succeeded": "completed",
        "partially_completed": "partial",
        "cancelled": "cancelled",
        "failed": "failed",
    }[status]
    links = []
    if trained:
        links.append(
            AgentResultLink(
                label="View results",
                href=(
                    f"/workspace/results?session_id={quote(session_id, safe='')}"
                    f"&run_id={quote(run_id, safe='')}"
                ),
            )
        )
    run.user_response_json = AgentUserResponse(
        outcome=outcome,  # type: ignore[arg-type]
        summary=summary,
        achievements=["Image model training completed."] if trained else [],
        results=links,
        next_action="Review the available results." if trained else "Start another run when ready.",
    ).model_dump(mode="json")
    db.commit()
    event_payload = dict(payload or {})
    if error_code:
        event_payload["error_code"] = error_code
    emit_event(
        db,
        run_id,
        f"run.{status}",
        step="finished" if status == "succeeded" else status,
        progress=100 if status in ("succeeded", "partially_completed") else int(run.progress_percent or 0),
        message=summary,
        payload=event_payload,
    )
    session = crud.get_session(db, session_id)
    if session is not None and str(session.user_id) == owner_id:
        # A benchmark candidate must not overwrite the session status
        # while sibling runs are still queued/running (CR3-17).
        from app.db.models import AnalysisRun as _Run
        from sqlalchemy import select as _sel

        others_active = db.scalars(_sel(_Run).where(
            _Run.session_id == session_id,
            _Run.id != run_id,
            _Run.status.in_(("queued", "running", "cancelling")),
        )).first()
        if others_active is None:
            session.status = {
                "succeeded": "completed",
                "partially_completed": "completed",
                "cancelled": "cancelled",
                "failed": "failed",
            }[status]
            db.commit()
    try:
        from app.services.image_automl_service import advance_adaptive_search
        advanced = advance_adaptive_search(
            db, run,
            dispatch=lambda rid: run_image_training_task.apply_async(args=[rid], task_id=rid),
        )
        if not advanced or advanced.get("state") != "running":
            _dispatch_next_benchmark_candidate(db, run)
    except Exception:
        logger.warning("Could not advance adaptive search", exc_info=True)
        _dispatch_next_benchmark_candidate(db, run)
    config = run.config_json if isinstance(run.config_json, dict) else {}
    is_benchmark = bool((config.get("image_benchmark") or {}).get("benchmark_id"))
    if status in {"succeeded", "partially_completed"} and not is_benchmark:
        try:
            from app.db.models import User
            from app.services.notification_service import send_completion_email

            user = db.get(User, owner_id)
            if user is not None and user.email:
                image_config = config.get("image") or {}
                send_completion_email(
                    email=user.email,
                    session_id=session_id,
                    best_model=str(image_config.get("architecture") or "image classifier"),
                )
        except Exception:
            logger.warning("Image completion notification failed", exc_info=True)
    return status


def _dispatch_next_benchmark_candidate(db, finished_run) -> None:
    """Sequentially dispatch the next queued AutoML benchmark candidate."""
    try:
        config = finished_run.config_json if isinstance(finished_run.config_json, dict) else {}
        benchmark = config.get("image_benchmark") or {}
        benchmark_id = benchmark.get("benchmark_id")
        if not benchmark_id or benchmark.get("adopted"):
            return
        from app.db.models import AnalysisRun
        from sqlalchemy import select as _select

        candidates = db.scalars(
            _select(AnalysisRun)
            .where(
                AnalysisRun.session_id == finished_run.session_id,
                AnalysisRun.requested_by == finished_run.requested_by,
                AnalysisRun.status == "queued",
            )
            .order_by(AnalysisRun.created_at.asc(), AnalysisRun.id.asc())
        ).all()
        for candidate in candidates:
            candidate_config = candidate.config_json if isinstance(candidate.config_json, dict) else {}
            candidate_benchmark = candidate_config.get("image_benchmark") or {}
            if candidate_benchmark.get("benchmark_id") == benchmark_id:
                try:
                    run_image_training_task.apply_async(
                        args=[str(candidate.id)], task_id=str(candidate.id)
                    )
                    return
                except Exception:
                    # A failed dispatch must not leave the benchmark
                    # queued forever (CR3-17): fail this candidate
                    # visibly and try the next one.
                    logger.exception(
                        "Benchmark candidate dispatch failed (run_id=%s)",
                        candidate.id)
                    candidate.status = "failed"
                    db.commit()
                    emit_event(
                        db, str(candidate.id), "run.failed", step="failed",
                        progress=int(candidate.progress_percent or 0),
                        message="Benchmark candidate could not be dispatched.",
                        payload={"error_code": "dispatch_failed"})
                    continue
    except Exception:
        logger.warning("Could not dispatch next benchmark candidate", exc_info=True)


def _finalize_claimed(lease: RunExecutionLease, db, **kwargs) -> str:
    if not lease.renew_once():
        raise RuntimeError("The image training execution lease was lost.")
    return _finalize(db, **kwargs)


@celery_app.task(
    name="run_image_training_task",
    soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS,
    time_limit=max(
        settings.CELERY_TASK_TIME_LIMIT_SECONDS,
        settings.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS + 10,
    ),
)
def run_image_training_task(run_id: str) -> dict[str, Any]:
    """Execute one queued image classification training run."""
    db = SessionLocal()
    lease: RunExecutionLease | None = None
    owner_id: str | None = None
    session_id: str | None = None
    claimed = False
    try:
        run = crud.get_run(db, run_id)
        if run is None:
            raise RuntimeError("Image training run was not found.")
        owner_id = str(run.requested_by)
        session_id = str(run.session_id)
        if run.status != "queued":
            return {"status": run.status, "run_id": run_id}
        # Claim + lease BEFORE parsing config/manifest (CR3-17 deep):
        # deterministic pre-claim errors (bad config, fingerprint
        # drift, unreadable manifest) then finalize the run as failed
        # instead of leaving it queued with no dispatcher.
        attempt_id = uuid.uuid4().hex
        lease = RunExecutionLease(run_id, run.task_id or run.id, attempt_id)
        if not lease.acquire():
            return {"status": "already_running", "run_id": run_id}
        run, claimed = claim_run(db, run_id, execution_attempt_id=attempt_id)
        if run is None or not claimed:
            lease.close()
            return {
                "status": getattr(run, "status", "already_running"),
                "run_id": run_id,
            }
        lease.start_heartbeat()
        config_json = run.config_json if isinstance(run.config_json, dict) else {}
        if config_json.get("execution_kind") != EXECUTION_KIND:
            raise ValueError("The run is not an image classification execution.")
        session = crud.get_session(db, run.session_id)
        if session is None or str(session.user_id) != str(run.requested_by):
            raise PermissionError("Image training run ownership is invalid.")
        if getattr(session, "modality", "tabular") != "image":
            raise ValueError("Image training requires an image dataset session.")
        config = parse_run_config(config_json)
        meta = parse_dataset_meta(session.dataset_meta)
        # The snapshot pins dataset identity; refuse to train on drift.
        if config.dataset_fingerprint != meta.dataset_fingerprint:
            raise ImageTrainingError(
                "Dataset changed since this run was queued; queue a new run."
            )
        if config.class_names != meta.class_names:
            raise ImageTrainingError(
                "Dataset classes changed since this run was queued."
            )
        manifest = load_manifest(session)
        if manifest.get("dataset_fingerprint") != meta.dataset_fingerprint:
            raise ImageTrainingError("Dataset manifest does not match its metadata.")
        items = manifest_images(manifest)

        session = crud.get_session(db, session_id)
        if session is None or str(session.user_id) != owner_id:
            raise PermissionError("Image training session ownership changed.")
        session.status = "running"
        db.commit()
        if is_cancellation_requested(run_id):
            status = _finalize_claimed(
                lease, db, run_id=run_id, session_id=session_id,
                owner_id=owner_id, status="cancelled",
                summary="Image training was cancelled before it started.",
            )
            return {"status": status, "run_id": run_id}

        split_result = split_images(items, config.splits, config.class_names)
        train_estimate = max(1, len(split_result.splits["train"]))
        device_info = plan_training_resources(
            requested_device=config.device,
            architecture=config.architecture,
            image_size=config.preprocessing.image_size,
            requested_batch_size=config.batch_size,
            train_set_size=train_estimate,
        )
        device = device_info.selected
        emit_event(
            db,
            run_id,
            "image.training_started",
            step="image_training",
            progress=2,
            message=f"Training {config.architecture} on {device}.",
            payload={
                "architecture": config.architecture,
                "training_mode": config.training_mode,
                "device": device,
                "device_info": device_info.as_dict(),
                "resources": resource_snapshot(),
                "epochs": config.epochs,
                "batch_size": device_info.effective_batch_size,
                "class_names": list(config.class_names),
                "pretrained_requested": config.pretrained,
                "pretrained_weights": config.pretrained_weights,
            },
        )

        def on_epoch(record: EpochRecord) -> None:
            progress = 2 + int(93 * (record.epoch + 1) / max(1, config.epochs))
            emit_event(
                db,
                run_id,
                "image.epoch",
                step="image_training",
                progress=min(95, progress),
                message=(
                    f"Epoch {record.epoch + 1}/{config.epochs}: "
                    f"train_loss={record.train_loss:.4f}"
                    + (
                        f" val_loss={record.val_loss:.4f}"
                        if record.val_loss is not None
                        else ""
                    )
                ),
                payload={"history": record.as_dict(), "resources": resource_snapshot()},
            )

        result = train_image_classifier(
            items=items,
            images_root=images_root_for(session),
            class_names=config.class_names,
            config=config,
            checkpoint_path=checkpoint_path_for(run_id),
            device=device,
            effective_batch_size=device_info.effective_batch_size,
            num_workers=settings.IMAGE_TRAIN_MAX_DATALOADER_WORKERS,
            device_info=device_info.as_dict(),
            on_epoch=on_epoch,
            should_cancel=lambda: is_cancellation_requested(run_id),
            split_result=split_result,
            resume_from=(
                resume_checkpoint_path_for(str(config_json["image_resume"]["source_run_id"]))
                if isinstance(config_json.get("image_resume"), dict)
                and config_json["image_resume"].get("source_run_id") else None
            ),
        )
        if is_cancellation_requested(run_id):
            status = _finalize_claimed(
                lease, db, run_id=run_id, session_id=session_id,
                owner_id=owner_id, status="cancelled", trained=False,
                summary="Image training was cancelled; no model was registered.",
            )
            return {"status": status, "run_id": run_id}
        if not lease.renew_once():
            raise RuntimeError("The image training execution lease was lost.")
        evaluation = None
        selection_evaluation = None
        evaluation_error = None
        error_analysis = {"examples": []}
        try:
            # Selection vs final reporting are separate evaluations:
            # benchmark ranking / adaptive search may only ever see the
            # validation summary; the test split is touched once, here,
            # for the final report of the already-selected checkpoint.
            has_val = bool(split_result.splits["val"])
            has_test = bool(split_result.splits["test"])
            if not has_val and not has_test:
                raise ImageTrainingError(
                    "No held-out split is available for evaluation."
                )
            eval_model, _info = build_model(
                config.architecture, len(config.class_names)
            )
            load_checkpoint(
                eval_model,
                result.checkpoint_path,
                expected_sha256=result.checkpoint.sha256,
                device=device,
            )
            eval_model.to(device)

            def _evaluate_split(split: str):
                dataset = ImageClassificationDataset(
                    split_result.splits[split],
                    images_root=images_root_for(session),
                    class_names=config.class_names,
                    transform=build_eval_transform(config.preprocessing),
                )
                loader = make_loader(
                    dataset,
                    batch_size=device_info.effective_batch_size or config.batch_size,
                    shuffle=False,
                    seed=config.seed,
                    num_workers=settings.IMAGE_TRAIN_MAX_DATALOADER_WORKERS,
                )
                y_true, y_prob = collect_predictions(
                    eval_model, loader, device=device,
                    should_cancel=lambda: is_cancellation_requested(run_id),
                )
                summary = evaluate_predictions(
                    y_true,
                    y_prob,
                    class_names=config.class_names,
                    evaluated_on=split,
                    selection_split="val" if has_val else "train",
                )
                return summary, y_true, y_prob

            if has_val:
                selection_evaluation, _y_true, _y_prob = _evaluate_split("val")
            if has_test:
                evaluation, y_true, y_prob = _evaluate_split("test")
                eval_split = "test"
            else:
                # No test split: the validation summary doubles as the
                # final report (flagged via evaluation_is_selection_split).
                evaluation, y_true, y_prob = (
                    selection_evaluation, _y_true, _y_prob,
                )
                eval_split = "val"
            result.evaluation_split = eval_split
            from app.services.image_error_analysis import build_error_analysis
            error_analysis = build_error_analysis(
                split_result.splits[eval_split], y_true, y_prob,
                class_names=config.class_names, split=eval_split, run_id=run_id,
            )
        except TrainingCancelled:
            raise  # cancel during evaluation: no registration (CR3-17)
        except Exception as exc:  # training succeeded; evaluation is partial
            evaluation_error = f"{type(exc).__name__}: {exc}"[:500]
            logger.warning(
                "Image evaluation failed (run_id=%s error_type=%s)",
                run_id, type(exc).__name__,
            )
        if is_cancellation_requested(run_id):
            status = _finalize_claimed(
                lease, db, run_id=run_id, session_id=session_id,
                owner_id=owner_id, status="cancelled", trained=False,
                summary="Image training was cancelled; no model was registered.",
            )
            return {"status": status, "run_id": run_id}
        if not lease.renew_once():
            raise RuntimeError("The image training execution lease was lost.")
        version = register_image_model(
            db, run=run, session=session, config=config, result=result,
            evaluation=evaluation,
            selection_evaluation=selection_evaluation,
        )
        artifact_id = None
        if evaluation is not None:
            report_payload = evaluation_report_payload(
                summary=evaluation,
                history=result.history_dicts(),
                run_id=run_id,
                session_id=session_id,
                architecture=config.architecture,
                model_version_id=str(version.id),
            )
            for example in error_analysis["examples"]:
                example["model_version_id"] = str(version.id)
            report_payload["error_analysis"] = error_analysis
            report_payload["selection_evaluation"] = (
                selection_evaluation.model_dump(mode="json")
                if selection_evaluation is not None else None
            )
            report_payload["selection_split"] = (
                "val" if selection_evaluation is not None else "train"
            )
            artifact = persist_evaluation_artifact(
                db, session=session, run=run, payload=report_payload
            )
            artifact_id = str(artifact.id)
            emit_event(
                db,
                run_id,
                "image.evaluation",
                step="image_evaluation",
                progress=98,
                message=(
                    f"Evaluated on {evaluation.evaluated_on}: "
                    f"accuracy={evaluation.accuracy:.4f} "
                    f"macro_f1={evaluation.macro_f1:.4f}."
                ),
                payload={
                    "evaluated_on": evaluation.evaluated_on,
                    "accuracy": evaluation.accuracy,
                    "macro_precision": evaluation.macro_precision,
                    "macro_recall": evaluation.macro_recall,
                    "macro_f1": evaluation.macro_f1,
                    "weighted_f1": evaluation.weighted_f1,
                    "loss": evaluation.loss,
                    "roc_auc": evaluation.roc_auc,
                    "pr_auc": evaluation.pr_auc,
                    "sample_count": evaluation.sample_count,
                    "per_class": {
                        name: metrics.model_dump(mode="json")
                        for name, metrics in evaluation.per_class.items()
                    },
                    "confusion_matrix": (
                        evaluation.confusion_matrix
                        if len(config.class_names) <= 20
                        else []
                    ),
                    "class_names": list(config.class_names),
                    "training_curves": training_curves(result.history_dicts()),
                    "artifact_id": artifact_id,
                    "model_version_id": str(version.id),
                    # Selection (validation) summary: the only metrics
                    # benchmark/adaptive ranking may consume.  The
                    # headline fields above are the final evaluation.
                    "selection_split": (
                        "val" if selection_evaluation is not None else "train"
                    ),
                    "selection": (
                        {
                            "evaluated_on": selection_evaluation.evaluated_on,
                            "accuracy": selection_evaluation.accuracy,
                            "macro_f1": selection_evaluation.macro_f1,
                            "weighted_f1": selection_evaluation.weighted_f1,
                            "loss": selection_evaluation.loss,
                            "sample_count": selection_evaluation.sample_count,
                        }
                        if selection_evaluation is not None else None
                    ),
                },
            )
        pretrained_info = result.provenance.get("pretrained", {})
        if pretrained_info.get("requested") and not pretrained_info.get("loaded"):
            emit_event(
                db,
                run_id,
                "image.pretrained_fallback",
                step="image_training",
                progress=96,
                message=(
                    "Pretrained weights could not be loaded; trained from "
                    "random initialization instead."
                ),
                payload={"pretrained": pretrained_info},
            )
        final_status = "succeeded" if evaluation is not None else "partially_completed"
        status = _finalize_claimed(
            lease, db, run_id=run_id, session_id=session_id,
            owner_id=owner_id, status=final_status, trained=True,
            summary=(
                f"Image training completed: {config.architecture} best epoch "
                f"{result.best_epoch + 1} ({result.best_metric_name}="
                f"{result.best_metric_value:.4f})"
                + (
                    f"; {evaluation.evaluated_on} accuracy="
                    f"{evaluation.accuracy:.4f}."
                    if evaluation is not None
                    else "; evaluation could not be completed."
                )
            ),
            error_code=None if evaluation is not None else "image_evaluation_failed",
            payload={
                "model_version_id": str(version.id),
                "architecture": config.architecture,
                "best_epoch": result.best_epoch,
                "best_metric_name": result.best_metric_name,
                "best_metric_value": result.best_metric_value,
                "stopped_early": result.stopped_early,
                "device": result.device,
                "device_info": device_info.as_dict(),
                "resources": resource_snapshot(),
                "checkpoint_sha256": result.checkpoint.sha256,
                "history": result.history_dicts(),
                "evaluation": (
                    {
                        "evaluated_on": evaluation.evaluated_on,
                        "accuracy": evaluation.accuracy,
                        "macro_f1": evaluation.macro_f1,
                        "weighted_f1": evaluation.weighted_f1,
                        "loss": evaluation.loss,
                        "roc_auc": evaluation.roc_auc,
                        "pr_auc": evaluation.pr_auc,
                        "selection_split": (
                            "val" if selection_evaluation is not None else "train"
                        ),
                        "selection_macro_f1": (
                            selection_evaluation.macro_f1
                            if selection_evaluation is not None else None
                        ),
                    }
                    if evaluation is not None
                    else None
                ),
                "evaluation_error": evaluation_error,
                "artifact_id": artifact_id,
            },
        )
        return {
            "status": "success" if status == "succeeded" else "partial_success",
            "run_id": run_id,
            "model_version_id": str(version.id),
        }
    except TrainingCancelled:
        if claimed and owner_id is not None and session_id is not None and lease is not None:
            status = _finalize_claimed(
                lease, db, run_id=run_id, session_id=session_id,
                owner_id=owner_id, status="cancelled", trained=False,
                summary="Image training stopped at a safe cancellation checkpoint.",
            )
            return {"status": status, "run_id": run_id}
        return {"status": "cancelled", "run_id": run_id}
    except SoftTimeLimitExceeded:
        # Finalize instead of leaving a claimed run running forever;
        # the resume checkpoint (if any) remains for queue_resume_run.
        if claimed and owner_id is not None and session_id is not None and lease is not None:
            try:
                status = _finalize_claimed(
                    lease, db, run_id=run_id, session_id=session_id,
                    owner_id=owner_id, status="failed", trained=False,
                    summary="Image training exceeded its time limit.",
                    error_code="image_training_time_limit",
                )
                return {"status": status, "run_id": run_id}
            except Exception:
                db.rollback()
                logger.exception(
                    "Timed-out image run could not be finalized (run_id=%s)",
                    run_id)
        raise
    except Exception:
        logger.exception("Image training execution failed (run_id=%s)", run_id)
        if claimed and owner_id is not None and session_id is not None and lease is not None:
            try:
                cancelled = is_cancellation_requested(run_id)
                status = _finalize_claimed(
                    lease, db, run_id=run_id, session_id=session_id,
                    owner_id=owner_id,
                    status="cancelled" if cancelled else "failed",
                    trained=False,
                    summary=(
                        "Image training was cancelled."
                        if cancelled
                        else "Image training could not be completed. Review the "
                        "run details and try again."
                    ),
                    error_code=None if cancelled else "image_training_failed",
                )
                return {"status": status, "run_id": run_id}
            except Exception:
                db.rollback()
                logger.exception(
                    "Image training run could not be finalized (run_id=%s)", run_id
                )
        raise
    finally:
        if lease is not None:
            lease.close()
        db.close()
