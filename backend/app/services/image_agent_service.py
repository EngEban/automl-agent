"""Image-classification support for the unified Pipeline Agent (Phase 10).

There is deliberately no separate image agent: these helpers back extra
tools in the existing tool-calling loop.  Everything here is read-only or
proposal-only except :func:`start_approved_image_training`, which refuses
to queue anything unless the durable AnalysisPlan for the current agent
run has been explicitly approved by the owner through the existing
plan-approval endpoint.  No external upload, model registration, or
deletion is performed by any helper in this module.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session as DBSession

from app.db import crud
from app.schemas.image_classification import (
    ImageAugmentationConfig,
    ImagePreprocessingConfig,
    ImageTrainingConfig,
)
from app.services.image_contracts import parse_dataset_meta
from app.services.image_preprocessing import augmentation_label_safety
from app.services.image_model_registry import parse_image_evaluation
from app.services.image_playground import list_image_model_options
from app.services.image_run_service import (
    EXECUTION_KIND,
    ImageRunError,
    queue_image_training_run,
    snapshot_config,
)

PLAN_KIND = "image_classification_training"

# Fields a model-proposed plan may override on top of the recommendation.
# Pretrained weights, class names, and the dataset fingerprint are never
# model-chosen: pretrained needs an explicit user decision naming the
# weights (no silent download), and class order/fingerprint are pinned
# from the stored dataset snapshot at queue time.
OVERRIDABLE_FIELDS = frozenset({
    "architecture", "epochs", "batch_size", "learning_rate", "weight_decay",
    "optimizer", "training_mode", "loss", "label_smoothing",
    "class_weighting", "freeze_backbone_epochs", "early_stopping_patience",
    "device", "seed", "image_size",
})


class ImageAgentError(ValueError):
    """A safe, user-facing rejection from an image agent tool."""


def require_image_session(session: Any) -> None:
    if session is None:
        raise ImageAgentError("Session not found.")
    if getattr(session, "modality", "tabular") != "image":
        raise ImageAgentError(
            "This dataset is tabular, not an image dataset. Use the "
            "tabular tools for it; image tools only apply to image "
            "classification datasets."
        )


def inspect_image_dataset(session: Any) -> dict[str, Any]:
    """Class distribution plus deterministic data-quality findings."""
    require_image_session(session)
    meta = parse_dataset_meta(session.dataset_meta)
    total = meta.total_images
    distribution = [
        {
            "class_name": item.name,
            "count": item.count,
            "share": round(item.count / total, 4) if total else 0.0,
        }
        for item in meta.classes
    ]
    smallest = min(meta.classes, key=lambda item: item.count)
    largest = max(meta.classes, key=lambda item: item.count)
    issues: list[dict[str, str]] = []

    def issue(code: str, severity: str, message: str) -> None:
        issues.append({"code": code, "severity": severity, "message": message})

    if meta.imbalance_ratio >= 10:
        issue("severe_imbalance", "high",
              f"Class imbalance is severe ({meta.imbalance_ratio:.1f}:1, "
              f"'{largest.name}' vs '{smallest.name}'). Balanced class "
              "weighting and per-class metrics are strongly recommended.")
    elif meta.imbalance_ratio >= 3:
        issue("imbalance", "warning",
              f"Classes are imbalanced ({meta.imbalance_ratio:.1f}:1). "
              "Consider balanced class weighting.")
    if smallest.count < 10:
        issue("tiny_class", "high",
              f"Class '{smallest.name}' has only {smallest.count} images; "
              "validation/test estimates for it will be unreliable. "
              "Collect more examples if possible.")
    elif smallest.count < 30:
        issue("small_class", "warning",
              f"Class '{smallest.name}' has {smallest.count} images; "
              "expect noisy per-class metrics.")
    if total < 200:
        issue("small_dataset", "warning",
              f"Only {total} images in total. A small architecture, "
              "strong augmentation, and early stopping are recommended; "
              "explicitly enabling pretrained weights would help most.")
    if meta.cross_class_duplicate_count:
        issue("cross_class_duplicates", "high",
              f"{meta.cross_class_duplicate_count} image(s) appear under "
              "more than one class (possible label noise). They are kept "
              "in a single split so they cannot leak, but relabeling or "
              "removing them needs your decision — nothing was deleted.")
    elif meta.duplicate_image_count:
        issue("duplicates", "info",
              f"{meta.duplicate_image_count} duplicate image(s) in "
              f"{meta.duplicate_group_count} group(s); duplicates are "
              "grouped into one split to prevent leakage.")
    dims = meta.dimensions
    if dims.min_width and dims.max_width and dims.max_width >= 4 * dims.min_width:
        issue("dimension_variance", "info",
              f"Image widths vary widely ({dims.min_width}–{dims.max_width}px); "
              "all images are resized deterministically before training.")
    if dims.mean_width and dims.mean_width < 64:
        issue("tiny_images", "warning",
              f"Mean image width is {dims.mean_width:.0f}px; training at a "
              "large input size would mostly upscale. A smaller image_size "
              "is recommended.")
    if len(meta.format_counts) > 1:
        issue("mixed_formats", "info",
              "Mixed image formats: "
              + ", ".join(sorted(meta.format_counts))
              + ". All are decoded to RGB before training.")
    return {
        "modality": "image",
        "task_type": "image_classification",
        "dataset_name": session.name,
        "total_images": total,
        "class_count": len(meta.classes),
        "class_distribution": distribution,
        "imbalance_ratio": meta.imbalance_ratio,
        "format_counts": dict(meta.format_counts),
        "dimensions": dims.model_dump(mode="json"),
        "duplicate_image_count": meta.duplicate_image_count,
        "cross_class_duplicate_count": meta.cross_class_duplicate_count,
        "quality_issues": issues,
        "ready_to_train": smallest.count >= 3 and len(meta.classes) >= 2,
        "ready_to_train_note": (
            "Minimum viability only (>=3 images in the smallest class); "
            "reliable validation needs far more per class."
        ),
    }


def recommend_image_config(
    session: Any, preference: str = "balanced"
) -> dict[str, Any]:
    """Deterministic architecture/config recommendation with rationale."""
    require_image_session(session)
    if preference not in {"balanced", "speed", "accuracy"}:
        raise ImageAgentError(
            "preference must be one of: balanced, speed, accuracy."
        )
    meta = parse_dataset_meta(session.dataset_meta)
    total = meta.total_images
    class_count = len(meta.classes)
    smallest = min(item.count for item in meta.classes)
    rationale: list[str] = []

    if preference == "speed":
        architecture, image_size, epochs = "mobilenet_v3_small", 160, 12
        rationale.append(
            "MobileNetV3-Small at 160px is the fastest V1 option and "
            "trains acceptably on CPU."
        )
    elif preference == "accuracy":
        architecture, image_size, epochs = "efficientnet_b0", 256, 15
        rationale.append(
            "EfficientNet-B0 at 256px has the most capacity of the V1 "
            "architectures, at the highest compute cost; without "
            "pretrained weights it is not guaranteed to beat ResNet18 "
            "on small datasets."
        )
    elif total < 500:
        architecture, image_size, epochs = "mobilenet_v3_small", 160, 15
        rationale.append(
            f"With {total} images a small model (MobileNetV3-Small) "
            "overfits less and trains quickly; more epochs with early "
            "stopping compensate for the small dataset."
        )
    elif total < 5000:
        architecture, image_size, epochs = "resnet18", 224, 12
        rationale.append(
            f"ResNet18 at 224px is a balanced default for {total} images "
            f"across {class_count} classes."
        )
    else:
        architecture, image_size, epochs = "efficientnet_b0", 224, 10
        rationale.append(
            f"With {total} images EfficientNet-B0 can use the extra data; "
            "10 epochs bounds the compute cost."
        )
    if meta.dimensions.mean_width and meta.dimensions.mean_width < image_size / 2:
        image_size = 96
        rationale.append(
            "Source images are small, so image_size is reduced to 96 to "
            "avoid pure upscaling."
        )
    class_weighting = "balanced" if meta.imbalance_ratio >= 2 else "none"
    if class_weighting == "balanced":
        rationale.append(
            f"Imbalance is {meta.imbalance_ratio:.1f}:1, so balanced class "
            "weighting is enabled."
        )
    # Pretrained is off in recommendations, so transfer/feature
    # extraction would freeze a random backbone (CR3-20): recommend
    # honest fine-tuning and say what pretrained would change.
    training_mode = "fine_tuning"
    freeze = 0
    rationale.append(
        "Training mode is fine-tuning from random initialization; "
        "transfer/feature-extraction only make sense with pretrained "
        "weights, which need your explicit choice."
    )
    # M5: label-risky flip/rotation/crop stay off until the user
    # confirms they preserve the label; color jitter only by default.
    augmentation = ImageAugmentationConfig(
        horizontal_flip_p=0.0,
        rotation_degrees=0.0,
        color_jitter_brightness=0.3 if total < 500 else 0.2,
        color_jitter_contrast=0.3 if total < 500 else 0.2,
        color_jitter_saturation=0.3 if total < 500 else 0.2,
        random_resized_crop_scale_min=0.7 if total < 500 else 0.8,
        random_resized_crop_enabled=False,
    )
    rationale.append(
        "Horizontal flip, rotation, and random resized crop are off "
        "because they can change the label for some datasets; enable "
        "them only after confirming they preserve your labels."
    )
    if total < 500:
        rationale.append(
            "Stronger train-only augmentation is used because the dataset "
            "is small; evaluation/inference preprocessing is unchanged."
        )
    # ML-10: flip/rotation/crop are not label-safe for every dataset;
    # the recommendation must say so and require confirmation.
    label_safety = augmentation_label_safety(augmentation)
    rationale.extend(label_safety["warnings"])
    config = ImageTrainingConfig(
        architecture=architecture,
        pretrained=False,
        epochs=epochs,
        batch_size=32,
        learning_rate=1e-3,
        training_mode=training_mode,
        class_weighting=class_weighting,
        freeze_backbone_epochs=freeze,
        early_stopping_patience=5,
        preprocessing=ImagePreprocessingConfig(
            image_size=image_size, augmentation=augmentation
        ),
    )
    if smallest < 10:
        rationale.append(
            f"The smallest class has {smallest} images; treat its "
            "per-class metrics as indicative only."
        )
    rationale.append(
        "Pretrained weights are off: enabling them downloads weights and "
        "requires your explicit choice of the exact weights identifier."
    )
    return {
        "modality": "image",
        "preference": preference,
        "recommended_config": _config_summary(config),
        "rationale": rationale,
        "augmentation_label_safety": label_safety,
        "requires_confirmation": True,
        "next_step": (
            "Propose this as a training plan; training starts only after "
            "you explicitly approve the plan."
        ),
    }


def _config_summary(config: ImageTrainingConfig) -> dict[str, Any]:
    return {
        "architecture": config.architecture,
        "pretrained": config.pretrained,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "optimizer": config.optimizer,
        "training_mode": config.training_mode,
        "loss": config.loss,
        "label_smoothing": config.label_smoothing,
        "class_weighting": config.class_weighting,
        "freeze_backbone_epochs": config.freeze_backbone_epochs,
        "early_stopping_patience": config.early_stopping_patience,
        "device": config.device,
        "seed": config.seed,
        "image_size": config.preprocessing.image_size,
        "augmentation": config.preprocessing.augmentation.model_dump(mode="json"),
        "splits": config.splits.model_dump(mode="json"),
    }


def build_plan_config(
    session: Any, overrides: dict[str, Any] | None
) -> ImageTrainingConfig:
    """Recommended config plus validated, allowlisted overrides."""
    overrides = dict(overrides or {})
    preference = overrides.pop("preference", "balanced")
    unknown = set(overrides) - OVERRIDABLE_FIELDS
    if unknown:
        raise ImageAgentError(
            "Unsupported image training option(s): "
            + ", ".join(sorted(unknown))
            + ". Pretrained weights, class names, and the dataset "
            "fingerprint cannot be set by the Agent."
        )
    recommended = recommend_image_config(session, preference)
    base = ImageTrainingConfig.model_validate(
        _expand_summary(recommended["recommended_config"])
    )
    updates: dict[str, Any] = {}
    for key, value in overrides.items():
        if key == "image_size":
            updates["preprocessing"] = base.preprocessing.model_copy(
                update={"image_size": value}
            )
        else:
            updates[key] = value
    try:
        config = ImageTrainingConfig.model_validate(
            {**base.model_dump(mode="json"), **{
                key: (value.model_dump(mode="json")
                      if hasattr(value, "model_dump") else value)
                for key, value in updates.items()
            }}
        )
    except Exception as exc:
        raise ImageAgentError(f"Invalid image training config: {exc}") from exc
    # Snapshot validation enforces server ceilings and dataset identity
    # before anything is proposed, so an approved plan is queueable.
    try:
        return snapshot_config(session, config)
    except ImageRunError as exc:
        raise ImageAgentError(str(exc)) from exc


def _expand_summary(summary: dict[str, Any]) -> dict[str, Any]:
    expanded = {
        k: v for k, v in summary.items()
        if k not in {"image_size", "augmentation"}
    }
    expanded["preprocessing"] = {
        "image_size": summary["image_size"],
        "augmentation": summary.get("augmentation") or {},
    }
    return expanded


def latest_image_run(db: DBSession, session_id: str) -> Any | None:
    """Newest image run via one bounded SQL query (P-06/P-11).

    The execution_kind filter runs in the database (JSON extract,
    portable across PostgreSQL/SQLite) instead of materializing
    every run of the session in Python.
    """
    from sqlalchemy import func, select

    from app.db.models import AnalysisRun

    dialect = db.bind.dialect.name if db.bind is not None else ""
    if dialect == "postgresql":
        kind_filter = (
            AnalysisRun.config_json["execution_kind"].astext == EXECUTION_KIND
        )
    else:
        kind_filter = (
            func.json_extract(AnalysisRun.config_json, "$.execution_kind")
            == EXECUTION_KIND
        )
    stmt = (
        select(AnalysisRun)
        .where(
            AnalysisRun.session_id == session_id,
            kind_filter,
        )
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(1)
    )
    return db.scalars(stmt).first()


def image_training_status(db: DBSession, session: Any) -> dict[str, Any]:
    """Monitor the latest image training run from its recorded events."""
    require_image_session(session)
    run = latest_image_run(db, str(session.id))
    if run is None:
        return {
            "modality": "image",
            "status": "not_started",
            "message": "No image training run exists for this dataset yet.",
        }
    config = run.config_json if isinstance(run.config_json, dict) else {}
    image_config = config.get("image") if isinstance(config.get("image"), dict) else {}
    epochs: list[dict[str, Any]] = []
    for event in crud.list_events_for_run(db, str(run.id), limit=500):
        payload = event.payload if isinstance(event.payload, dict) else {}
        history = payload.get("history")
        record = history if isinstance(history, dict) else payload
        if event.event_type == "image.epoch" or (
            "epoch" in record and "train_loss" in record
        ):
            epochs.append({
                key: record[key]
                for key in (
                    "epoch", "train_loss", "train_accuracy", "val_loss",
                    "val_accuracy", "learning_rate",
                )
                if key in record
            })
    return {
        "modality": "image",
        "run_id": str(run.id),
        "status": run.status,
        "progress_percent": int(run.progress_percent or 0),
        "architecture": image_config.get("architecture"),
        "epochs_planned": image_config.get("epochs"),
        "epochs_recorded": len(epochs),
        "latest_epoch": epochs[-1] if epochs else None,
        "epoch_history": epochs[-20:],
    }


def explain_image_results(db: DBSession, session: Any) -> dict[str, Any]:
    """Explain the newest registered image model's recorded evaluation."""
    require_image_session(session)
    versions = [
        version for version in crud.list_model_versions(db, str(session.id))
        if getattr(version, "modality", "tabular") == "image"
    ]
    if not versions:
        return {
            "modality": "image",
            "status": "no_model",
            "message": (
                "No registered image model exists for this dataset yet. "
                "Train and complete a run first; registration happens "
                "automatically for a completed training run."
            ),
        }
    # Prefer the production/adopted version, then newest non-archived;
    # never silently explain an archived model (CR3-20).
    active = [v for v in versions
              if getattr(v, "lifecycle_status", "") != "archived"]
    production = [v for v in active
                  if getattr(v, "lifecycle_status", "") == "production"]
    version = (production or active or versions)[0]
    evaluation = parse_image_evaluation(version.metrics_json)
    result: dict[str, Any] = {
        "modality": "image",
        "model_version_id": str(version.id),
        "model_name": version.model_name,
        "version": version.version,
        "lifecycle_status": version.lifecycle_status,
    }
    if evaluation is None:
        result["status"] = "no_evaluation"
        result["message"] = (
            "This model has no recorded evaluation metrics; nothing is "
            "invented. Check the run status or retrain."
        )
        return result
    per_class = {
        name: metrics.model_dump(mode="json")
        for name, metrics in evaluation.per_class.items()
    }
    ranked = sorted(per_class.items(), key=lambda item: item[1]["f1"])
    confusions: list[dict[str, Any]] = []
    names = evaluation.class_names
    for i, row in enumerate(evaluation.confusion_matrix):
        for j, value in enumerate(row):
            if i != j and value:
                confusions.append({
                    "actual": names[i], "predicted": names[j], "count": value,
                })
    confusions.sort(key=lambda item: -item["count"])
    explanation = []
    if evaluation.evaluated_on == "test":
        explanation.append(
            "These are final test-split metrics: use them to report, "
            "not to repeatedly tune decisions (that would overfit the "
            "test set); selection used the validation split."
        )
    explanation.append(
        f"Accuracy {evaluation.accuracy:.1%} and macro F1 "
        f"{evaluation.macro_f1:.3f} on the {evaluation.evaluated_on} split "
        f"({evaluation.sample_count} images). Macro F1 weights every class "
        "equally, so it exposes weak minority classes that accuracy hides."
    )
    if ranked:
        worst_name, worst = ranked[0]
        best_name, best = ranked[-1]
        explanation.append(
            f"Strongest class: '{best_name}' (F1 {best['f1']:.3f}); "
            f"weakest: '{worst_name}' (F1 {worst['f1']:.3f}, recall "
            f"{worst['recall']:.1%}, support {worst['support']})."
        )
    if confusions:
        top = confusions[0]
        explanation.append(
            f"Most common confusion: '{top['actual']}' predicted as "
            f"'{top['predicted']}' ({top['count']} image(s)). More "
            "examples of these classes or clearer labeling usually helps "
            "more than a larger architecture."
        )
    if evaluation.roc_auc is not None:
        explanation.append(
            f"ROC AUC {evaluation.roc_auc:.3f} / PR AUC "
            f"{evaluation.pr_auc:.3f} summarize ranking quality across "
            "thresholds."
            if evaluation.pr_auc is not None
            else f"ROC AUC {evaluation.roc_auc:.3f} summarizes ranking "
            "quality across thresholds."
        )
    result.update({
        "status": "evaluated",
        "evaluated_on": evaluation.evaluated_on,
        "accuracy": evaluation.accuracy,
        "macro_f1": evaluation.macro_f1,
        "weighted_f1": evaluation.weighted_f1,
        "loss": evaluation.loss,
        "roc_auc": evaluation.roc_auc,
        "pr_auc": evaluation.pr_auc,
        "per_class": per_class,
        "confusion_matrix": evaluation.confusion_matrix,
        "class_names": names,
        "top_confusions": confusions[:5],
        "explanation": explanation,
    })
    return result


def list_registered_image_models(
    db: DBSession, session: Any, user_id: str
) -> dict[str, Any]:
    require_image_session(session)
    options = list_image_model_options(db, user_id, session_id=str(session.id))
    return {
        "modality": "image",
        "models": [option.model_dump(mode="json") for option in options],
        "message": (
            "Registered image models for this dataset (archived versions "
            "excluded). Activating, archiving, or deleting a version "
            "requires your explicit action in the Model Registry; the "
            "Agent does not register or remove models on its own."
        ),
    }


def image_prediction_guidance(
    db: DBSession, session: Any, user_id: str
) -> dict[str, Any]:
    """Help with prediction without pretending chat can run inference."""
    models = list_registered_image_models(db, session, user_id)
    usable = [m for m in models["models"] if m.get("artifact_available")]
    return {
        "modality": "image",
        "available_models": models["models"],
        "ready_model_count": len(usable),
        "message": (
            "Image prediction runs in the Playground, not in chat: choose "
            "a registered model version there and upload one image "
            "(single) or several (batch) to get the predicted class, "
            "confidence, and per-class probabilities. Uploaded prediction "
            "images are processed in memory and are not added to the "
            "dataset."
            if usable else
            "No usable registered image model is available yet. Complete "
            "a training run first, then predict from the Playground."
        ),
    }


def generate_image_notebook_info(db: DBSession, session: Any) -> dict[str, Any]:
    """Validate notebook generation locally; never upload externally."""
    require_image_session(session)
    run = latest_image_run(db, str(session.id))
    if run is None or run.status not in {
        "succeeded", "partially_completed", "completed",
    }:
        raise ImageAgentError(
            "A portable notebook is generated from a completed image "
            "training run's recorded configuration. Finish a training "
            "run first; no settings are invented."
        )
    # Info only: do not generate the whole notebook to count cells.
    return {
        "modality": "image",
        "run_id": str(run.id),
        "filename": f"melyron-image-{str(run.id)[:8]}.ipynb",
        "cell_count": None,
        "message": (
            "The notebook was generated locally from the recorded run "
            "configuration and can be downloaded from the run's notebook "
            "export. Opening it in Colab or Kaggle uploads only the "
            "notebook file through the existing handoff and requires your "
            "explicit action there; the dataset is never uploaded by the "
            "Agent — the notebook contains instructions for you to "
            "provide it."
        ),
    }


def start_approved_image_training(
    db: DBSession,
    *,
    session: Any,
    user_id: str,
    agent_run_id: str | None,
    dispatch: Any | None = None,
) -> dict[str, Any]:
    """Queue training only from an owner-approved durable plan.

    This is the single confirmation gate: a chat message, a model tool
    call, or a pending plan can never start costly training.  The plan
    must belong to the current agent run and be ``approved`` (set only
    by the authenticated plan-approval endpoint), and its config is
    re-snapshotted against the current dataset so drift is refused.
    """
    require_image_session(session)
    if not agent_run_id:
        raise ImageAgentError(
            "Image training requires an approved training plan in an "
            "agent run; propose a plan and wait for explicit approval."
        )
    plan = crud.get_latest_plan_for_run(db, str(agent_run_id))
    if plan is None or plan.approval_status != "approved":
        raise ImageAgentError(
            "No approved image training plan exists for this run. "
            "Training will not start without explicit user approval of "
            "the proposed plan."
        )
    plan_json = plan.plan_json if isinstance(plan.plan_json, dict) else {}
    if plan_json.get("consumed_at") or plan_json.get("consumed_training_run_id"):
        raise ImageAgentError(
            "This approved image training plan was already used to "
            "queue a training run; propose and approve a new plan to "
            "train again."
        )
    from datetime import datetime, timedelta, timezone

    approved_at = getattr(plan, "approved_at", None) or getattr(
        plan, "created_at", None)
    if approved_at is not None:
        if approved_at.tzinfo is None:
            approved_at = approved_at.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - approved_at > timedelta(hours=24):
            raise ImageAgentError(
                "This approved image training plan has expired "
                "(24 hours); propose and approve a fresh plan."
            )
    if plan_json.get("session_id") not in (None, str(session.id)):
        raise ImageAgentError(
            "The approved plan belongs to a different dataset session.")
    if plan_json.get("kind") != PLAN_KIND:
        raise ImageAgentError(
            "The approved plan is not an image training plan."
        )
    raw_config = plan_json.get("image_config")
    if not isinstance(raw_config, dict):
        raise ImageAgentError("The approved plan has no image config.")
    try:
        config = ImageTrainingConfig.model_validate(raw_config)
    except Exception as exc:
        raise ImageAgentError(
            f"The approved image config is invalid: {exc}"
        ) from exc
    if dispatch is None:
        from app.tasks.image_tasks import run_image_training_task

        dispatch = lambda run_id: run_image_training_task.apply_async(  # noqa: E731
            args=[run_id], task_id=run_id
        )
    try:
        run = queue_image_training_run(
            db,
            session=session,
            user_id=str(user_id),
            config=config,
            dispatch=dispatch,
            exclude_run_id=str(agent_run_id),
        )
    except ImageRunError as exc:
        raise ImageAgentError(str(exc)) from exc
    # Consume the plan (single use) now that queueing succeeded.
    from datetime import datetime, timezone

    consumed = dict(plan_json)
    consumed["consumed_at"] = datetime.now(timezone.utc).isoformat()
    consumed["consumed_training_run_id"] = str(run.id)
    plan.plan_json = consumed
    db.commit()
    return {
        "modality": "image",
        "status": "queued",
        "training_run_id": str(run.id),
        "plan_id": str(plan.id),
        "architecture": config.architecture,
        "epochs": config.epochs,
        "message": (
            "Approved image training was queued as its own run. Monitor "
            "it from Runs or ask for the training status; the model is "
            "registered as a candidate only if training completes."
        ),
    }
