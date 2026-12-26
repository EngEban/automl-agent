"""Image AutoML parity: recommendation, benchmark, comparison, adoption.

Tabular equivalent of model selection + Optuna tuning + selector
benchmark: a bounded, deterministic candidate set (architecture,
learning rate, augmentation strength, freeze policy) evaluated as
ordinary image training runs sharing the exact same splits/seed/
dataset fingerprint, dispatched sequentially, compared on recorded
evaluation metrics, and adopted explicitly by the user.  Nothing
trains without an explicit benchmark request (approval gate).
"""
from __future__ import annotations

import hashlib
import uuid
from typing import Any, Callable

from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import AnalysisRun, Experiment, ModelVersion, RunEvent
from app.db.models import Session as SessionModel
from app.schemas.image_classification import (
    ImageAugmentationConfig,
    ImagePreprocessingConfig,
    ImageSplitConfig,
    ImageTrainingConfig,
)
from app.services.image_contracts import parse_dataset_meta, parse_run_config
from app.services.image_run_service import ImageRunError, queue_image_training_run

MAX_CANDIDATES = 6


def _augmentation(strength: str) -> ImageAugmentationConfig:
    if strength == "light":
        return ImageAugmentationConfig(
            horizontal_flip_p=0.5, rotation_degrees=8,
            color_jitter_brightness=0.1, color_jitter_contrast=0.1,
            color_jitter_saturation=0.1, random_resized_crop_scale_min=0.9,
        )
    if strength == "strong":
        return ImageAugmentationConfig(
            horizontal_flip_p=0.5, rotation_degrees=25,
            color_jitter_brightness=0.35, color_jitter_contrast=0.35,
            color_jitter_saturation=0.35, random_resized_crop_scale_min=0.65,
        )
    return ImageAugmentationConfig()


def recommend_candidates(
    session: SessionModel,
    *,
    max_candidates: int = 6,
    epochs: int = 8,
    image_size: int = 160,
    seed: int = 42,
    splits: ImageSplitConfig | None = None,
) -> dict[str, Any]:
    """Deterministic candidate set sized to the dataset (no training)."""
    meta = parse_dataset_meta(session.dataset_meta)
    max_candidates = max(2, min(max_candidates, MAX_CANDIDATES))
    epochs = max(1, min(epochs, settings.IMAGE_TRAIN_MAX_EPOCHS))
    image_size = max(32, min(image_size, settings.IMAGE_TRAIN_MAX_IMAGE_SIZE))
    per_class = meta.total_images / max(1, len(meta.classes))
    small = per_class < 50
    # Architecture order: efficient first on small data, capacity first
    # when data can support it.
    architectures = (
        ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]
        if small else
        ["efficientnet_b0", "resnet18", "mobilenet_v3_small"]
    )
    variants = [
        # (architecture index, lr, augmentation, mode, freeze epochs)
        (0, 1e-3, "standard", "transfer", 2),
        (1, 1e-3, "standard", "transfer", 2),
        (2, 7e-4, "light", "feature_extraction", 0),
        (0, 3e-4, "strong", "fine_tuning", 0),
        (1, 3e-3, "light", "transfer", 1),
        (2, 1e-3, "strong", "transfer", 3),
    ]
    candidates = []
    for index, (arch_i, lr, aug, mode, freeze) in enumerate(variants[:max_candidates]):
        config = ImageTrainingConfig(
            architecture=architectures[arch_i],
            epochs=epochs,
            batch_size=32 if meta.total_images >= 320 else 16,
            learning_rate=lr,
            training_mode=mode,
            freeze_backbone_epochs=min(freeze, epochs),
            early_stopping_patience=3,
            class_weighting="balanced" if meta.imbalance_ratio >= 2 else "none",
            seed=seed,
            preprocessing=ImagePreprocessingConfig(
                image_size=image_size, augmentation=_augmentation(aug)
            ),
            splits=splits or ImageSplitConfig(seed=seed),
        )
        candidates.append({
            "candidate_index": index,
            "label": f"{config.architecture} · lr {lr:g} · {aug} aug · {mode}",
            "rationale": (
                "Small per-class sample: lighter backbone and stronger "
                "regularization first." if small and index == 0 else
                "Balanced capacity/regularization candidate for fair comparison."
            ),
            "config": config.model_dump(mode="json"),
        })
    return {
        "dataset_fingerprint": meta.dataset_fingerprint,
        "total_images": meta.total_images,
        "classes": meta.class_names,
        "imbalance_ratio": meta.imbalance_ratio,
        "budget": {"candidates": len(candidates), "epochs_each": epochs,
                   "image_size": image_size},
        "candidates": candidates,
        "requires_approval": True,
        "note": "Benchmark trains each candidate sequentially on identical "
                "splits/seed; nothing starts without explicit confirmation.",
    }


def create_benchmark(
    db: DBSession,
    *,
    session: SessionModel,
    user_id: str,
    max_candidates: int = 4,
    epochs: int = 8,
    image_size: int = 160,
    seed: int = 42,
    splits: ImageSplitConfig | None = None,
    dispatch: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Queue a sequential benchmark; only the first candidate dispatches."""
    recommendation = recommend_candidates(
        session, max_candidates=max_candidates, epochs=epochs,
        image_size=image_size, seed=seed, splits=splits,
    )
    benchmark_id = str(uuid.uuid4())
    runs = []
    for candidate in recommendation["candidates"]:
        config = ImageTrainingConfig.model_validate(candidate["config"])
        run = queue_image_training_run(
            db,
            session=session,
            user_id=user_id,
            config=config,
            dispatch=dispatch if not runs else None,
            extra_config={
                "image_benchmark": {
                    "benchmark_id": benchmark_id,
                    "candidate_index": candidate["candidate_index"],
                    "label": candidate["label"],
                    "dataset_fingerprint": recommendation["dataset_fingerprint"],
                    "seed": seed,
                }
            },
        )
        runs.append({
            "run_id": str(run.id),
            "candidate_index": candidate["candidate_index"],
            "label": candidate["label"],
            "status": run.status,
        })
    return {
        "benchmark_id": benchmark_id,
        "session_id": str(session.id),
        "runs": runs,
        "budget": recommendation["budget"],
    }


def _run_metrics(db: DBSession, run: AnalysisRun) -> dict[str, Any] | None:
    # Prefer registered model metrics; fall back to evaluation event.
    experiment = db.scalars(
        select(Experiment).where(Experiment.run_id == run.id)
    ).first()
    if experiment is not None:
        version = db.scalars(
            select(ModelVersion).where(ModelVersion.experiment_id == experiment.id)
            .order_by(ModelVersion.created_at.desc())
        ).first()
        if version is not None and isinstance(version.metrics_json, dict):
            image = version.metrics_json.get("image")
            if isinstance(image, dict):
                return {**image, "model_version_id": str(version.id)}
    event = db.scalars(
        select(RunEvent)
        .where(RunEvent.run_id == run.id, RunEvent.event_type == "image.evaluation")
        .order_by(RunEvent.sequence.desc())
    ).first()
    if event is not None and isinstance(event.payload, dict):
        return dict(event.payload)
    return None


def compare_runs(
    db: DBSession, *, user_id: str, run_ids: list[str] | None = None,
    benchmark_id: str | None = None, session_id: str | None = None,
) -> dict[str, Any]:
    """Compare image runs on recorded metrics + config differences."""
    stmt = select(AnalysisRun).where(AnalysisRun.requested_by == user_id)
    if session_id:
        stmt = stmt.where(AnalysisRun.session_id == session_id)
    runs = db.scalars(stmt.order_by(AnalysisRun.created_at.asc())).all()
    selected = []
    for run in runs:
        config = run.config_json if isinstance(run.config_json, dict) else {}
        if config.get("execution_kind") != "image_classification":
            continue
        if run_ids and str(run.id) not in run_ids:
            continue
        if benchmark_id:
            bench = config.get("image_benchmark") or {}
            if bench.get("benchmark_id") != benchmark_id:
                continue
        selected.append(run)
    rows = []
    for run in selected:
        config = run.config_json or {}
        bench = config.get("image_benchmark") or {}
        try:
            parsed = parse_run_config(config)
            config_summary = {
                "architecture": parsed.architecture,
                "epochs": parsed.epochs,
                "learning_rate": parsed.learning_rate,
                "training_mode": parsed.training_mode,
                "image_size": parsed.preprocessing.image_size,
                "seed": parsed.seed,
                "split_strategy": parsed.splits.strategy,
            }
        except Exception:
            config_summary = {}
        metrics = _run_metrics(db, run)
        rows.append({
            "run_id": str(run.id),
            "session_id": str(run.session_id),
            "status": run.status,
            "benchmark_id": bench.get("benchmark_id"),
            "candidate_index": bench.get("candidate_index"),
            "label": bench.get("label"),
            "adopted": bool(bench.get("adopted")),
            "config": config_summary,
            "metrics": (
                {
                    key: metrics.get(key)
                    for key in (
                        "accuracy", "macro_f1", "weighted_f1", "macro_precision",
                        "macro_recall", "loss", "roc_auc", "pr_auc",
                        "evaluated_on", "sample_count", "model_version_id",
                    )
                } if metrics else None
            ),
        })
    ranked = sorted(
        [r for r in rows if r["metrics"] and r["metrics"].get("macro_f1") is not None],
        key=lambda r: r["metrics"]["macro_f1"], reverse=True,
    )
    return {
        "benchmark_id": benchmark_id,
        "runs": rows,
        "best_run_id": ranked[0]["run_id"] if ranked else None,
        "completed": sum(1 for r in rows if r["status"] in ("completed", "succeeded")),
        "total": len(rows),
    }


def adopt_benchmark_run(
    db: DBSession, *, user_id: str, benchmark_id: str, run_id: str
) -> dict[str, Any]:
    """Mark one benchmark candidate adopted; cancel remaining queued ones."""
    comparison = compare_runs(db, user_id=user_id, benchmark_id=benchmark_id)
    target = next((r for r in comparison["runs"] if r["run_id"] == run_id), None)
    if target is None:
        raise ImageRunError("Benchmark run not found.", 404)
    if target["status"] not in ("completed", "succeeded"):
        raise ImageRunError("Only a completed benchmark run can be adopted.", 409)
    cancelled = []
    for row in comparison["runs"]:
        run = db.get(AnalysisRun, row["run_id"])
        if run is None:
            continue
        config = dict(run.config_json or {})
        bench = dict(config.get("image_benchmark") or {})
        bench["adopted"] = row["run_id"] == run_id
        config["image_benchmark"] = bench
        run.config_json = config
        if row["run_id"] != run_id and run.status == "queued":
            run.status = "cancelled"
            cancelled.append(row["run_id"])
    db.commit()
    return {
        "benchmark_id": benchmark_id,
        "adopted_run_id": run_id,
        "cancelled_run_ids": cancelled,
        "comparison": compare_runs(db, user_id=user_id, benchmark_id=benchmark_id),
    }


def benchmark_fingerprint(session: SessionModel, seed: int) -> str:
    meta = parse_dataset_meta(session.dataset_meta)
    return hashlib.sha256(
        f"{meta.dataset_fingerprint}:{seed}".encode()
    ).hexdigest()
