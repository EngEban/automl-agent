"""Image AutoML parity: recommendation, benchmark, comparison, adoption.

Tabular equivalent of model selection + Optuna tuning + selector
benchmark: a bounded, deterministic candidate set (architecture,
learning rate, augmentation strength, freeze policy) evaluated as
ordinary image training runs sharing the exact same splits/seed/
dataset fingerprint, dispatched sequentially, compared on recorded
evaluation metrics, and adopted explicitly by the user.  Nothing
trains without an explicit benchmark request (approval gate).

Selection contract: ranking and the adaptive (Optuna) objective use
validation-split macro-F1 only (``selection`` metrics recorded by the
training task).  The test split is a final report for the already
selected checkpoint and is never a selection input; runs without
recorded selection metrics (e.g. legacy test-only evaluations) are
shown for reference but never ranked or fed to the sampler.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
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

SELECTION_SPLIT = "val"
SELECTION_METRIC = "macro_f1"


def _require_selection_split(
    splits: ImageSplitConfig | None, session: SessionModel | None = None
) -> None:
    """Benchmark/adaptive selection needs a validation split.

    Without one the only held-out metrics would be test metrics, and
    selecting on them would leak the test set into model choice.
    ``source_split`` ratios do not describe the recorded folders, so
    that strategy is checked by its recorded val folder at run time
    (a run with no validation folder records no selection metrics and
    is simply never ranked).
    """
    effective = splits or ImageSplitConfig()
    if effective.strategy == "source_split" and session is not None:
        # M6: verify the recorded folders actually contain a val
        # split before queueing anything; without one, adaptive
        # search would repeat the same trial with no objective.
        try:
            from app.services.image_dataset_service import load_manifest

            manifest = load_manifest(session)
            entries = manifest.get("images") or []
            has_val = any(
                isinstance(e, dict) and e.get("source_split") == "val"
                for e in entries
            )
        except Exception:
            has_val = False
        if not has_val:
            raise ImageRunError(
                "Benchmark and adaptive search select on validation "
                "macro-F1, but this dataset's recorded source split "
                "has no validation (val) folder; add one or use a "
                "ratio split with val_ratio > 0.",
                422,
            )
    if effective.strategy != "source_split" and effective.val_ratio <= 0:
        raise ImageRunError(
            "Benchmark and adaptive search select on validation "
            "macro-F1 and require val_ratio > 0; the test split is "
            "reserved for final reporting and cannot be used for "
            "selection.",
            422,
        )


def _augmentation(
    strength: str, *, label_safety_confirmed: bool = False
) -> ImageAugmentationConfig:
    # M5: flip/rotation/crop can change the label; benchmark and
    # adaptive candidates only use them when the user confirmed
    # label safety.  Unconfirmed strengths vary color jitter only.
    risky = (
        {"horizontal_flip_p": 0.5, "random_resized_crop_enabled": True,
         "label_safety_confirmed": True}
        if label_safety_confirmed else {}
    )
    if strength == "light":
        return ImageAugmentationConfig(
            rotation_degrees=8 if label_safety_confirmed else 0.0,
            color_jitter_brightness=0.1, color_jitter_contrast=0.1,
            color_jitter_saturation=0.1, random_resized_crop_scale_min=0.9,
            **risky,
        )
    if strength == "strong":
        return ImageAugmentationConfig(
            rotation_degrees=25 if label_safety_confirmed else 0.0,
            color_jitter_brightness=0.35, color_jitter_contrast=0.35,
            color_jitter_saturation=0.35, random_resized_crop_scale_min=0.65,
            **risky,
        )
    if label_safety_confirmed:
        return ImageAugmentationConfig(
            horizontal_flip_p=0.5, rotation_degrees=15,
            random_resized_crop_enabled=True, label_safety_confirmed=True,
        )
    return ImageAugmentationConfig()


_PRETRAINED_IDS = {
    "resnet18": "ResNet18_Weights.IMAGENET1K_V1",
    "mobilenet_v3_small": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
    "efficientnet_b0": "EfficientNet_B0_Weights.IMAGENET1K_V1",
}


def recommend_candidates(
    session: SessionModel,
    *,
    max_candidates: int = 6,
    epochs: int = 8,
    image_size: int = 160,
    seed: int = 42,
    splits: ImageSplitConfig | None = None,
    pretrained: bool = False,
    augmentation_label_safety_confirmed: bool = False,
) -> dict[str, Any]:
    """Deterministic candidate set sized to the dataset (no training).

    ``pretrained`` is explicit (CR3-18): without it, candidates are
    honest random-init fine-tuning — never labelled "transfer" or
    "feature extraction" over a frozen random backbone.  With it,
    every candidate names its exact ImageNet weights identifier.
    Clamping to server ceilings is declared in the budget.
    """
    meta = parse_dataset_meta(session.dataset_meta)
    requested = {"candidates": max_candidates, "epochs": epochs,
                 "image_size": image_size}
    max_candidates = max(2, min(max_candidates, MAX_CANDIDATES))
    epochs = max(1, min(epochs, settings.IMAGE_TRAIN_MAX_EPOCHS))
    image_size = max(32, min(image_size, settings.IMAGE_TRAIN_MAX_IMAGE_SIZE))
    if splits is not None and splits.seed != seed:
        # One seed for the whole benchmark: split seed follows it.
        splits = splits.model_copy(update={"seed": seed})
    per_class = meta.total_images / max(1, len(meta.classes))
    small = per_class < 50
    # Architecture order: efficient first on small data, capacity first
    # when data can support it.
    architectures = (
        ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]
        if small else
        ["efficientnet_b0", "resnet18", "mobilenet_v3_small"]
    )
    if pretrained:
        variants = [
            (0, 1e-3, "standard", "transfer", 2),
            (1, 1e-3, "standard", "transfer", 2),
            (2, 7e-4, "light", "feature_extraction", 0),
            (0, 3e-4, "strong", "fine_tuning", 0),
            (1, 3e-3, "light", "transfer", 1),
            (2, 1e-3, "strong", "transfer", 3),
        ]
    else:
        # Random init: freeze policies would freeze noise.  Vary
        # architecture/lr/augmentation with full fine-tuning only.
        variants = [
            (0, 1e-3, "standard", "fine_tuning", 0),
            (1, 1e-3, "standard", "fine_tuning", 0),
            (2, 7e-4, "light", "fine_tuning", 0),
            (0, 3e-4, "strong", "fine_tuning", 0),
            (1, 3e-3, "light", "fine_tuning", 0),
            (2, 1e-3, "strong", "fine_tuning", 0),
        ]
    candidates = []
    for index, (arch_i, lr, aug, mode, freeze) in enumerate(variants[:max_candidates]):
        config = ImageTrainingConfig(
            architecture=architectures[arch_i],
            pretrained=pretrained,
            pretrained_weights=(
                _PRETRAINED_IDS[architectures[arch_i]] if pretrained else None),
            epochs=epochs,
            batch_size=32 if meta.total_images >= 320 else 16,
            learning_rate=lr,
            training_mode=mode,
            freeze_backbone_epochs=min(freeze, epochs),
            early_stopping_patience=3,
            class_weighting="balanced" if meta.imbalance_ratio >= 2 else "none",
            seed=seed,
            preprocessing=ImagePreprocessingConfig(
                image_size=image_size, augmentation=_augmentation(aug, label_safety_confirmed=augmentation_label_safety_confirmed)
            ),
            splits=splits or ImageSplitConfig(seed=seed),
        )
        candidates.append({
            "candidate_index": index,
            "label": f"{config.architecture} · lr {lr:g} · {aug} aug · {mode}"
                     + (" · pretrained" if pretrained else " · random init"),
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
                   "image_size": image_size, "pretrained": pretrained,
                   "requested": requested,
                   "clamped": requested != {
                       "candidates": max_candidates, "epochs": epochs,
                       "image_size": image_size}},
        "candidates": candidates,
        "requires_approval": True,
        "selection_split": "val",
        "selection_metric": "macro_f1",
        "note": "Benchmark trains each candidate sequentially on identical "
                "splits/seed and ranks them on validation macro-F1 only; "
                "the test split is a final report, never used for "
                "selection. Nothing starts without explicit confirmation.",
    }


def _cancel_queued_benchmark_runs(db: DBSession, run_ids: list[str]) -> None:
    """Best-effort rollback of not-yet-dispatched benchmark candidates."""
    from app.services.run_service import emit_event

    for run_id in run_ids:
        try:
            run = db.get(AnalysisRun, run_id)
            if run is not None and run.status == "queued":
                emit_event(
                    db,
                    run_id,
                    "run.cancelled",
                    step="benchmark_creation",
                    progress=0,
                    message="Benchmark creation was rolled back.",
                    payload={"error_code": "benchmark_creation_rolled_back"},
                )
        except Exception:
            db.rollback()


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
    pretrained: bool = False,
    augmentation_label_safety_confirmed: bool = False,
) -> dict[str, Any]:
    """Queue a sequential benchmark; only the first candidate dispatches.

    CR3-03: every candidate is created before the first dispatch, so a
    fast-finishing first candidate always finds its successor queued.
    Any creation or dispatch failure rolls the whole benchmark back
    (queued candidates are cancelled) instead of leaving a partial,
    silently stuck set.
    """
    _require_selection_split(splits, session)
    recommendation = recommend_candidates(
        session, max_candidates=max_candidates, epochs=epochs,
        image_size=image_size, seed=seed, splits=splits,
        pretrained=pretrained,
        augmentation_label_safety_confirmed=augmentation_label_safety_confirmed,
    )
    benchmark_id = str(uuid.uuid4())
    runs = []
    try:
        for candidate in recommendation["candidates"]:
            config = ImageTrainingConfig.model_validate(candidate["config"])
            run = queue_image_training_run(
                db,
                session=session,
                user_id=user_id,
                config=config,
                dispatch=None,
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
    except Exception:
        _cancel_queued_benchmark_runs(db, [r["run_id"] for r in runs])
        raise
    if dispatch is not None and runs:
        try:
            dispatch(runs[0]["run_id"])
        except Exception as exc:
            _cancel_queued_benchmark_runs(db, [r["run_id"] for r in runs])
            raise ImageRunError(
                "The benchmark could not be queued. Please try again.", 503
            ) from exc
    return {
        "benchmark_id": benchmark_id,
        "session_id": str(session.id),
        "runs": runs,
        "budget": recommendation["budget"],
        "selection_split": SELECTION_SPLIT,
        "selection_metric": SELECTION_METRIC,
    }


def _run_metrics(db: DBSession, run: AnalysisRun) -> dict[str, Any] | None:
    # Prefer registered model metrics; fall back to evaluation event.
    experiment = db.scalars(
        select(Experiment).where(Experiment.run_id == run.id)
        .order_by(Experiment.created_at.desc(), Experiment.id.desc())
    ).first()
    if experiment is not None:
        version = db.scalars(
            select(ModelVersion).where(ModelVersion.experiment_id == experiment.id)
            .order_by(ModelVersion.version.desc(), ModelVersion.created_at.desc())
        ).first()
        if version is not None and isinstance(version.metrics_json, dict):
            image = version.metrics_json.get("image")
            if isinstance(image, dict):
                selection = version.metrics_json.get("image_selection")
                return {
                    **image,
                    "selection": selection if isinstance(selection, dict) else None,
                    "model_version_id": str(version.id),
                }
    event = db.scalars(
        select(RunEvent)
        .where(RunEvent.run_id == run.id, RunEvent.event_type == "image.evaluation")
        .order_by(RunEvent.sequence.desc())
    ).first()
    if event is not None and isinstance(event.payload, dict):
        return dict(event.payload)
    return None


def _run_metrics_batch(
    db: DBSession, runs: list[AnalysisRun]
) -> dict[str, dict[str, Any] | None]:
    """Metrics for many runs in three queries, not 3 per run (P-11).

    Same precedence as _run_metrics: newest experiment's newest
    model version image metrics, else the latest evaluation event.
    """
    result: dict[str, dict[str, Any] | None] = {str(run.id): None for run in runs}
    if not runs:
        return result
    run_ids = [str(run.id) for run in runs]
    experiments = db.scalars(
        select(Experiment)
        .where(Experiment.run_id.in_(run_ids))
        .order_by(Experiment.created_at.desc(), Experiment.id.desc())
    ).all()
    experiment_by_run: dict[str, Experiment] = {}
    for experiment in experiments:
        experiment_by_run.setdefault(str(experiment.run_id), experiment)
    if experiment_by_run:
        versions = db.scalars(
            select(ModelVersion)
            .where(
                ModelVersion.experiment_id.in_(
                    [str(exp.id) for exp in experiment_by_run.values()]
                )
            )
            .order_by(ModelVersion.version.desc(), ModelVersion.created_at.desc())
        ).all()
        version_by_experiment: dict[str, ModelVersion] = {}
        for version in versions:
            version_by_experiment.setdefault(str(version.experiment_id), version)
        for run_id, experiment in experiment_by_run.items():
            version = version_by_experiment.get(str(experiment.id))
            if version is not None and isinstance(version.metrics_json, dict):
                image = version.metrics_json.get("image")
                if isinstance(image, dict):
                    selection = version.metrics_json.get("image_selection")
                    result[run_id] = {
                        **image,
                        "selection": selection if isinstance(selection, dict) else None,
                        "model_version_id": str(version.id),
                    }
    missing = [run_id for run_id, value in result.items() if value is None]
    if missing:
        events = db.scalars(
            select(RunEvent)
            .where(
                RunEvent.run_id.in_(missing),
                RunEvent.event_type == "image.evaluation",
            )
            .order_by(RunEvent.sequence.desc())
        ).all()
        for event in events:
            run_id = str(event.run_id)
            if result[run_id] is None and isinstance(event.payload, dict):
                result[run_id] = dict(event.payload)
    return result


def _selection_summary(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validation selection summary, or None when none was recorded.

    Deliberately no fallback to the headline (final/test) metrics:
    a run evaluated only on test has no legitimate selection score.
    """
    if not metrics:
        return None
    selection = metrics.get("selection")
    if not isinstance(selection, dict):
        return None
    if selection.get("evaluated_on") != SELECTION_SPLIT:
        return None
    if selection.get(SELECTION_METRIC) is None:
        return None
    return selection


def _selection_value(metrics: dict[str, Any] | None) -> float | None:
    selection = _selection_summary(metrics)
    return float(selection[SELECTION_METRIC]) if selection else None


def compare_runs(
    db: DBSession, *, user_id: str, run_ids: list[str] | None = None,
    benchmark_id: str | None = None, session_id: str | None = None,
) -> dict[str, Any]:
    """Compare image runs on recorded metrics + config differences."""
    stmt = select(AnalysisRun).where(AnalysisRun.requested_by == user_id)
    if session_id:
        stmt = stmt.where(AnalysisRun.session_id == session_id)
    if run_ids:
        stmt = stmt.where(AnalysisRun.id.in_(list(run_ids)[:200]))
    runs = db.scalars(
        stmt.order_by(AnalysisRun.created_at.asc()).limit(500)).all()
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
    metrics_by_run = _run_metrics_batch(db, selected)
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
        metrics = metrics_by_run.get(str(run.id))
        selection = _selection_summary(metrics)
        # M3: headline metrics are usually the test split.  Exposing
        # them for every candidate before adoption lets the user
        # select on test; hide them until this run is adopted.
        _adopted = bool(bench.get("adopted"))
        _hide_test = bool(
            metrics and metrics.get("evaluated_on") == "test" and not _adopted
        )
        rows.append({
            "run_id": str(run.id),
            "session_id": str(run.session_id),
            "status": run.status,
            "benchmark_id": bench.get("benchmark_id"),
            "candidate_index": bench.get("candidate_index"),
            "label": bench.get("label"),
            "adopted": bool(bench.get("adopted")),
            "config": config_summary,
            # Headline metrics are the final evaluation (``evaluated_on``,
            # usually test) for reporting; ``selection_*`` is the
            # validation summary ranking is based on.
            "metrics": (
                {
                    **{
                        key: (None if _hide_test and key not in (
                            "evaluated_on", "model_version_id") else metrics.get(key))
                        for key in (
                            "accuracy", "macro_f1", "weighted_f1", "macro_precision",
                            "macro_recall", "loss", "roc_auc", "pr_auc",
                            "evaluated_on", "sample_count", "model_version_id",
                        )
                    },
                    "test_metrics_hidden_until_adoption": _hide_test,
                    "selection_split": SELECTION_SPLIT if selection else None,
                    "selection_macro_f1": (
                        selection.get("macro_f1") if selection else None
                    ),
                    "selection_accuracy": (
                        selection.get("accuracy") if selection else None
                    ),
                    "selection_sample_count": (
                        selection.get("sample_count") if selection else None
                    ),
                } if metrics else None
            ),
        })
    ranked = sorted(
        [r for r in rows
         if r["metrics"] and r["metrics"].get("selection_macro_f1") is not None],
        key=lambda r: r["metrics"]["selection_macro_f1"], reverse=True,
    )
    uncertainty = None
    if ranked:
        best_metrics = ranked[0]["metrics"] or {}
        n = best_metrics.get("selection_sample_count") or 0
        p = best_metrics.get("selection_macro_f1") or 0.0
        if n:
            import math

            uncertainty = {
                "approx_95ci_half_width": round(
                    1.96 * math.sqrt(max(0.0, p * (1 - p)) / n), 4),
                "selection_sample_count": n,
                "note": "Approximate (binomial) uncertainty on the "
                        "validation selection score; small validation "
                        "sets rank candidates noisily.",
            }
    return {
        "benchmark_id": benchmark_id,
        "runs": rows,
        "best_run_id": ranked[0]["run_id"] if ranked else None,
        "best_selection_uncertainty": uncertainty,
        "selection_split": SELECTION_SPLIT,
        "selection_metric": SELECTION_METRIC,
        "selection_note": "best_run_id ranks validation macro-F1 only; "
                          "test headline metrics are hidden until a "
                          "run is adopted and never drive selection.",
        "completed": sum(1 for r in rows if r["status"] in ("completed", "succeeded")),
        "total": len(rows),
    }


def adopt_benchmark_run(
    db: DBSession, *, user_id: str, benchmark_id: str, run_id: str,
    override_non_best: bool = False,
) -> dict[str, Any]:
    """Adopt one candidate: promote its model, really cancel the rest.

    Queued siblings are cancelled and a running sibling gets a
    cooperative cancellation request through the run lifecycle
    (CR3-18) — not a direct status write the worker would ignore.
    """
    comparison = compare_runs(db, user_id=user_id, benchmark_id=benchmark_id)
    target = next((r for r in comparison["runs"] if r["run_id"] == run_id), None)
    if target is None:
        raise ImageRunError("Benchmark run not found.", 404)
    if target["status"] not in ("completed", "succeeded"):
        raise ImageRunError("Only a completed benchmark run can be adopted.", 409)
    # M3: adoption is a validation-only decision.  A candidate with
    # no recorded validation selection score cannot be adopted, and
    # adopting a non-best candidate needs an explicit override that
    # is recorded (test metrics were hidden, so this cannot be a
    # silent test-driven pick).
    if (target.get("metrics") or {}).get("selection_macro_f1") is None:
        raise ImageRunError(
            "This candidate has no recorded validation selection "
            "score, so it cannot be adopted on validation evidence.",
            409,
        )
    non_best_override = bool(
        comparison.get("best_run_id") not in (None, run_id)
    )
    if non_best_override and not override_non_best:
        raise ImageRunError(
            "This candidate is not the validation-best run; pass "
            "override_non_best=true to adopt it anyway. The override "
            "is recorded with the benchmark.",
            409,
        )
    for row in comparison["runs"]:
        run = db.get(AnalysisRun, row["run_id"])
        if run is None:
            continue
        config = dict(run.config_json or {})
        bench = dict(config.get("image_benchmark") or {})
        bench["adopted"] = row["run_id"] == run_id
        if row["run_id"] == run_id and non_best_override:
            bench["adopted_non_best_override"] = True
            bench["selection_contamination_note"] = (
                "Adopted over the validation-best candidate by "
                "explicit override; test metrics were hidden until "
                "adoption."
            )
        config["image_benchmark"] = bench
        run.config_json = config
    db.commit()
    from app.services.run_service import request_cancellation

    cancelled = []
    for row in comparison["runs"]:
        if row["run_id"] == run_id:
            continue
        run = db.get(AnalysisRun, row["run_id"])
        if run is not None and run.status in ("queued", "running"):
            _run, changed = request_cancellation(db, row["run_id"])
            if changed:
                cancelled.append(row["run_id"])
    promoted_model_version_id = None
    model_version_id = (target.get("metrics") or {}).get("model_version_id")
    if model_version_id:
        from app.services.model_registry import (
            InvalidModelLifecycleTransition,
            promote_model_version,
        )

        try:
            promote_model_version(db, user_id, str(model_version_id))
            promoted_model_version_id = str(model_version_id)
        except InvalidModelLifecycleTransition as exc:
            raise ImageRunError(str(exc), 409) from exc
    return {
        "benchmark_id": benchmark_id,
        "adopted_run_id": run_id,
        "promoted_model_version_id": promoted_model_version_id,
        "cancelled_run_ids": cancelled,
        "comparison": compare_runs(db, user_id=user_id, benchmark_id=benchmark_id),
    }


def benchmark_fingerprint(session: SessionModel, seed: int) -> str:
    meta = parse_dataset_meta(session.dataset_meta)
    return hashlib.sha256(
        f"{meta.dataset_fingerprint}:{seed}".encode()
    ).hexdigest()


# --- Adaptive (Optuna) search: optional, bounded, sequential trials ---

ADAPTIVE_MAX_TRIALS = 12
ADAPTIVE_MAX_EPOCHS = 12


def _adaptive_distributions():
    import optuna
    return {
        "architecture": optuna.distributions.CategoricalDistribution(
            ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]),
        "learning_rate": optuna.distributions.FloatDistribution(1e-4, 5e-3, log=True),
        "optimizer": optuna.distributions.CategoricalDistribution(["adamw", "sgd"]),
        "weight_decay": optuna.distributions.FloatDistribution(1e-6, 1e-2, log=True),
        "augmentation": optuna.distributions.CategoricalDistribution(["light", "standard", "strong"]),
        # Random-init trials only: transfer/feature_extraction over
        # a frozen random backbone would mislabel the search.
        "training_mode": optuna.distributions.CategoricalDistribution(
            ["fine_tuning"]),
        "freeze_backbone_epochs": optuna.distributions.IntDistribution(0, 3),
        "class_weighting": optuna.distributions.CategoricalDistribution(["none", "balanced"]),
        "batch_size": optuna.distributions.CategoricalDistribution([8, 16, 32]),
        "label_smoothing": optuna.distributions.FloatDistribution(0.0, 0.15),
    }


def suggest_adaptive_params(history: list[tuple[dict, float]], *, seed: int) -> dict:
    """Ask Optuna TPE for the next trial, reconstructed from persisted history."""
    import optuna
    from optuna.trial import FrozenTrial, TrialState

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    distributions = _adaptive_distributions()
    # No MedianPruner: trials report no intermediate values, so it
    # could never prune (CR3-18).  Budget control is the explicit
    # stagnation stop in advance_adaptive_search.
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
    )
    for index, (params, value) in enumerate(history):
        study.add_trial(FrozenTrial(
            number=index, state=TrialState.COMPLETE, value=float(value),
            datetime_start=datetime.now(timezone.utc), datetime_complete=datetime.now(timezone.utc), params=dict(params),
            distributions=distributions, user_attrs={}, system_attrs={},
            intermediate_values={}, trial_id=index + 1,
        ))
    trial = study.ask(fixed_distributions=distributions)
    return dict(trial.params)


def _config_from_adaptive_params(params: dict, *, epochs: int, image_size: int,
                                 seed: int, splits: ImageSplitConfig | None,
                                 label_safety_confirmed: bool = False) -> ImageTrainingConfig:
    return ImageTrainingConfig(
        architecture=params["architecture"], epochs=epochs,
        batch_size=int(params["batch_size"]), learning_rate=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]), optimizer=params["optimizer"],
        training_mode=params["training_mode"], label_smoothing=float(params["label_smoothing"]),
        class_weighting=params["class_weighting"],
        freeze_backbone_epochs=min(int(params["freeze_backbone_epochs"]), epochs),
        early_stopping_patience=3, seed=seed,
        preprocessing=ImagePreprocessingConfig(
            image_size=image_size, augmentation=_augmentation(params["augmentation"], label_safety_confirmed=label_safety_confirmed)),
        splits=splits or ImageSplitConfig(seed=seed),
    )


def _queue_adaptive_trial(db, *, session, user_id, search: dict, trial_index: int,
                          params: dict, dispatch=None):
    config = _config_from_adaptive_params(
        params, epochs=search["epochs"], image_size=search["image_size"],
        seed=search["seed"],
        splits=ImageSplitConfig.model_validate(search["splits"]) if search.get("splits") else None,
        label_safety_confirmed=bool(search.get("augmentation_label_safety_confirmed")),
    )
    return queue_image_training_run(
        db, session=session, user_id=user_id, config=config, dispatch=dispatch,
        extra_config={
            "image_benchmark": {
                "benchmark_id": search["search_id"], "candidate_index": trial_index,
                "label": f"Adaptive trial {trial_index + 1}: {params['architecture']}",
                "dataset_fingerprint": search["dataset_fingerprint"], "seed": search["seed"],
            },
            "image_adaptive_search": {**search, "trial_index": trial_index, "params": params},
        },
    )


def create_adaptive_search(db, *, session, user_id, max_trials=4, epochs=6,
                           image_size=128, seed=42, time_budget_minutes=60,
                           splits=None, dispatch=None,
                           augmentation_label_safety_confirmed: bool = False) -> dict[str, Any]:
    """Queue trial 1; later trials are suggested from completed metrics."""
    _require_selection_split(splits, session)
    if session.archived_at is not None:
        raise ImageRunError(
            "Restore this archived dataset before starting a search.", 409)
    meta = parse_dataset_meta(session.dataset_meta)
    # Pin the exact dataset version; advance refuses to continue if
    # the fingerprint or current version drifts from this snapshot.
    from app.services.dataset_version_service import ensure_current_version

    version = ensure_current_version(db, session)
    if version.fingerprint != meta.dataset_fingerprint:
        raise ImageRunError(
            "Dataset version does not match the current dataset "
            "fingerprint; refresh the dataset before searching.", 409)
    search = {
        "search_id": str(uuid.uuid4()), "strategy": "optuna_tpe",
        "max_trials": max(2, min(max_trials, ADAPTIVE_MAX_TRIALS)),
        "epochs": max(1, min(epochs, ADAPTIVE_MAX_EPOCHS)),
        "image_size": max(32, min(image_size, settings.IMAGE_TRAIN_MAX_IMAGE_SIZE)),
        "seed": seed, "dataset_fingerprint": meta.dataset_fingerprint,
        "dataset_version_id": str(version.id),
        "splits": splits.model_dump(mode="json") if splits else None,
        "deadline": (datetime.now(timezone.utc) + timedelta(
            minutes=max(5, min(time_budget_minutes, 24 * 60)))).isoformat(),
        "pruner": "trial_stagnation", "state": "running",
        "selection_split": SELECTION_SPLIT, "selection_metric": SELECTION_METRIC,
        "augmentation_label_safety_confirmed": bool(augmentation_label_safety_confirmed),
    }
    params = suggest_adaptive_params([], seed=seed)
    run = _queue_adaptive_trial(db, session=session, user_id=user_id, search=search,
                                trial_index=0, params=params, dispatch=dispatch)
    return {"search_id": search["search_id"], "session_id": str(session.id),
            "budget": {k: search[k] for k in ("max_trials", "epochs", "image_size", "deadline")},
            "runs": [{"run_id": str(run.id), "trial_index": 0, "params": params, "status": run.status}],
            "requires_approval": True}


def _adaptive_runs(db, *, user_id: str, search_id: str) -> list[AnalysisRun]:
    rows = db.scalars(select(AnalysisRun).where(
        AnalysisRun.requested_by == user_id).order_by(AnalysisRun.created_at.asc())).all()
    return [r for r in rows if isinstance(r.config_json, dict)
            and (r.config_json.get("image_adaptive_search") or {}).get("search_id") == search_id]


def _adaptive_drift_reason(db, *, session, search: dict, runs) -> str | None:
    """Why trials are no longer comparable, or None when still pinned.

    Trials are only comparable on the exact dataset version the search
    started from.  Any drift — changed content fingerprint, a newer
    current dataset version, an archived session, or a trial recorded
    against a different fingerprint/version — stops the search instead
    of feeding incomparable objectives to the sampler.
    """
    if session is None:
        return "dataset session no longer exists"
    if runs and str(session.user_id) != str(runs[0].requested_by):
        return "dataset session ownership changed"
    if session.archived_at is not None:
        return "dataset session is archived"
    try:
        meta = parse_dataset_meta(session.dataset_meta)
        current_fingerprint = meta.dataset_fingerprint
    except Exception:
        return "dataset metadata is unavailable"
    if current_fingerprint != search.get("dataset_fingerprint"):
        return "dataset fingerprint changed since the search started"
    pinned_version = search.get("dataset_version_id")
    if pinned_version and str(session.current_dataset_version_id or "") != str(pinned_version):
        return "current dataset version changed since the search started"
    for run in runs:
        bench = run.config_json.get("image_benchmark") or {}
        if bench.get("dataset_fingerprint") not in (None, search.get("dataset_fingerprint")):
            return "a trial was recorded against a different dataset fingerprint"
        if (
            pinned_version
            and run.dataset_version_id
            and str(run.dataset_version_id) != str(pinned_version)
        ):
            return "a trial was recorded against a different dataset version"
    return None


def _stop_adaptive_search(db, runs, *, state: str, reason: str) -> None:
    for run in runs:
        config = dict(run.config_json or {})
        search = dict(config.get("image_adaptive_search") or {})
        search["state"] = state
        search["stop_reason"] = reason
        config["image_adaptive_search"] = search
        run.config_json = config
    db.commit()


def advance_adaptive_search(db, finished_run, *, dispatch=None) -> dict | None:
    """Queue the next Optuna trial after one finishes; None when done/pruned."""
    config = finished_run.config_json if isinstance(finished_run.config_json, dict) else {}
    search = dict(config.get("image_adaptive_search") or {})
    if not search or search.get("state") != "running":
        return None
    # Serialize advance per session so two finishing trials cannot
    # both queue a successor past max_trials (CR3-18).
    db.execute(
        select(SessionModel.id)
        .where(SessionModel.id == finished_run.session_id)
        .with_for_update()
    ).scalar_one_or_none()
    runs = _adaptive_runs(db, user_id=finished_run.requested_by, search_id=search["search_id"])
    session = db.get(SessionModel, finished_run.session_id)
    drift = _adaptive_drift_reason(db, session=session, search=search, runs=runs)
    if drift is not None:
        _stop_adaptive_search(
            db, runs, state="stopped_dataset_changed", reason=drift)
        return {"search_id": search["search_id"],
                "state": "stopped_dataset_changed", "reason": drift,
                "trials": len(runs)}
    if any((r.config_json.get("image_benchmark") or {}).get("adopted") for r in runs):
        return None
    if any(r.status in ("queued", "running", "cancelling") for r in runs):
        return None
    if len(runs) >= int(search["max_trials"]):
        return None
    if datetime.now(timezone.utc) >= datetime.fromisoformat(search["deadline"]):
        return None
    # M6: a finished trial with no validation selection score (e.g.
    # source_split without a val folder) gives the sampler no
    # objective; suggesting again would repeat the same trial.
    # Stop instead of burning the remaining budget on repeats.
    if _selection_value(_run_metrics(db, finished_run)) is None and \
            finished_run.status in ("completed", "succeeded"):
        reason = (
            "finished trial recorded no validation selection metrics "
            "(source_split may have no val folder); stopping instead "
            "of repeating the same trial"
        )
        _stop_adaptive_search(
            db, runs, state="stopped_no_validation", reason=reason)
        return {"search_id": search["search_id"],
                "state": "stopped_no_validation", "reason": reason,
                "trials": len(runs)}
    history: list[tuple[dict, float]] = []
    for run in runs:
        # Objective = validation macro-F1 only.  Test metrics must
        # never steer the sampler; trials without recorded selection
        # metrics contribute no objective value.
        value = _selection_value(_run_metrics(db, run))
        params = (run.config_json.get("image_adaptive_search") or {}).get("params") or {}
        if value is not None and params:
            history.append((params, value))
    # Trial-level pruning: stop spending budget after stagnation.
    if len(history) >= 4:
        values = [v for _, v in history]
        if max(values[-3:]) <= max(values[:-3]) + 0.001:
            return {"search_id": search["search_id"], "state": "pruned_stagnation",
                    "trials": len(runs)}
    assert session is not None  # drift check above covers a missing session
    params = suggest_adaptive_params(history, seed=int(search["seed"]))
    run = _queue_adaptive_trial(db, session=session, user_id=finished_run.requested_by,
                                search=search, trial_index=len(runs), params=params,
                                dispatch=dispatch)
    return {"search_id": search["search_id"], "state": "running",
            "run_id": str(run.id), "trial_index": len(runs), "params": params}


def cancel_adaptive_search(db, *, user_id: str, search_id: str) -> dict:
    runs = _adaptive_runs(db, user_id=user_id, search_id=search_id)
    if not runs:
        raise ImageRunError("Adaptive search not found.", 404)
    for run in runs:
        config = dict(run.config_json or {})
        search = dict(config.get("image_adaptive_search") or {})
        search["state"] = "cancelled"
        config["image_adaptive_search"] = search
        run.config_json = config
    db.commit()
    from app.services.run_service import request_cancellation

    cancelled = []
    for run in runs:
        if run.status in ("queued", "running"):
            _run, changed = request_cancellation(db, str(run.id))
            if changed:
                cancelled.append(str(run.id))
    return {"search_id": search_id, "state": "cancelled", "cancelled_run_ids": cancelled}
