"""Fair, reproducible Feature Selection benchmark engine (P3).

The engine compares a baseline (no selector) against explicit selector
configurations from the nine existing methods. Fairness is structural:

- It only ever receives the outer *training* partition. The holdout is
  split off by the caller before benchmarking and is never passed in, so
  no candidate can be selected using holdout rows.
- One model, one preprocessing blueprint, one CV splitter (materialized
  once from a recorded seed), and one scoring metric are shared by every
  candidate. Each fold builds a fresh pipeline through the trainer's own
  ``_pipeline`` factory, so preprocessing and feature selection are fit
  on that fold's training rows only — never on validation rows.
- A candidate failure is isolated: it is recorded and the remaining
  candidates still run. Only cancellation, a lost execution lease, or
  the overall time budget stop the whole comparison.

The engine is persistence-free; the service layer stores fold/candidate
results through callbacks as they complete, which is what makes worker
retry safe (completed candidates are skipped, never duplicated).
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from app.core import trainer as trainer_mod
from app.core.feature_selection import METHODS, FeatureSelectionError

BENCHMARK_ENGINE_VERSION = "1"
MAX_STORED_SELECTED_FEATURES = 300
_LOWER_IS_BETTER = {"RMSE", "MAE"}


class BenchmarkCancelled(RuntimeError):
    """Cooperative cancellation reached a safe checkpoint."""


class BenchmarkLeaseLost(RuntimeError):
    """The executing worker no longer holds the benchmark lease."""


@dataclass(frozen=True)
class BenchmarkCandidateSpec:
    """One compared configuration; ``configuration=None`` is the baseline."""

    position: int
    method: str
    configuration: dict[str, Any] | None


@dataclass
class BenchmarkFoldOutcome:
    fold_index: int
    fold_signature: str
    status: str  # completed | failed | cancelled
    train_row_count: int
    validation_row_count: int
    metrics: dict[str, float] | None = None
    selected_features: list[str] = field(default_factory=list)
    selected_feature_count: int = 0
    runtime_seconds: float | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class BenchmarkCandidateOutcome:
    position: int
    method: str
    status: str  # completed | failed | cancelled
    fold_outcomes: list[BenchmarkFoldOutcome] = field(default_factory=list)
    metrics: dict[str, dict[str, Any]] | None = None
    primary_metric_mean: float | None = None
    primary_metric_std: float | None = None
    selected_feature_count_mean: float | None = None
    selected_feature_count_min: int | None = None
    selected_feature_count_max: int | None = None
    stability: dict[str, Any] | None = None
    runtime_seconds: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    rank: int | None = None
    is_best: bool = False


def fold_signature(train_indices: np.ndarray, validation_indices: np.ndarray) -> str:
    """Hash one fold's row positions in the training partition."""
    digest = hashlib.sha256()
    digest.update(b"melyron-benchmark-fold-v1\0")
    for indices in (train_indices, validation_indices):
        values = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
        digest.update(len(values).to_bytes(8, "big"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def build_cv_folds(
    y_train: pd.Series,
    *,
    task_type: str,
    cv_folds: int,
    random_state: int,
    split_strategy: str = "random",
    groups: Any = None,
    X_train: Any = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialize the shared folds once, exactly as the trainer splits.

    Stratified shuffled folds for classification, shuffled KFold for
    regression — the same splitter family, shuffle, and seed semantics as
    ``trainer._cv_configuration``, with the seed explicit so the recorded
    benchmark seed is the one actually used.
    """
    if not 2 <= int(cv_folds) <= 5:
        raise ValueError("cv_folds must be between 2 and 5.")
    if split_strategy == "group":
        if groups is None:
            raise ValueError("Group benchmark folds require groups.")
        splitter = (
            StratifiedGroupKFold(
                n_splits=int(cv_folds), shuffle=True,
                random_state=int(random_state),
            )
            if task_type == "classification"
            else GroupKFold(n_splits=int(cv_folds))
        )
    elif split_strategy == "time":
        splitter = TimeSeriesSplit(n_splits=int(cv_folds))
    elif X_train is not None and (
        duplicate_groups := trainer_mod._feature_group_ids(X_train)
    ) is not None:
        # M2: identical-feature rows stay in one fold, as in trainer CV.
        groups = duplicate_groups
        n_groups = int(len(np.unique(duplicate_groups)))
        if task_type == "classification":
            smallest = int(pd.Series(y_train).value_counts(dropna=False).min())
            folds = int(min(cv_folds, n_groups, smallest))
            if folds < 2:
                raise ValueError(
                    "Duplicate-feature groups prevent leakage-safe "
                    "benchmark folds; deduplicate or add distinct rows."
                )
            splitter = StratifiedGroupKFold(
                n_splits=folds, shuffle=True,
                random_state=int(random_state),
            )
        else:
            folds = int(min(cv_folds, n_groups, len(y_train) // 2))
            if folds < 2:
                raise ValueError(
                    "Duplicate-feature groups prevent leakage-safe "
                    "benchmark folds; deduplicate the dataset."
                )
            splitter = GroupKFold(n_splits=folds)
    elif task_type == "classification":
        splitter = StratifiedKFold(
            n_splits=int(cv_folds), shuffle=True, random_state=int(random_state)
        )
    elif task_type == "regression":
        splitter = KFold(
            n_splits=int(cv_folds), shuffle=True, random_state=int(random_state)
        )
    else:
        raise ValueError(f"Unsupported task type: {task_type}")
    positions = np.arange(len(y_train))
    folds = [
        (np.asarray(train_idx), np.asarray(validation_idx))
        for train_idx, validation_idx in splitter.split(positions, y_train, groups=groups)
    ]
    if groups is not None and task_type == "classification" and split_strategy != "time":
        # CR21: a fold training side must contain every class.
        labels = pd.Series(y_train).reset_index(drop=True)
        all_classes = set(labels.unique())
        for fold, (train_idx, _val_idx) in enumerate(folds, start=1):
            if set(labels.iloc[train_idx].unique()) != all_classes:
                raise ValueError(
                    f"Group cross-validation fold {fold} leaves a class out "
                    "of its training partition; add examples of that class "
                    "across groups or use fewer folds."
                )
    return folds


def _selected_feature_names(pipeline: Any, method: str) -> list[str]:
    """Selected feature names from a fitted fold pipeline.

    Baseline reports every transformed feature the model saw; SFS reports
    the original source columns it selected; every other selector reports
    the transformed names its support mask kept. Names come from fitted
    preprocessor/selector metadata only, never from name parsing.
    """
    if method == "baseline":
        preprocessor = pipeline.named_steps["prep"]
        return [str(value) for value in preprocessor.get_feature_names_out()]
    selector = pipeline.named_steps["feature_selection"]
    if method == "sfs":
        return [str(name) for name in selector.selected_source_features_]
    preprocessor = pipeline.named_steps["prep"]
    names = [str(value) for value in preprocessor.get_feature_names_out()]
    if len(names) != int(selector.n_features_in_):
        raise FeatureSelectionError(
            "The fitted preprocessor feature names do not match the "
            "selector input dimensions."
        )
    return [name for name, keep in zip(names, selector.support_, strict=False) if keep]


def _safe_error(exc: BaseException) -> tuple[str, str]:
    """Stable error code + bounded message without dataset values."""
    if "non-finite" in str(exc):
        code = "non_finite_metric"
    elif isinstance(exc, FeatureSelectionError):
        code = "selector_failed"
    elif isinstance(exc, (ValueError, TypeError)):
        code = "candidate_configuration_invalid"
    elif isinstance(exc, MemoryError):
        code = "candidate_memory_exceeded"
    else:
        code = "candidate_failed"
    # CR30: category-only message; raw exception text can embed data values.
    message = {
        "non_finite_metric": "Candidate produced a non-finite metric in a cross-validation fold.",
        "selector_failed": "Feature selector failed in a cross-validation fold; details withheld.",
        "candidate_configuration_invalid": "Candidate configuration is invalid for this data; details withheld.",
        "candidate_memory_exceeded": "Candidate exceeded available memory; details withheld.",
        "candidate_failed": "Candidate failed in a cross-validation fold; details withheld.",
    }[code]
    return code, message


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = float(np.mean(values))
    # Sample standard deviation across folds (0 for a single value).
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return mean, std


def _stability(selected_sets: list[set[str]]) -> dict[str, Any]:
    """Selection frequency and mean pairwise Jaccard across folds."""
    fold_count = len(selected_sets)
    if fold_count == 0:
        return {
            "mean_pairwise_jaccard": 0.0,
            "fold_count": 0,
            "selection_frequency": {},
            "selection_frequency_truncated": 0,
        }
    jaccards: list[float] = []
    for left in range(fold_count):
        for right in range(left + 1, fold_count):
            union = selected_sets[left] | selected_sets[right]
            if not union:
                jaccards.append(1.0)
            else:
                jaccards.append(
                    len(selected_sets[left] & selected_sets[right]) / len(union)
                )
    frequency: dict[str, float] = {}
    for selected in selected_sets:
        for name in selected:
            frequency[name] = frequency.get(name, 0.0) + 1.0 / fold_count
    ordered = sorted(frequency.items(), key=lambda item: (-item[1], item[0]))
    stored = ordered[:MAX_STORED_SELECTED_FEATURES]
    return {
        "mean_pairwise_jaccard": float(np.mean(jaccards)) if jaccards else 1.0,
        "fold_count": fold_count,
        "selection_frequency": {name: round(value, 6) for name, value in stored},
        "selection_frequency_truncated": max(0, len(ordered) - len(stored)),
    }


def rank_candidates(
    outcomes: list[BenchmarkCandidateOutcome], *, primary_metric: str
) -> None:
    """Rank completed candidates in place; best is rank 1.

    Primary metric mean decides (lower wins for RMSE/MAE). Ties prefer
    fewer selected features, then lower runtime, then declared position,
    so ranking is fully deterministic for identical results.
    """
    completed = [
        outcome
        for outcome in outcomes
        if outcome.status == "completed"
        and outcome.primary_metric_mean is not None
        and math.isfinite(float(outcome.primary_metric_mean))
    ]
    direction = 1.0 if primary_metric in _LOWER_IS_BETTER else -1.0

    def sort_key(outcome: BenchmarkCandidateOutcome):
        return (
            direction * float(outcome.primary_metric_mean),
            float(outcome.selected_feature_count_mean or 0.0),
            float(outcome.runtime_seconds or 0.0),
            outcome.position,
        )

    for outcome in outcomes:
        outcome.rank = None
        outcome.is_best = False
    for rank, outcome in enumerate(sorted(completed, key=sort_key), start=1):
        outcome.rank = rank
        outcome.is_best = rank == 1


def run_benchmark(
    *,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: Any,
    model: Any,
    task_type: str,
    cv_folds: int,
    cv_scoring: str,
    random_state: int,
    candidates: list[BenchmarkCandidateSpec],
    cancel_check: Callable[[], bool] | None = None,
    lease_check: Callable[[], bool] | None = None,
    deadline_monotonic: float | None = None,
    skip_positions: set[int] | None = None,
    on_candidate_start: Callable[[BenchmarkCandidateSpec], None] | None = None,
    on_fold_outcome: Callable[[BenchmarkCandidateSpec, BenchmarkFoldOutcome], None]
    | None = None,
    on_candidate_outcome: Callable[[BenchmarkCandidateOutcome], None] | None = None,
    split_strategy: str = "random",
    groups: Any = None,
) -> list[BenchmarkCandidateOutcome]:
    """Evaluate every candidate on the same folds; return all outcomes.

    ``skip_positions`` supports worker retry: candidates already stored as
    completed/failed are not re-run and produce no outcome here (the
    caller merges stored results for ranking). Cancellation and lease
    loss raise after recording the interrupted candidate as cancelled via
    ``on_candidate_outcome``.
    """
    if task_type not in {"classification", "regression"}:
        raise ValueError(f"Unsupported task type: {task_type}")
    primary_metric = trainer_mod._validated_cv_scoring(task_type, cv_scoring)
    for spec in candidates:
        if spec.method != "baseline" and spec.method not in METHODS:
            raise ValueError(f"Unsupported feature-selection method '{spec.method}'.")
        if (spec.method == "baseline") != (spec.configuration is None):
            raise ValueError(
                "The baseline candidate has no configuration; every other "
                "candidate requires an explicit configuration."
            )
    if split_strategy != "random" and any(
        spec.method == "sfs" for spec in candidates
    ):
        raise ValueError(
            "SFS inner cross-validation does not support group/time "
            "splitting; remove the SFS candidate or use split_strategy "
            "'random' instead of leaking across the split."
        )
    folds = build_cv_folds(
        y_train, task_type=task_type, cv_folds=cv_folds,
        random_state=random_state, split_strategy=split_strategy, groups=groups,
        X_train=X_train if split_strategy == "random" else None,
    )
    signatures = [fold_signature(train_idx, val_idx) for train_idx, val_idx in folds]
    skip = set(skip_positions or set())
    outcomes: list[BenchmarkCandidateOutcome] = []
    # One SFS cache per benchmark: identical fold partitions across SFS
    # candidates reuse selections exactly as repeated trainer fits would.
    sfs_cache: dict[str, Any] = {}

    def _checkpoint() -> None:
        if lease_check is not None and not lease_check():
            raise BenchmarkLeaseLost("The benchmark execution lease was lost.")
        if cancel_check is not None and cancel_check():
            raise BenchmarkCancelled(
                "Benchmark stopped at a safe cancellation checkpoint."
            )

    for spec in candidates:
        if spec.position in skip:
            continue
        if on_candidate_start is not None:
            on_candidate_start(spec)
        started = time.perf_counter()
        fold_outcomes: list[BenchmarkFoldOutcome] = []
        selected_sets: list[set[str]] = []
        status = "completed"
        error_code: str | None = None
        error_message: str | None = None
        try:
            for fold_index, (train_idx, validation_idx) in enumerate(folds, start=1):
                _checkpoint()
                if (
                    deadline_monotonic is not None
                    and time.monotonic() >= deadline_monotonic
                ):
                    status = "failed"
                    error_code = "time_budget_exceeded"
                    error_message = (
                        "The benchmark time budget was exhausted before this "
                        "candidate finished; remaining candidates were not run."
                    )
                    break
                fold_started = time.perf_counter()
                try:
                    pipeline = trainer_mod._pipeline(
                        preprocessor,
                        model,
                        projected_rows=len(X_train),
                        feature_selection_config=spec.configuration,
                        task_type=task_type,
                        cv_folds=int(cv_folds),
                        cv_scoring=primary_metric,
                        sfs_cache=sfs_cache,
                        cancel_check=cancel_check,
                        random_state=int(random_state),
                    )
                    # Fit on this fold's training rows only: preprocessing
                    # and selection never see validation (or holdout) rows.
                    pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                    predictions = pipeline.predict(X_train.iloc[validation_idx])
                    metrics = trainer_mod._calculate_metrics(
                        y_train.iloc[validation_idx], predictions, task_type,
                        labels=(
                            trainer_mod._label_universe(y_train)
                            if task_type == "classification" else None
                        ),
                    )
                    # CR3: a non-finite metric (NaN predictions, inf
                    # target) fails the candidate; it must never be
                    # averaged into a winning 0.0 for RMSE/MAE.
                    if any(
                        not math.isfinite(float(value))
                        for value in metrics.values()
                    ):
                        raise ValueError(
                            "Candidate produced a non-finite metric in a "
                            "cross-validation fold."
                        )
                    selected = _selected_feature_names(pipeline, spec.method)
                    # CR17: count in transformed-feature units for every
                    # candidate (SFS names are source columns).
                    if spec.method == "sfs":
                        selected_count = len(
                            pipeline.named_steps["feature_selection"]
                            .sfs_transformed_feature_names_
                        )
                    else:
                        selected_count = len(selected)
                except trainer_mod.TrainingCancelled:
                    raise BenchmarkCancelled(
                        "Benchmark stopped at a safe cancellation checkpoint."
                    ) from None
                except Exception as exc:  # candidate isolation, see module doc
                    code, message = _safe_error(exc)
                    fold_outcome = BenchmarkFoldOutcome(
                        fold_index=fold_index,
                        fold_signature=signatures[fold_index - 1],
                        status="failed",
                        train_row_count=int(len(train_idx)),
                        validation_row_count=int(len(validation_idx)),
                        runtime_seconds=time.perf_counter() - fold_started,
                        error_code=code,
                        error_message=message,
                    )
                    fold_outcomes.append(fold_outcome)
                    if on_fold_outcome is not None:
                        on_fold_outcome(spec, fold_outcome)
                    status = "failed"
                    error_code, error_message = code, message
                    break
                fold_outcome = BenchmarkFoldOutcome(
                    fold_index=fold_index,
                    fold_signature=signatures[fold_index - 1],
                    status="completed",
                    train_row_count=int(len(train_idx)),
                    validation_row_count=int(len(validation_idx)),
                    metrics={name: float(value) for name, value in metrics.items()},
                    selected_features=selected[:MAX_STORED_SELECTED_FEATURES],
                    selected_feature_count=int(selected_count),
                    runtime_seconds=time.perf_counter() - fold_started,
                )
                fold_outcomes.append(fold_outcome)
                selected_sets.append(set(selected))
                if on_fold_outcome is not None:
                    on_fold_outcome(spec, fold_outcome)
                # CR17: deadline is also checked after a fold, so one long
                # fold cannot silently overrun the whole budget.
                if (
                    deadline_monotonic is not None
                    and time.monotonic() >= deadline_monotonic
                    and fold_index < len(folds)
                ):
                    status = "failed"
                    error_code = "time_budget_exceeded"
                    error_message = (
                        "The benchmark time budget was exhausted before this "
                        "candidate finished; remaining candidates were not run."
                    )
                    break
        except (BenchmarkCancelled, BenchmarkLeaseLost) as exc:
            outcome = BenchmarkCandidateOutcome(
                position=spec.position,
                method=spec.method,
                status="cancelled",
                fold_outcomes=fold_outcomes,
                runtime_seconds=time.perf_counter() - started,
                error_code=(
                    "cancelled"
                    if isinstance(exc, BenchmarkCancelled)
                    else "lease_lost"
                ),
                error_message=str(exc),
            )
            outcomes.append(outcome)
            if on_candidate_outcome is not None:
                on_candidate_outcome(outcome)
            raise

        outcome = BenchmarkCandidateOutcome(
            position=spec.position,
            method=spec.method,
            status=status,
            fold_outcomes=fold_outcomes,
            runtime_seconds=time.perf_counter() - started,
            error_code=error_code,
            error_message=error_message,
        )
        completed_folds = [fold for fold in fold_outcomes if fold.status == "completed"]
        if status == "completed" and completed_folds:
            metric_names = list(completed_folds[0].metrics or {})
            outcome.metrics = {}
            # CR8: size-weighted aggregation across unequal folds.
            fold_weights = np.asarray(
                [fold.validation_row_count for fold in completed_folds], dtype=float
            )
            fold_weights = fold_weights / fold_weights.sum()
            for name in metric_names:
                values = [float((fold.metrics or {})[name]) for fold in completed_folds]
                _, std = _mean_std(values)
                if name == "RMSE":
                    mean = float(np.sqrt(np.sum(fold_weights * np.asarray(values) ** 2)))
                else:
                    mean = float(np.sum(fold_weights * np.asarray(values)))
                outcome.metrics[name] = {
                    "mean": mean,
                    "std": std,
                    "fold_values": values,
                    "aggregation": "validation_size_weighted",
                }
            primary = outcome.metrics.get(primary_metric)
            if primary is not None:
                outcome.primary_metric_mean = float(primary["mean"])
                outcome.primary_metric_std = float(primary["std"])
            counts = [fold.selected_feature_count for fold in completed_folds]
            outcome.selected_feature_count_mean = float(np.mean(counts))
            outcome.selected_feature_count_min = int(min(counts))
            outcome.selected_feature_count_max = int(max(counts))
            outcome.stability = _stability(selected_sets)
        outcomes.append(outcome)
        if on_candidate_outcome is not None:
            on_candidate_outcome(outcome)
        if error_code == "time_budget_exceeded":
            # The budget is global: mark every remaining candidate the
            # same way instead of starting work that cannot finish.
            for remaining in candidates:
                if remaining.position <= spec.position or remaining.position in skip:
                    continue
                if on_candidate_start is not None:
                    on_candidate_start(remaining)
                remaining_outcome = BenchmarkCandidateOutcome(
                    position=remaining.position,
                    method=remaining.method,
                    status="failed",
                    runtime_seconds=0.0,
                    error_code="time_budget_exceeded",
                    error_message=error_message,
                )
                outcomes.append(remaining_outcome)
                if on_candidate_outcome is not None:
                    on_candidate_outcome(remaining_outcome)
            break

    rank_candidates(outcomes, primary_metric=primary_metric)
    return outcomes
