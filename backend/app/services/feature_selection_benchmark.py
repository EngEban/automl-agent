"""Feature Selection benchmark lifecycle service (P3).

Creation validates ownership context, dataset fingerprint, and resource
budgets before queueing; execution re-verifies fingerprint and resolved
config before running, so a changed dataset or policy marks the benchmark
``stale`` instead of producing results for data that no longer exists.
Adoption converts a completed candidate into a pending P2 recommendation
(never a direct execution) after the same freshness re-check.

Execution fencing uses a DB lease: ``lease_attempt_id`` + ``heartbeat_at``
on the benchmark row. Every worker write first touches the lease with a
conditional update, so a worker that lost its lease cannot write results.
A redelivered Celery task reclaims a run whose heartbeat went stale;
completed/failed candidates are skipped and an interrupted candidate is
re-run from scratch after clearing its partial fold rows, so retries
never duplicate results.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, time as day_time, timedelta, timezone
from typing import Any, Callable
from uuid import UUID, uuid4

import pandas as pd
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core import trainer as trainer_mod
from app.core.feature_selection import (
    RFE_MAX_ELIMINATION_CYCLES,
    SFS_MAX_ESTIMATOR_FITS,
    sfs_cost_estimate,
)
from app.core.feature_selection_benchmark import (
    BENCHMARK_ENGINE_VERSION,
    BenchmarkCandidateOutcome,
    BenchmarkCandidateSpec,
    BenchmarkCancelled,
    BenchmarkFoldOutcome,
    BenchmarkLeaseLost,
    rank_candidates,
    run_benchmark,
)
from app.core.model_selector import get_candidate_models, is_categorical_target_schema
from app.db.models import (
    FeatureSelectionBenchmark,
    FeatureSelectionBenchmarkCandidate,
    FeatureSelectionBenchmarkFoldResult,
    FeatureSelectionRecommendation,
    Session,
    User,
)
from app.schemas.execution_configuration import ExecutionNeedsInput, ExecutionOptions
from app.schemas.feature_selection_benchmark import (
    BENCHMARK_CONTRACT_VERSION,
    BenchmarkAdoptionResponse,
    BenchmarkCandidateRead,
    BenchmarkFoldResultRead,
    BenchmarkMetricSummary,
    BenchmarkStabilityRead,
    FeatureSelectionBenchmarkRequest,
    FeatureSelectionBenchmarkResponse,
)
from app.schemas.feature_selection_recommendation import (
    DatasetFingerprintRead,
    FeatureSelectionRecommendationRequest,
)
from app.services import feature_selection_resolution
from app.services.dataset_fingerprint import compute_dataset_fingerprint
from app.services.execution_configuration import validate_execution_configuration
from app.services.feature_selection_recommendation import (
    RecommendationGenerationError,
    RecommendationLifecycleError,
    create_persisted_recommendation,
    get_recommendation,
)
from app.workflows.tabular_workflow import TabularWorkflow

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = ("queued", "running", "cancelling")
FINISHED_STATUSES = ("completed", "partial_success")
TERMINAL_STATUSES = ("completed", "partial_success", "failed", "cancelled", "stale")
_CANDIDATE_TERMINAL = ("completed", "failed")


class BenchmarkError(ValueError):
    """A safe benchmark error with an HTTP-compatible status and code."""

    def __init__(self, code: str, detail: str, *, status_code: int = 409):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status_code = status_code


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _limits_snapshot() -> dict[str, int]:
    return {
        "max_candidates": int(settings.FS_BENCHMARK_MAX_CANDIDATES),
        "max_folds": int(settings.FS_BENCHMARK_MAX_FOLDS),
        "max_rows": int(settings.FS_BENCHMARK_MAX_ROWS),
        "max_feature_columns": int(settings.FS_BENCHMARK_MAX_FEATURE_COLUMNS),
        "max_runtime_seconds": int(settings.FS_BENCHMARK_MAX_RUNTIME_SECONDS),
        "max_memory_mb": int(settings.FS_BENCHMARK_MAX_MEMORY_MB),
        "sfs_max_total_estimator_fits": int(
            settings.FS_BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS
        ),
        "rfe_max_total_cycles": int(settings.FS_BENCHMARK_RFE_MAX_TOTAL_CYCLES),
    }


@dataclass
class _ResolvedContext:
    configuration: Any
    prepared: Any
    X_train: pd.DataFrame
    y_train: pd.Series
    holdout_row_count: int
    model_name: str
    model_selection_source: str
    cv_folds: int
    cv_scoring: str
    candidates: list[BenchmarkCandidateSpec]
    config: dict[str, Any]
    config_fingerprint: str
    dataset_fingerprint: DatasetFingerprintRead
    benchmark_fingerprint: str
    estimated_transformed_width: int
    split_strategy: str = "random"
    split_groups: Any = None


def _rfe_estimated_cycles(width: int, top_k: int, step: float | None) -> int:
    """Simulate RFE elimination cycles for the estimated transformed width."""
    resolved_step = 0.1 if step is None else float(step)
    remaining = max(int(width), 1)
    target = max(int(top_k), 1)
    cycles = 0
    while remaining > target and cycles < 10_000:
        if resolved_step < 1:
            remove = max(1, int(resolved_step * remaining))
        else:
            remove = int(resolved_step)
        remaining -= min(remove, remaining - target)
        cycles += 1
    return cycles


def _resolve_context(
    request: FeatureSelectionBenchmarkRequest,
    frame: pd.DataFrame,
    *,
    stored_target: str | None,
) -> _ResolvedContext:
    """Resolve and budget-check a benchmark against the current dataset.

    Raises BenchmarkError with an explicit reason for every refusal; this
    runs at creation, again in the worker before execution, and again
    before adoption, and the fingerprints must match across all three.
    """
    if not isinstance(frame, pd.DataFrame):
        raise BenchmarkError(
            "dataset_unavailable", "The selected dataset is unavailable.",
            status_code=409,
        )
    limits = _limits_snapshot()
    if len(request.candidates) > limits["max_candidates"]:
        raise BenchmarkError(
            "resource_budget_exceeded",
            f"A benchmark compares at most {limits['max_candidates']} selector "
            f"configurations plus the baseline; {len(request.candidates)} were "
            "requested. Remove candidates or split the comparison.",
            status_code=422,
        )
    if len(frame) > limits["max_rows"]:
        raise BenchmarkError(
            "resource_budget_exceeded",
            f"Benchmarks are limited to {limits['max_rows']:,} dataset rows; "
            f"this dataset has {len(frame):,}. Reduce the dataset or raise "
            "FS_BENCHMARK_MAX_ROWS.",
            status_code=422,
        )
    try:
        configuration = validate_execution_configuration(
            request.session_id,
            request.options,
            frame,
            stored_target=stored_target,
        )
    except (TypeError, ValueError) as exc:
        raise BenchmarkError(
            "benchmark_configuration_invalid", str(exc), status_code=422
        ) from None
    if isinstance(configuration, ExecutionNeedsInput):
        raise BenchmarkError(
            "target_required",
            "Choose a target column before running a benchmark.",
            status_code=422,
        )

    workflow = TabularWorkflow()
    prepared = workflow.prepare_training_data(
        frame, configuration.target_column, request.options.preprocessing
    )
    feature_columns = int(prepared.X.shape[1])
    if feature_columns > limits["max_feature_columns"]:
        raise BenchmarkError(
            "resource_budget_exceeded",
            f"Benchmarks are limited to {limits['max_feature_columns']} feature "
            f"columns; this dataset has {feature_columns}. Reduce source "
            "features or raise FS_BENCHMARK_MAX_FEATURE_COLUMNS.",
            status_code=422,
        )
    _split_groups = None
    # Reproduce the trainer's outer split and keep only training rows.
    # The holdout is counted and declared, never handed to the engine.
    if configuration.task_type_source == "inferred":
        X_train, X_holdout, y_train, _y_holdout, resolved_task = (
            trainer_mod._split_data_after_training_inference(
                prepared.X,
                prepared.y,
                target_is_categorical=is_categorical_target_schema(
                    frame[configuration.target_column]
                ),
                target_name=configuration.target_column,
                random_state=configuration.effective_training.random_state,
            )
        )
        if resolved_task != configuration.task_type:
            raise BenchmarkError(
                "benchmark_configuration_invalid",
                "The resolved task type changed during benchmark validation.",
                status_code=422,
            )
    elif (configuration.split_strategy or "random") != "random":
        from dataclasses import replace as _dc_replace

        from app.core import preprocessing as _prep
        from app.core.split_strategy import holdout_indices as _holdout

        _split_column = configuration.group_column or configuration.time_column
        _train_idx, _test_idx, _meta = _holdout(
            prepared.X, prepared.y,
            strategy=configuration.split_strategy,
            split_column=_split_column,
            task_type=configuration.task_type,
            test_size=float(settings.TEST_SIZE),
            random_state=configuration.effective_training.random_state,
        )
        _split_values = prepared.X[_split_column]
        _X = prepared.X.drop(columns=[_split_column])
        _preprocessor, _ops = _prep.build_preprocessor(
            _X, prepared.preprocessing_config
        )
        prepared = _dc_replace(
            prepared, X=_X, preprocessor=_preprocessor,
            preprocessing_operations=_ops,
        )
        X_train, X_holdout = _X.iloc[_train_idx], _X.iloc[_test_idx]
        y_train = prepared.y.iloc[_train_idx]
        _split_groups = (
            _split_values.iloc[_train_idx].reset_index(drop=True)
            if configuration.split_strategy == "group" else None
        )
        if configuration.split_strategy == "time":
            _order = _split_values.iloc[_train_idx].argsort(kind="stable")
            X_train = X_train.iloc[_order].reset_index(drop=True)
            y_train = y_train.iloc[_order].reset_index(drop=True)
    else:
        X_train, X_holdout, y_train, _y_holdout = trainer_mod._split_data(
            prepared.X, prepared.y, configuration.task_type,
            random_state=configuration.effective_training.random_state,
        )
    task_type = configuration.task_type
    cv_folds = int(configuration.effective_training.cv_folds)
    if cv_folds > limits["max_folds"]:
        raise BenchmarkError(
            "resource_budget_exceeded",
            f"Benchmarks are limited to {limits['max_folds']} CV folds; "
            f"{cv_folds} were resolved. Choose fewer folds or raise "
            "FS_BENCHMARK_MAX_FOLDS.",
            status_code=422,
        )
    cv_scoring = configuration.effective_training.cv_scoring
    model_name = str(configuration.effective_training.model_candidates[0])
    model_selection_source = (
        "explicit" if request.options.model_selection else "default_first_candidate"
    )

    width_estimate = feature_selection_resolution.estimate_transformed_width(
        X_train, prepared.preprocessing_config
    )
    estimated_width = int(width_estimate["estimated_transformed_width"])
    # Conservative dense-memory estimate: float64 matrix plus working
    # copies during preprocessing/selection/model fitting.
    estimated_memory_mb = (
        len(X_train) * max(estimated_width, feature_columns) * 8 * 3 / (1024 * 1024)
    )
    if estimated_memory_mb > limits["max_memory_mb"]:
        raise BenchmarkError(
            "resource_budget_exceeded",
            f"Estimated benchmark memory {estimated_memory_mb:.0f} MB exceeds "
            f"the {limits['max_memory_mb']} MB budget for "
            f"{len(X_train):,} training rows and an estimated transformed "
            f"width of {estimated_width}. Reduce rows/features or raise "
            "FS_BENCHMARK_MAX_MEMORY_MB.",
            status_code=422,
        )

    candidates: list[BenchmarkCandidateSpec] = [
        BenchmarkCandidateSpec(position=0, method="baseline", configuration=None)
    ]
    warnings: list[str] = [
        # CR17: ranking is conditional on the single evaluation model.
        f"Selectors are ranked with {model_name} only; the best selector "
        "for this model may not be best for a different model family. "
        "Adoption pins training to this evaluation model."
    ]
    estimates: list[dict[str, Any]] = []
    seen_fingerprints: set[str] = set()
    for offset, candidate_config in enumerate(request.candidates, start=1):
        config_dict = candidate_config.model_dump(mode="json", exclude_none=True)
        fingerprint = _canonical_digest(
            {"method": candidate_config.method, "configuration": config_dict}
        )
        if fingerprint in seen_fingerprints:
            raise BenchmarkError(
                "duplicate_candidate",
                f"Candidate {offset} duplicates an earlier configuration "
                f"({candidate_config.method}); each configuration can be "
                "compared only once per benchmark.",
                status_code=422,
            )
        seen_fingerprints.add(fingerprint)
        if candidate_config.method == "chi2" and task_type != "classification":
            raise BenchmarkError(
                "candidate_not_applicable",
                "Chi-Square selection supports classification targets only; "
                f"this dataset resolved to {task_type}. Remove the chi2 "
                "candidate.",
                status_code=422,
            )
        estimate: dict[str, Any] = {"method": candidate_config.method}
        if candidate_config.method == "sfs":
            top_k = int(candidate_config.top_k or 0)
            if top_k > feature_columns:
                raise BenchmarkError(
                    "candidate_not_applicable",
                    f"SFS top_k={top_k} exceeds the {feature_columns} source "
                    "feature columns it selects from.",
                    status_code=422,
                )
            cost = sfs_cost_estimate(
                n_features=feature_columns,
                top_k=top_k,
                direction=str(candidate_config.direction or "forward"),
                inner_folds=cv_folds,
                outer_folds=cv_folds,
            )
            total_fits = int(cost["estimated_estimator_fits"]) * cv_folds
            estimate["sfs_estimated_total_estimator_fits"] = total_fits
            estimate["sfs_estimated_fits_per_fold"] = int(
                cost["estimated_estimator_fits"]
            )
            if int(cost["max_estimator_fits_with_retries"]) > SFS_MAX_ESTIMATOR_FITS:
                raise BenchmarkError(
                    "resource_budget_exceeded",
                    "This SFS configuration would exceed the per-fit estimator "
                    f"budget ({SFS_MAX_ESTIMATOR_FITS:,} fits) on a single "
                    f"fold: estimated {int(cost['estimated_estimator_fits']):,} "
                    "fits before convergence retries. Reduce top_k, source "
                    "features, or folds.",
                    status_code=422,
                )
            if total_fits > limits["sfs_max_total_estimator_fits"]:
                raise BenchmarkError(
                    "resource_budget_exceeded",
                    f"SFS would need an estimated {total_fits:,} estimator "
                    f"fits across {cv_folds} folds, above the benchmark "
                    f"budget of {limits['sfs_max_total_estimator_fits']:,}. "
                    "Reduce top_k, source features, or folds, or raise "
                    "FS_BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS.",
                    status_code=422,
                )
            if total_fits > limits["sfs_max_total_estimator_fits"] // 2:
                warnings.append(
                    f"SFS candidate {offset} uses over half the SFS fit "
                    f"budget (estimated {total_fits:,} fits)."
                )
        elif candidate_config.method == "rfe":
            cycles = _rfe_estimated_cycles(
                estimated_width, int(candidate_config.top_k or 1),
                candidate_config.step,
            )
            total_cycles = cycles * cv_folds
            estimate["rfe_estimated_cycles_per_fold"] = cycles
            estimate["rfe_estimated_total_cycles"] = total_cycles
            if cycles > RFE_MAX_ELIMINATION_CYCLES:
                raise BenchmarkError(
                    "resource_budget_exceeded",
                    f"RFE would need an estimated {cycles} elimination cycles "
                    f"per fold at the estimated transformed width "
                    f"{estimated_width}, above the per-fit cap of "
                    f"{RFE_MAX_ELIMINATION_CYCLES}. Increase step or top_k.",
                    status_code=422,
                )
            if total_cycles > limits["rfe_max_total_cycles"]:
                raise BenchmarkError(
                    "resource_budget_exceeded",
                    f"RFE would need an estimated {total_cycles} elimination "
                    f"cycles across {cv_folds} folds, above the benchmark "
                    f"budget of {limits['rfe_max_total_cycles']}. Increase "
                    "step/top_k, reduce folds, or raise "
                    "FS_BENCHMARK_RFE_MAX_TOTAL_CYCLES.",
                    status_code=422,
                )
        elif estimated_width > 300 and candidate_config.method in {
            "correlation_filter",
            "mutual_information",
            "univariate_test",
            "chi2",
            "extra_trees",
            "l1_model",
        }:
            warnings.append(
                f"{candidate_config.method} candidate {offset} is limited to "
                f"300 transformed features; the estimated width is "
                f"{estimated_width}, so this candidate may fail in isolation."
            )
        estimates.append(estimate)
        candidates.append(
            BenchmarkCandidateSpec(
                position=offset,
                method=candidate_config.method,
                configuration=config_dict,
            )
        )

    fingerprint_result = compute_dataset_fingerprint(frame)
    if fingerprint_result.status != "available" or not fingerprint_result.sha256:
        raise BenchmarkError(
            "dataset_fingerprint_unavailable",
            "A benchmark requires a verifiable dataset fingerprint so stale "
            f"results can never be adopted ({fingerprint_result.reason}).",
            status_code=422,
        )
    dataset_fingerprint = DatasetFingerprintRead.model_validate(
        fingerprint_result.to_dict()
    )

    config: dict[str, Any] = {
        "contract_version": BENCHMARK_CONTRACT_VERSION,
        "engine_version": BENCHMARK_ENGINE_VERSION,
        "policy_version": feature_selection_resolution.POLICY_VERSION,
        "target_column": configuration.target_column,
        "task_type": task_type,
        "task_type_source": configuration.task_type_source,
        "model_name": model_name,
        "evaluation_model_name": model_name,
        "ranking_conditional_on_model": True,
        "selected_feature_count_unit": "transformed_features",
        "model_selection_source": model_selection_source,
        "preprocessing": prepared.preprocessing_config,
        "cv_folds": cv_folds,
        "cv_scoring": cv_scoring,
        "random_state": int(configuration.effective_training.random_state),
        "test_size": float(settings.TEST_SIZE),
        "holdout_policy": "reserved_not_used_for_selection",
        "split_strategy": configuration.split_strategy or "random",
        "group_column": configuration.group_column,
        "time_column": configuration.time_column,
        "training_row_count": int(len(X_train)),
        "holdout_row_count": int(len(X_holdout)),
        "feature_column_count": feature_columns,
        "estimated_transformed_width": estimated_width,
        "estimated_memory_mb": round(float(estimated_memory_mb), 3),
        "candidates": [
            {"method": spec.method, "configuration": spec.configuration}
            for spec in candidates
        ],
        "resource_estimates": estimates,
        "resource_limits": limits,
        "warnings": warnings,
    }
    config_fingerprint = _canonical_digest(config)
    benchmark_fingerprint = _canonical_digest(
        {
            "contract_version": BENCHMARK_CONTRACT_VERSION,
            "dataset_fingerprint": dataset_fingerprint.model_dump(mode="json"),
            "config_fingerprint": config_fingerprint,
        }
    )
    return _ResolvedContext(
        configuration=configuration,
        prepared=prepared,
        X_train=X_train,
        y_train=y_train,
        holdout_row_count=int(len(X_holdout)),
        model_name=model_name,
        model_selection_source=model_selection_source,
        cv_folds=cv_folds,
        cv_scoring=cv_scoring,
        candidates=candidates,
        config=config,
        config_fingerprint=config_fingerprint,
        dataset_fingerprint=dataset_fingerprint,
        benchmark_fingerprint=benchmark_fingerprint,
        estimated_transformed_width=estimated_width,
        split_strategy=configuration.split_strategy or "random",
        split_groups=_split_groups,
    )


def _candidate_fingerprint(spec: BenchmarkCandidateSpec) -> str:
    return _canonical_digest(
        {"method": spec.method, "configuration": spec.configuration}
    )


def _owned_benchmark(
    db: DBSession, benchmark_id: str, owner_id: str, *, for_update: bool = False
) -> FeatureSelectionBenchmark | None:
    try:
        parsed = str(UUID(benchmark_id))
    except (ValueError, TypeError, AttributeError):
        return None
    statement = select(FeatureSelectionBenchmark).where(
        FeatureSelectionBenchmark.id == parsed,
        FeatureSelectionBenchmark.user_id == owner_id,
    )
    if for_update:
        statement = statement.with_for_update()
    return db.scalars(statement).first()


def _response(
    db: DBSession,
    record: FeatureSelectionBenchmark,
    *,
    include_fold_results: bool = True,
) -> FeatureSelectionBenchmarkResponse:
    # Worker writes use conditional updates with synchronize_session=False,
    # so an identity-mapped row in this session may be stale; always read
    # the committed state. Callers only build responses after commit,
    # rollback, or a pure read.
    db.expire_all()
    candidates = list(
        db.scalars(
            select(FeatureSelectionBenchmarkCandidate)
            .where(FeatureSelectionBenchmarkCandidate.benchmark_id == record.id)
            .order_by(FeatureSelectionBenchmarkCandidate.position)
        )
    )
    recommendation_ids = [c.recommendation_id for c in candidates if c.recommendation_id]
    recommendations: dict[str, FeatureSelectionRecommendation] = {}
    if recommendation_ids:
        recommendations = {
            str(item.id): item
            for item in db.scalars(
                select(FeatureSelectionRecommendation).where(
                    FeatureSelectionRecommendation.id.in_(recommendation_ids)
                )
            )
        }
    fold_rows: dict[str, list[FeatureSelectionBenchmarkFoldResult]] = {}
    if include_fold_results and candidates:
        for row in db.scalars(
            select(FeatureSelectionBenchmarkFoldResult)
            .where(
                FeatureSelectionBenchmarkFoldResult.benchmark_id == record.id
            )
            .order_by(
                FeatureSelectionBenchmarkFoldResult.candidate_id,
                FeatureSelectionBenchmarkFoldResult.fold_index,
            )
        ):
            fold_rows.setdefault(str(row.candidate_id), []).append(row)

    candidate_reads: list[BenchmarkCandidateRead] = []
    best_candidate_id: str | None = None
    for candidate in candidates:
        if candidate.is_best:
            best_candidate_id = str(candidate.id)
        recommendation = (
            recommendations.get(str(candidate.recommendation_id))
            if candidate.recommendation_id
            else None
        )
        candidate_reads.append(
            BenchmarkCandidateRead(
                candidate_id=str(candidate.id),
                position=candidate.position,
                method=candidate.method,
                configuration=candidate.configuration_json,
                configuration_fingerprint=candidate.configuration_fingerprint,
                status=candidate.status,
                metrics=(
                    {
                        name: BenchmarkMetricSummary.model_validate(summary)
                        for name, summary in candidate.metrics_json.items()
                    }
                    if candidate.metrics_json
                    else None
                ),
                primary_metric_mean=candidate.primary_metric_mean,
                primary_metric_std=candidate.primary_metric_std,
                rank=candidate.rank,
                is_best=bool(candidate.is_best),
                selected_feature_count_mean=candidate.selected_feature_count_mean,
                selected_feature_count_min=candidate.selected_feature_count_min,
                selected_feature_count_max=candidate.selected_feature_count_max,
                stability=(
                    BenchmarkStabilityRead.model_validate(candidate.stability_json)
                    if candidate.stability_json
                    else None
                ),
                runtime_seconds=candidate.runtime_seconds,
                error_code=candidate.error_code,
                error_message=candidate.error_message,
                fold_results=[
                    BenchmarkFoldResultRead(
                        fold_index=row.fold_index,
                        fold_signature=row.fold_signature,
                        status=row.status,
                        train_row_count=row.train_row_count,
                        validation_row_count=row.validation_row_count,
                        metrics=row.metrics_json,
                        selected_features=list(row.selected_features_json or []),
                        selected_feature_count=row.selected_feature_count,
                        selected_features_truncated=max(
                            0,
                            row.selected_feature_count
                            - len(row.selected_features_json or []),
                        ),
                        runtime_seconds=row.runtime_seconds,
                        error_code=row.error_code,
                        error_message=row.error_message,
                    )
                    for row in fold_rows.get(str(candidate.id), [])
                ],
                recommendation_id=(
                    str(candidate.recommendation_id)
                    if candidate.recommendation_id
                    else None
                ),
                recommendation_status=(
                    recommendation.status if recommendation is not None else None
                ),
                recommendation_training_run_id=(
                    str(
                        recommendation.training_run_id
                        or recommendation.last_training_run_id
                    )
                    if recommendation is not None
                    and (
                        recommendation.training_run_id
                        or recommendation.last_training_run_id
                    )
                    else None
                ),
                adopted_at=_aware(candidate.adopted_at),
            )
        )
    return FeatureSelectionBenchmarkResponse(
        benchmark_id=str(record.id),
        session_id=str(record.session_id),
        status=record.status,
        target_column=record.target_column,
        task_type=record.task_type,
        model_name=record.model_name,
        cv_folds=record.cv_folds,
        cv_scoring=record.cv_scoring,
        random_state=record.random_state,
        holdout_row_count=record.holdout_row_count,
        training_row_count=record.training_row_count,
        feature_column_count=record.feature_column_count,
        estimated_transformed_width=record.estimated_transformed_width,
        dataset_fingerprint=DatasetFingerprintRead(
            status=record.dataset_fingerprint_status,
            algorithm=record.dataset_fingerprint_algorithm,
            sha256=record.dataset_fingerprint_sha256,
            reason=record.dataset_fingerprint_reason,
            row_count=record.dataset_row_count,
            column_count=record.dataset_column_count,
        ),
        config_fingerprint=record.config_fingerprint,
        benchmark_fingerprint=record.benchmark_fingerprint,
        config=record.config_json,
        progress_percent=record.progress_percent,
        current_step=record.current_step,
        total_units=record.total_units,
        completed_units=record.completed_units,
        attempt_count=record.attempt_count or 0,
        heartbeat_at=_aware(record.heartbeat_at),
        error_code=record.error_code,
        error_message=record.error_message,
        stale_reason=record.stale_reason,
        adoption_eligible=(
            record.status in FINISHED_STATUSES and record.stale_at is None
        ),
        best_candidate_id=best_candidate_id,
        candidates=candidate_reads,
        created_at=_aware(record.created_at),
        started_at=_aware(record.started_at),
        finished_at=_aware(record.finished_at),
        cancel_requested_at=_aware(record.cancel_requested_at),
        cancelled_at=_aware(record.cancelled_at),
        stale_at=_aware(record.stale_at),
    )


def _needs_dispatch(record: FeatureSelectionBenchmark) -> bool:
    if record.status == "queued":
        return True
    if record.status in {"running", "cancelling"}:
        heartbeat = _aware(record.heartbeat_at)
        if heartbeat is None:
            return True
        stale_after = timedelta(seconds=float(settings.RUN_WORKER_LEASE_SECONDS))
        return _now() - heartbeat > stale_after


# Recovery sweeper thresholds (Batch 03). A queued benchmark whose
# dispatch message was lost (app closed between commit and dispatch,
# broker message pruned/expired, soft time limit with no redelivery
# on the desktop SQLite broker) previously waited forever for an
# idempotent replay that might never come, holding the per-user
# active quota. The sweeper mirrors import recovery: bounded,
# CAS-claimed so concurrent sweepers dispatch once, and safe to
# over-dispatch because execute_benchmark's DB lease fences the
# actual execution (a duplicate delivery that loses the claim is a
# no-op, a cancelling row finalises cancelled on reclaim).
_RECOVERY_QUEUED_STALE_SECONDS = 900


def _recovery_heartbeat_stale_seconds() -> float:
    # Well past the lease the claim itself uses, so a live worker
    # that is merely delayed is not raced by the sweeper; matches
    # the desktop reconciliation liveness window.
    return max(float(settings.RUN_WORKER_LEASE_SECONDS) * 4, 300.0)


def recover_stale_benchmarks(
    db: DBSession,
    *,
    dispatch: Callable[[str], None] | None = None,
    limit: int = 20,
) -> dict[str, int]:
    """Re-dispatch benchmarks orphaned by a lost broker message.

    - ``queued`` untouched past the stale threshold: re-dispatched.
    - ``running``/``cancelling`` with a heartbeat stale past the
      recovery window (worker died, app closed mid-benchmark):
      re-dispatched; the redelivered task reclaims through the DB
      lease, skips finished candidates, and finalises a cancelling
      row as cancelled. No attempt cap: each reclaim resumes from
      completed candidates, so progress is monotonic, unlike an
      import restart.
    - Without a dispatcher nothing is touched (rows stay for a
      later pass that can dispatch).
    """
    counts = {"redispatched": 0, "dispatch_failed": 0}
    if dispatch is None:
        return counts
    now = _now()
    queued_before = now - timedelta(seconds=_RECOVERY_QUEUED_STALE_SECONDS)
    heartbeat_before = now - timedelta(
        seconds=_recovery_heartbeat_stale_seconds()
    )
    candidates = list(
        db.scalars(
            select(FeatureSelectionBenchmark)
            .where(FeatureSelectionBenchmark.status.in_(ACTIVE_STATUSES))
            .order_by(FeatureSelectionBenchmark.updated_at.asc())
            .limit(max(1, limit))
        )
    )
    for record in candidates:
        updated = _aware(record.updated_at)
        if updated is None:
            continue
        if record.status == "queued":
            if updated > queued_before:
                continue
        else:
            heartbeat = _aware(record.heartbeat_at)
            if heartbeat is not None and heartbeat > heartbeat_before:
                continue
            if updated > heartbeat_before:
                # A sweeper already re-dispatched recently (the CAS
                # touch below); give that delivery time to claim.
                continue
        # CAS touch: only the sweeper that moves updated_at from
        # the value it read may dispatch, so overlapping passes
        # (beat + API maintenance) do not double-dispatch.
        result = db.execute(
            update(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.id == record.id,
                FeatureSelectionBenchmark.status == record.status,
                FeatureSelectionBenchmark.updated_at == record.updated_at,
            )
            .values(updated_at=now)
            .execution_options(synchronize_session=False)
        )
        db.commit()
        if result.rowcount != 1:
            continue
        try:
            dispatch(str(record.id))
            counts["redispatched"] += 1
        except Exception as exc:
            logger.warning(
                "Benchmark recovery dispatch failed "
                "(benchmark_id=%s error_type=%s)",
                record.id,
                type(exc).__name__,
            )
            counts["dispatch_failed"] += 1
    return counts
    return False



def prune_benchmarks(
    db: DBSession,
    *,
    owner_id: str | None = None,
    now: datetime | None = None,
) -> int:
    """Delete terminal, unadopted benchmarks beyond retention bounds.

    A benchmark is eligible only when it is terminal, no candidate was
    adopted into a recommendation, and it is either older than
    ``FS_BENCHMARK_RETENTION_DAYS`` or beyond the newest
    ``FS_BENCHMARK_RETENTION_MAX_PER_USER`` terminal rows for its owner.
    Active rows are never touched. Returns the number deleted; the
    caller owns the transaction (this flushes but does not commit).
    """
    moment = now or _now()
    cutoff = moment - timedelta(days=int(settings.FS_BENCHMARK_RETENTION_DAYS))
    adopted = (
        select(FeatureSelectionBenchmarkCandidate.benchmark_id)
        .where(FeatureSelectionBenchmarkCandidate.recommendation_id.is_not(None))
        .distinct()
    )
    base = (
        select(FeatureSelectionBenchmark)
        .where(
            FeatureSelectionBenchmark.status.in_(TERMINAL_STATUSES),
            FeatureSelectionBenchmark.id.not_in(adopted),
        )
        .order_by(
            FeatureSelectionBenchmark.user_id,
            FeatureSelectionBenchmark.created_at.desc(),
            FeatureSelectionBenchmark.id.desc(),
        )
    )
    if owner_id is not None:
        base = base.where(FeatureSelectionBenchmark.user_id == owner_id)
    rows = list(db.scalars(base))
    keep_per_user = int(settings.FS_BENCHMARK_RETENTION_MAX_PER_USER)
    seen: dict[str, int] = {}
    doomed: list[FeatureSelectionBenchmark] = []
    for row in rows:
        rank = seen.get(str(row.user_id), 0)
        seen[str(row.user_id)] = rank + 1
        created = _aware(row.created_at)
        if rank >= keep_per_user or (created is not None and created < cutoff):
            doomed.append(row)
    batch = int(settings.FS_BENCHMARK_RETENTION_BATCH)
    for row in doomed[:batch]:
        db.delete(row)
    if doomed:
        db.flush()
    return min(len(doomed), batch)


def create_benchmark(
    db: DBSession,
    *,
    owner_id: str,
    request: FeatureSelectionBenchmarkRequest,
    frame: pd.DataFrame,
    stored_target: str | None = None,
    idempotency_key: str | None = None,
    dispatcher: Callable[[str], None] | None = None,
) -> tuple[FeatureSelectionBenchmarkResponse, bool]:
    """Persist a queued benchmark and dispatch it; returns (response, created).

    Only an explicit Idempotency-Key deduplicates retries. A replay of a
    queued or lease-stale benchmark re-dispatches it, which is also the
    manual recovery path if the first dispatch failed.
    """
    # Opportunistic retention: never blocks creation on cleanup failure.
    try:
        if prune_benchmarks(db, owner_id=owner_id):
            db.commit()
    except Exception:
        db.rollback()
        logger.warning("Benchmark retention prune failed; continuing creation.")
    normalized_key = idempotency_key.strip() if idempotency_key is not None else None
    if normalized_key is not None and not normalized_key:
        raise BenchmarkError(
            "invalid_idempotency_key", "Idempotency-Key cannot be blank.",
            status_code=400,
        )
    key_hash = (
        hashlib.sha256(normalized_key.encode("utf-8")).hexdigest()
        if normalized_key is not None
        else None
    )
    request_json = request.model_dump(mode="json", exclude_none=True)
    request_digest = _canonical_digest(request_json)

    def _existing() -> FeatureSelectionBenchmark | None:
        if key_hash is None:
            return None
        return db.scalars(
            select(FeatureSelectionBenchmark).where(
                FeatureSelectionBenchmark.user_id == owner_id,
                FeatureSelectionBenchmark.idempotency_key_hash == key_hash,
            )
        ).first()

    def _replay(record: FeatureSelectionBenchmark):
        if record.request_digest != request_digest:
            raise BenchmarkError(
                "idempotency_key_reused",
                "This Idempotency-Key was already used for a different "
                "benchmark request.",
            )
        if dispatcher is not None and _needs_dispatch(record):
            _dispatch(dispatcher, record)
        return _response(db, record), False

    existing = _existing()
    if existing is not None:
        return _replay(existing)

    context = _resolve_context(request, frame, stored_target=stored_target)

    # Serialize quota accounting per user (row lock where supported).
    db.scalars(
        select(User).where(User.id == owner_id).with_for_update()
    ).first()
    existing = _existing()
    if existing is not None:
        db.rollback()
        return _replay(existing)
    active_count = int(
        db.scalar(
            select(func.count())
            .select_from(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.user_id == owner_id,
                FeatureSelectionBenchmark.status.in_(ACTIVE_STATUSES),
            )
        )
        or 0
    )
    if active_count >= int(settings.FS_BENCHMARK_MAX_ACTIVE_PER_USER):
        db.rollback()
        raise BenchmarkError(
            "benchmark_quota_exceeded",
            "Too many active benchmarks. Wait for one to finish or cancel it "
            f"(limit {int(settings.FS_BENCHMARK_MAX_ACTIVE_PER_USER)} active "
            "per user).",
            status_code=429,
        )
    day_start = datetime.combine(_now().date(), day_time.min, tzinfo=timezone.utc)
    daily_count = int(
        db.scalar(
            select(func.count())
            .select_from(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.user_id == owner_id,
                FeatureSelectionBenchmark.created_at >= day_start,
            )
        )
        or 0
    )
    if daily_count >= int(settings.FS_BENCHMARK_MAX_PER_USER_PER_DAY):
        db.rollback()
        raise BenchmarkError(
            "benchmark_quota_exceeded",
            "Daily benchmark quota reached "
            f"({int(settings.FS_BENCHMARK_MAX_PER_USER_PER_DAY)} per user "
            "per day). Try again tomorrow.",
            status_code=429,
        )

    record = FeatureSelectionBenchmark(
        id=str(uuid4()),
        user_id=owner_id,
        session_id=request.session_id,
        status="queued",
        schema_version=BENCHMARK_CONTRACT_VERSION,
        request_json=request_json,
        request_digest=request_digest,
        config_json=context.config,
        config_fingerprint=context.config_fingerprint,
        benchmark_fingerprint=context.benchmark_fingerprint,
        target_column=context.configuration.target_column,
        task_type=context.configuration.task_type,
        model_name=context.model_name,
        cv_folds=context.cv_folds,
        cv_scoring=context.cv_scoring,
        random_state=context.configuration.effective_training.random_state,
        dataset_fingerprint_algorithm=context.dataset_fingerprint.algorithm,
        dataset_fingerprint_status=context.dataset_fingerprint.status,
        dataset_fingerprint_sha256=context.dataset_fingerprint.sha256,
        dataset_fingerprint_reason=context.dataset_fingerprint.reason,
        dataset_row_count=context.dataset_fingerprint.row_count,
        dataset_column_count=context.dataset_fingerprint.column_count,
        training_row_count=int(len(context.X_train)),
        holdout_row_count=context.holdout_row_count,
        feature_column_count=int(context.X_train.shape[1]),
        estimated_transformed_width=context.estimated_transformed_width,
        idempotency_key_hash=key_hash,
        total_units=len(context.candidates) * context.cv_folds,
        completed_units=0,
        current_step="queued",
    )
    record.task_id = record.id
    db.add(record)
    for spec in context.candidates:
        db.add(
            FeatureSelectionBenchmarkCandidate(
                id=str(uuid4()),
                benchmark_id=record.id,
                user_id=owner_id,
                session_id=request.session_id,
                position=spec.position,
                method=spec.method,
                configuration_json=spec.configuration,
                configuration_fingerprint=_candidate_fingerprint(spec),
                status="queued",
            )
        )
    try:
        db.commit()
        db.refresh(record)
    except IntegrityError:
        db.rollback()
        existing = _existing()
        if existing is None:
            raise
        return _replay(existing)
    if dispatcher is not None:
        _dispatch(dispatcher, record)
    return _response(db, record), True


def _dispatch(
    dispatcher: Callable[[str], None], record: FeatureSelectionBenchmark
) -> None:
    try:
        dispatcher(str(record.id))
    except Exception as exc:
        logger.warning(
            "Benchmark dispatch failed (benchmark_id=%s error_type=%s)",
            record.id,
            type(exc).__name__,
        )
        raise BenchmarkError(
            "benchmark_dispatch_failed",
            "The benchmark remains queued and can be safely dispatched again "
            "by repeating the request with the same Idempotency-Key.",
            status_code=503,
        ) from None


def get_benchmark(
    db: DBSession, *, benchmark_id: str, owner_id: str
) -> FeatureSelectionBenchmarkResponse | None:
    record = _owned_benchmark(db, benchmark_id, owner_id)
    if record is None:
        return None
    session = db.get(Session, record.session_id)
    if session is None or str(session.user_id) != str(owner_id):
        return None
    return _response(db, record)


def list_benchmarks(
    db: DBSession,
    *,
    owner_id: str,
    session_id: str | None = None,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[FeatureSelectionBenchmarkResponse]:
    statement = select(FeatureSelectionBenchmark).where(
        FeatureSelectionBenchmark.user_id == owner_id
    )
    if session_id is not None:
        statement = statement.where(
            FeatureSelectionBenchmark.session_id == session_id
        )
    if status is not None:
        statement = statement.where(FeatureSelectionBenchmark.status == status)
    records = db.scalars(
        statement.order_by(
            FeatureSelectionBenchmark.created_at.desc(),
            FeatureSelectionBenchmark.id.desc(),
        )
        .limit(max(1, min(int(limit), 100)))
        .offset(max(0, int(offset)))
    )
    # List views omit per-fold rows; detail reads include them.
    return [_response(db, record, include_fold_results=False) for record in records]


def cancel_benchmark(
    db: DBSession, *, benchmark_id: str, owner_id: str
) -> FeatureSelectionBenchmarkResponse:
    """Request cooperative cancellation; queued work stops immediately."""
    record = _owned_benchmark(db, benchmark_id, owner_id, for_update=True)
    if record is None:
        db.rollback()
        raise BenchmarkError(
            "benchmark_not_found", "Benchmark not found.", status_code=404
        )
    now = _now()
    if record.status == "cancelled":
        db.rollback()
        return _response(db, record)
    if record.status in TERMINAL_STATUSES:
        db.rollback()
        raise BenchmarkError(
            "invalid_transition",
            f"A {record.status} benchmark cannot be cancelled.",
        )
    if record.status == "queued":
        result = db.execute(
            update(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.id == record.id,
                FeatureSelectionBenchmark.status == "queued",
            )
            .values(
                status="cancelled",
                cancel_requested_at=now,
                cancelled_at=now,
                finished_at=now,
                current_step="cancelled",
                lease_attempt_id=None,
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount == 1:
            db.execute(
                update(FeatureSelectionBenchmarkCandidate)
                .where(
                    FeatureSelectionBenchmarkCandidate.benchmark_id == record.id,
                    FeatureSelectionBenchmarkCandidate.status.in_(
                        ("queued", "running")
                    ),
                )
                .values(status="cancelled", finished_at=now)
                .execution_options(synchronize_session=False)
            )
            db.commit()
            db.refresh(record)
            return _response(db, record)
        db.rollback()
        db.refresh(record)
        if record.status == "cancelled":
            return _response(db, record)
        # Lost the race with the worker claim; fall through to cancelling.
    result = db.execute(
        update(FeatureSelectionBenchmark)
        .where(
            FeatureSelectionBenchmark.id == record.id,
            FeatureSelectionBenchmark.status.in_(("running", "cancelling")),
        )
        .values(status="cancelling", cancel_requested_at=now, current_step="cancelling")
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        db.refresh(record)
        if record.status == "cancelled":
            return _response(db, record)
        raise BenchmarkError(
            "invalid_transition",
            f"A {record.status} benchmark cannot be cancelled.",
        )
    db.commit()
    db.refresh(record)
    return _response(db, record)


def _mark_stale(
    db: DBSession,
    record: FeatureSelectionBenchmark,
    *,
    reason: str,
    lease_attempt_id: str | None = None,
) -> None:
    now = _now()
    conditions = [FeatureSelectionBenchmark.id == record.id]
    if lease_attempt_id is not None:
        conditions.append(
            FeatureSelectionBenchmark.lease_attempt_id == lease_attempt_id
        )
    result = db.execute(
        update(FeatureSelectionBenchmark)
        .where(*conditions)
        .values(
            status="stale",
            stale_at=now,
            stale_reason=reason,
            finished_at=now,
            current_step="stale",
            lease_attempt_id=None,
            error_code="benchmark_stale",
            error_message=(
                "The dataset or benchmark policy changed; results are kept "
                "for inspection but cannot be adopted. Run a new benchmark."
            ),
        )
        .execution_options(synchronize_session=False)
    )
    if result.rowcount == 1:
        db.execute(
            update(FeatureSelectionBenchmarkCandidate)
            .where(
                FeatureSelectionBenchmarkCandidate.benchmark_id == record.id,
                FeatureSelectionBenchmarkCandidate.status.in_(
                    ("queued", "running")
                ),
            )
            .values(status="cancelled", finished_at=now)
            .execution_options(synchronize_session=False)
        )
    db.commit()
    db.refresh(record)


def _freshness_failure(
    record: FeatureSelectionBenchmark,
    *,
    session: Session,
    frame: pd.DataFrame,
) -> tuple[str | None, _ResolvedContext | None]:
    """Re-resolve against current data; return (stale_reason, context)."""
    if record.schema_version != BENCHMARK_CONTRACT_VERSION:
        return "schema_version_unsupported", None
    if session.archived_at is not None:
        return "dataset_archived", None
    try:
        request = FeatureSelectionBenchmarkRequest.model_validate(record.request_json)
        context = _resolve_context(request, frame, stored_target=session.target_column)
    except BenchmarkError as exc:
        # A dataset that no longer resolves under current policy/budgets
        # cannot prove the stored results still describe it.
        return f"context_no_longer_valid:{exc.code}", None
    except (TypeError, ValueError):
        return "request_context_invalid", None
    if (
        context.dataset_fingerprint.algorithm != record.dataset_fingerprint_algorithm
        or context.dataset_fingerprint.sha256 != record.dataset_fingerprint_sha256
    ):
        return "dataset_fingerprint_changed", None
    if context.config_fingerprint != record.config_fingerprint:
        return "config_or_policy_changed", None
    if context.benchmark_fingerprint != record.benchmark_fingerprint:
        return "benchmark_fingerprint_changed", None
    return None, context


def adopt_candidate(
    db: DBSession,
    *,
    benchmark_id: str,
    candidate_id: str,
    owner_id: str,
    dataset_loader: Callable[[DBSession, str], pd.DataFrame],
) -> BenchmarkAdoptionResponse:
    """Convert a completed candidate into a pending P2 recommendation.

    Nothing is executed or approved here: the recommendation still needs
    the explicit P2 approval flow, and it carries the benchmark id and
    fingerprints in its decision inputs for audit.
    """
    record = _owned_benchmark(db, benchmark_id, owner_id, for_update=True)
    if record is None:
        db.rollback()
        raise BenchmarkError(
            "benchmark_not_found", "Benchmark not found.", status_code=404
        )
    try:
        parsed_candidate = str(UUID(candidate_id))
    except (ValueError, TypeError, AttributeError):
        db.rollback()
        raise BenchmarkError(
            "candidate_not_found", "Benchmark candidate not found.", status_code=404
        ) from None
    candidate = db.scalars(
        select(FeatureSelectionBenchmarkCandidate)
        .where(
            FeatureSelectionBenchmarkCandidate.id == parsed_candidate,
            FeatureSelectionBenchmarkCandidate.benchmark_id == record.id,
            FeatureSelectionBenchmarkCandidate.user_id == owner_id,
        )
        .with_for_update()
    ).first()
    if candidate is None:
        db.rollback()
        raise BenchmarkError(
            "candidate_not_found", "Benchmark candidate not found.", status_code=404
        )
    if record.status not in FINISHED_STATUSES:
        db.rollback()
        raise BenchmarkError(
            "benchmark_not_adoptable",
            f"A {record.status} benchmark has no adoptable candidates; only "
            "completed or partially successful benchmarks can be adopted.",
        )
    if candidate.method == "baseline" or candidate.configuration_json is None:
        db.rollback()
        raise BenchmarkError(
            "baseline_not_adoptable",
            "The baseline candidate means no feature selection; there is no "
            "selector configuration to approve. Train without a selector, "
            "or adopt a selector candidate.",
            status_code=422,
        )
    if candidate.status != "completed":
        db.rollback()
        raise BenchmarkError(
            "candidate_not_adoptable",
            f"A {candidate.status} candidate cannot be adopted; only "
            "completed candidates can.",
        )
    session = db.scalars(
        select(Session)
        .where(Session.id == record.session_id, Session.user_id == owner_id)
        .with_for_update()
    ).first()
    if session is None:
        db.rollback()
        raise BenchmarkError(
            "benchmark_not_found", "Benchmark not found.", status_code=404
        )
    try:
        frame = dataset_loader(db, str(session.id))
    except Exception:
        failure, _context = "dataset_unavailable", None
    else:
        failure, _context = _freshness_failure(record, session=session, frame=frame)
    if failure is not None:
        _mark_stale(db, record, reason=failure)
        raise BenchmarkError(
            "benchmark_stale",
            "The dataset or benchmark policy changed since this benchmark "
            "ran, so its candidates can no longer be adopted. Run a new "
            "benchmark.",
        )

    if candidate.recommendation_id:
        existing = get_recommendation(
            db,
            recommendation_id=str(candidate.recommendation_id),
            owner_id=owner_id,
        )
        if existing is not None and existing.lifecycle_status in {
            "pending",
            "approved",
            "reserved",
            "consumed",
        }:
            db.rollback()
            return BenchmarkAdoptionResponse(
                benchmark_id=str(record.id),
                candidate_id=str(candidate.id),
                benchmark_fingerprint=record.benchmark_fingerprint,
                recommendation=existing,
            )

    config = record.config_json or {}
    options = ExecutionOptions.model_validate(
        {
            "target_column": record.target_column,
            "task_type": record.task_type,
            "preprocessing": config.get("preprocessing") or None,
            "model_selection": [record.model_name],
            "cv_folds": record.cv_folds,
            "cv_scoring": record.cv_scoring,
        }
    )
    recommendation_request = FeatureSelectionRecommendationRequest.model_validate(
        {
            "session_id": str(record.session_id),
            "selection_request": {
                "mode": "manual",
                "config": candidate.configuration_json,
            },
            "options": options.model_dump(mode="json", exclude_none=True),
        }
    )
    attempt = int(candidate.adoption_attempts or 0) + 1
    provenance = {
        "source": "feature_selection_benchmark",
        "benchmark_id": str(record.id),
        "candidate_id": str(candidate.id),
        "benchmark_fingerprint": record.benchmark_fingerprint,
        "config_fingerprint": record.config_fingerprint,
        "dataset_fingerprint_sha256": record.dataset_fingerprint_sha256,
        "method": candidate.method,
        "rank": candidate.rank,
        "is_best": bool(candidate.is_best),
        "primary_metric": record.cv_scoring,
        "primary_metric_mean": candidate.primary_metric_mean,
        "primary_metric_std": candidate.primary_metric_std,
        "selected_feature_count_mean": candidate.selected_feature_count_mean,
        "mean_pairwise_jaccard": (candidate.stability_json or {}).get(
            "mean_pairwise_jaccard"
        ),
        "runtime_seconds": candidate.runtime_seconds,
        "evaluation_model_name": record.model_name,
        "ranking_conditional_on_model": True,
    }
    try:
        recommendation = create_persisted_recommendation(
            db,
            owner_id=owner_id,
            request=recommendation_request,
            frame=frame,
            stored_target=session.target_column,
            idempotency_key=(
                f"benchmark:{record.id}:candidate:{candidate.id}:attempt:{attempt}"
            ),
            provenance=provenance,
        )
    except (RecommendationGenerationError, RecommendationLifecycleError) as exc:
        db.rollback()
        raise BenchmarkError(
            "adoption_failed", str(exc), status_code=422
        ) from None
    # Link the candidate to its recommendation; the composite FK proves
    # same owner/session, and the unique index prevents double adoption.
    candidate = db.get(FeatureSelectionBenchmarkCandidate, candidate.id)
    candidate.recommendation_id = recommendation.recommendation_id
    candidate.adoption_attempts = attempt
    candidate.adopted_at = _now()
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        candidate = db.get(FeatureSelectionBenchmarkCandidate, parsed_candidate)
        if candidate is not None and candidate.recommendation_id:
            existing = get_recommendation(
                db,
                recommendation_id=str(candidate.recommendation_id),
                owner_id=owner_id,
            )
            if existing is not None:
                return BenchmarkAdoptionResponse(
                    benchmark_id=str(record.id),
                    candidate_id=str(candidate.id),
                    benchmark_fingerprint=record.benchmark_fingerprint,
                    recommendation=existing,
                )
        raise
    return BenchmarkAdoptionResponse(
        benchmark_id=str(record.id),
        candidate_id=str(candidate.id),
        benchmark_fingerprint=record.benchmark_fingerprint,
        recommendation=recommendation,
    )


class _Heartbeat:
    """Renew the DB lease from a thread during long single folds."""

    def __init__(
        self,
        session_factory: Callable[[], DBSession] | None,
        benchmark_id: str,
        attempt_id: str,
        interval_seconds: float,
    ):
        self.session_factory = session_factory
        self.benchmark_id = benchmark_id
        self.attempt_id = attempt_id
        self.interval = max(0.05, float(interval_seconds))
        self.lost = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.session_factory is None:
            return
        self._thread = threading.Thread(
            target=self._loop, name=f"benchmark-lease-{self.benchmark_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            db = self.session_factory()
            try:
                result = db.execute(
                    update(FeatureSelectionBenchmark)
                    .where(
                        FeatureSelectionBenchmark.id == self.benchmark_id,
                        FeatureSelectionBenchmark.lease_attempt_id == self.attempt_id,
                        FeatureSelectionBenchmark.status.in_(
                            ("running", "cancelling")
                        ),
                    )
                    .values(heartbeat_at=_now())
                    .execution_options(synchronize_session=False)
                )
                db.commit()
                if result.rowcount != 1:
                    self.lost.set()
                    return
            except Exception:
                db.rollback()
                logger.warning(
                    "Benchmark heartbeat failed (benchmark_id=%s)",
                    self.benchmark_id,
                )
            finally:
                db.close()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 3.0)


def _claim(
    db: DBSession, benchmark_id: str, attempt_id: str, *, lease_seconds: float
) -> FeatureSelectionBenchmark | None:
    """Claim a queued benchmark or reclaim one with a stale heartbeat."""
    now = _now()
    stale_before = now - timedelta(seconds=float(lease_seconds))
    result = db.execute(
        update(FeatureSelectionBenchmark)
        .where(
            FeatureSelectionBenchmark.id == benchmark_id,
            FeatureSelectionBenchmark.status == "queued",
        )
        .values(
            status="running",
            lease_attempt_id=attempt_id,
            heartbeat_at=now,
            started_at=now,
            current_step="validating",
            attempt_count=FeatureSelectionBenchmark.attempt_count + 1,
        )
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        result = db.execute(
            update(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.id == benchmark_id,
                FeatureSelectionBenchmark.status.in_(("running", "cancelling")),
                # A missing heartbeat on a running row means the worker
                # died before its first renewal; reclaim it as stale.
                (FeatureSelectionBenchmark.heartbeat_at.is_(None))
                | (FeatureSelectionBenchmark.heartbeat_at < stale_before),
            )
            .values(
                lease_attempt_id=attempt_id,
                heartbeat_at=now,
                current_step="recovering",
                attempt_count=FeatureSelectionBenchmark.attempt_count + 1,
            )
            .execution_options(synchronize_session=False)
        )
    db.commit()
    if result.rowcount != 1:
        return None
    return db.get(FeatureSelectionBenchmark, benchmark_id)


def execute_benchmark(
    db: DBSession,
    benchmark_id: str,
    *,
    dataset_loader: Callable[[DBSession, str], pd.DataFrame],
    session_factory: Callable[[], DBSession] | None = None,
    lease_seconds: float | None = None,
    heartbeat_seconds: float | None = None,
) -> dict[str, Any]:
    """Execute one benchmark under its DB lease; safe to redeliver.

    Returns a small status dict. Structural problems (missing benchmark,
    unavailable dataset, stale context) are recorded on the row instead
    of raised, so Celery does not retry work that cannot succeed.
    """
    try:
        parsed = str(UUID(benchmark_id))
    except (ValueError, TypeError, AttributeError):
        return {"status": "not_found", "benchmark_id": benchmark_id}
    attempt_id = uuid4().hex
    lease_window = float(
        settings.RUN_WORKER_LEASE_SECONDS if lease_seconds is None else lease_seconds
    )
    record = _claim(db, parsed, attempt_id, lease_seconds=lease_window)
    if record is None:
        existing = db.get(FeatureSelectionBenchmark, parsed)
        if existing is None:
            return {"status": "not_found", "benchmark_id": parsed}
        status = (
            "already_running"
            if existing.status in ACTIVE_STATUSES
            else existing.status
        )
        return {"status": status, "benchmark_id": parsed}

    heartbeat = _Heartbeat(
        session_factory,
        parsed,
        attempt_id,
        float(
            settings.RUN_WORKER_HEARTBEAT_SECONDS
            if heartbeat_seconds is None
            else heartbeat_seconds
        ),
    )
    heartbeat.start()

    def touch_lease(current_step: str | None = None) -> None:
        values: dict[str, Any] = {"heartbeat_at": _now()}
        if current_step is not None:
            values["current_step"] = current_step
        result = db.execute(
            update(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.id == parsed,
                FeatureSelectionBenchmark.lease_attempt_id == attempt_id,
                FeatureSelectionBenchmark.status.in_(("running", "cancelling")),
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        if result.rowcount != 1:
            db.rollback()
            raise BenchmarkLeaseLost("The benchmark execution lease was lost.")
        db.commit()

    def finalize(values: dict[str, Any]) -> str:
        result = db.execute(
            update(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.id == parsed,
                FeatureSelectionBenchmark.lease_attempt_id == attempt_id,
                FeatureSelectionBenchmark.status.in_(("running", "cancelling")),
            )
            .values(lease_attempt_id=None, **values)
            .execution_options(synchronize_session=False)
        )
        db.commit()
        if result.rowcount != 1:
            existing = db.get(FeatureSelectionBenchmark, parsed)
            return existing.status if existing is not None else "not_found"
        return str(values["status"])

    try:
        db.refresh(record)
        if record.status == "cancelling" or record.cancel_requested_at is not None:
            raise BenchmarkCancelled(
                "Benchmark stopped at a safe cancellation checkpoint."
            )
        session = db.get(Session, record.session_id)
        if session is None or str(session.user_id) != str(record.user_id):
            status = finalize(
                {
                    "status": "failed",
                    "finished_at": _now(),
                    "current_step": "failed",
                    "error_code": "session_ownership_invalid",
                    "error_message": "The benchmark session ownership is invalid.",
                }
            )
            return {"status": status, "benchmark_id": parsed}
        try:
            frame = dataset_loader(db, str(session.id))
        except Exception as exc:
            logger.warning(
                "Benchmark dataset could not be loaded (benchmark_id=%s "
                "error_type=%s)",
                parsed,
                type(exc).__name__,
            )
            status = finalize(
                {
                    "status": "failed",
                    "finished_at": _now(),
                    "current_step": "failed",
                    "error_code": "dataset_unavailable",
                    "error_message": "The saved dataset is unavailable.",
                }
            )
            return {"status": status, "benchmark_id": parsed}

        failure, context = _freshness_failure(record, session=session, frame=frame)
        if failure is not None or context is None:
            _mark_stale(
                db, record, reason=failure or "context_unavailable",
                lease_attempt_id=attempt_id,
            )
            return {"status": "stale", "benchmark_id": parsed}

        candidates = list(
            db.scalars(
                select(FeatureSelectionBenchmarkCandidate)
                .where(
                    FeatureSelectionBenchmarkCandidate.benchmark_id == parsed
                )
                .order_by(FeatureSelectionBenchmarkCandidate.position)
            )
        )
        by_position = {candidate.position: candidate for candidate in candidates}
        skip_positions: set[int] = set()
        completed_units = 0
        for candidate in candidates:
            if candidate.status in _CANDIDATE_TERMINAL:
                skip_positions.add(candidate.position)
                completed_units += int(
                    db.scalar(
                        select(func.count())
                        .select_from(FeatureSelectionBenchmarkFoldResult)
                        .where(
                            FeatureSelectionBenchmarkFoldResult.candidate_id
                            == candidate.id
                        )
                    )
                    or 0
                )
            else:
                # Interrupted candidate: clear partial folds and re-run it
                # from scratch so retry never duplicates fold results.
                db.execute(
                    delete(FeatureSelectionBenchmarkFoldResult).where(
                        FeatureSelectionBenchmarkFoldResult.candidate_id
                        == candidate.id
                    )
                )
                candidate.status = "queued"
                candidate.started_at = None
                candidate.finished_at = None
                candidate.error_code = None
                candidate.error_message = None
        total_units = len(candidates) * context.cv_folds
        db.execute(
            update(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.id == parsed,
                FeatureSelectionBenchmark.lease_attempt_id == attempt_id,
            )
            .values(
                total_units=total_units,
                completed_units=min(completed_units, total_units),
                progress_percent=(
                    int(100 * completed_units / total_units) if total_units else 0
                ),
                current_step="benchmarking",
                heartbeat_at=_now(),
            )
            .execution_options(synchronize_session=False)
        )
        db.commit()
        units_done = [completed_units]

        n_classes = (
            int(context.y_train.nunique())
            if context.configuration.task_type == "classification"
            else 2
        )
        model_candidates = get_candidate_models(
            context.configuration.task_type,
            n_samples=len(context.X_train),
            n_classes=n_classes,
            n_cv_folds=context.cv_folds,
            requested_models=[context.model_name],
        )
        model = model_candidates[0][1]

        def cancel_check() -> bool:
            if heartbeat.lost.is_set():
                return True
            current = db.scalar(
                select(FeatureSelectionBenchmark.status).where(
                    FeatureSelectionBenchmark.id == parsed
                )
            )
            db.rollback()  # end the read transaction; writes re-check lease
            return current in {"cancelling", "cancelled"}

        def on_candidate_start(spec: BenchmarkCandidateSpec) -> None:
            touch_lease(current_step=f"candidate:{spec.method}")
            candidate = by_position[spec.position]
            db.execute(
                update(FeatureSelectionBenchmarkCandidate)
                .where(FeatureSelectionBenchmarkCandidate.id == candidate.id)
                .values(status="running", started_at=_now())
                .execution_options(synchronize_session=False)
            )
            db.commit()

        def on_fold_outcome(
            spec: BenchmarkCandidateSpec, fold: BenchmarkFoldOutcome
        ) -> None:
            touch_lease()
            candidate = by_position[spec.position]
            db.execute(
                delete(FeatureSelectionBenchmarkFoldResult).where(
                    FeatureSelectionBenchmarkFoldResult.candidate_id == candidate.id,
                    FeatureSelectionBenchmarkFoldResult.fold_index == fold.fold_index,
                )
            )
            db.add(
                FeatureSelectionBenchmarkFoldResult(
                    id=str(uuid4()),
                    candidate_id=candidate.id,
                    benchmark_id=parsed,
                    fold_index=fold.fold_index,
                    fold_signature=fold.fold_signature,
                    status=fold.status,
                    train_row_count=fold.train_row_count,
                    validation_row_count=fold.validation_row_count,
                    metrics_json=fold.metrics,
                    selected_features_json=fold.selected_features,
                    selected_feature_count=fold.selected_feature_count,
                    runtime_seconds=fold.runtime_seconds,
                    error_code=fold.error_code,
                    error_message=fold.error_message,
                )
            )
            units_done[0] = min(units_done[0] + 1, total_units)
            db.execute(
                update(FeatureSelectionBenchmark)
                .where(
                    FeatureSelectionBenchmark.id == parsed,
                    FeatureSelectionBenchmark.lease_attempt_id == attempt_id,
                )
                .values(
                    completed_units=units_done[0],
                    progress_percent=(
                        int(100 * units_done[0] / total_units)
                        if total_units
                        else 0
                    ),
                    heartbeat_at=_now(),
                )
                .execution_options(synchronize_session=False)
            )
            db.commit()

        def on_candidate_outcome(outcome: BenchmarkCandidateOutcome) -> None:
            touch_lease()
            candidate = by_position[outcome.position]
            db.execute(
                update(FeatureSelectionBenchmarkCandidate)
                .where(FeatureSelectionBenchmarkCandidate.id == candidate.id)
                .values(
                    status=outcome.status,
                    metrics_json=outcome.metrics,
                    primary_metric_mean=outcome.primary_metric_mean,
                    primary_metric_std=outcome.primary_metric_std,
                    selected_feature_count_mean=outcome.selected_feature_count_mean,
                    selected_feature_count_min=outcome.selected_feature_count_min,
                    selected_feature_count_max=outcome.selected_feature_count_max,
                    stability_json=outcome.stability,
                    runtime_seconds=outcome.runtime_seconds,
                    error_code=outcome.error_code,
                    error_message=outcome.error_message,
                    finished_at=_now(),
                )
                .execution_options(synchronize_session=False)
            )
            db.commit()

        runtime_budget = int(
            (record.config_json or {}).get("resource_limits", {}).get(
                "max_runtime_seconds", settings.FS_BENCHMARK_MAX_RUNTIME_SECONDS
            )
        )
        run_benchmark(
            X_train=context.X_train,
            y_train=context.y_train,
            preprocessor=context.prepared.preprocessor,
            model=model,
            task_type=context.configuration.task_type,
            cv_folds=context.cv_folds,
            cv_scoring=context.cv_scoring,
            random_state=int(record.random_state),
            candidates=context.candidates,
            cancel_check=cancel_check,
            lease_check=lambda: not heartbeat.lost.is_set(),
            deadline_monotonic=time.monotonic() + runtime_budget,
            skip_positions=skip_positions,
            on_candidate_start=on_candidate_start,
            on_fold_outcome=on_fold_outcome,
            on_candidate_outcome=on_candidate_outcome,
            split_strategy=context.split_strategy,
            groups=context.split_groups,
        )

        # Rank across stored (skipped) and fresh outcomes together.
        db.expire_all()
        stored = list(
            db.scalars(
                select(FeatureSelectionBenchmarkCandidate)
                .where(FeatureSelectionBenchmarkCandidate.benchmark_id == parsed)
                .order_by(FeatureSelectionBenchmarkCandidate.position)
            )
        )
        outcomes = [
            BenchmarkCandidateOutcome(
                position=candidate.position,
                method=candidate.method,
                status=candidate.status,
                primary_metric_mean=candidate.primary_metric_mean,
                primary_metric_std=candidate.primary_metric_std,
                selected_feature_count_mean=candidate.selected_feature_count_mean,
                runtime_seconds=candidate.runtime_seconds,
            )
            for candidate in stored
        ]
        rank_candidates(outcomes, primary_metric=context.cv_scoring)
        touch_lease(current_step="ranking")
        for candidate, outcome in zip(stored, outcomes, strict=False):
            db.execute(
                update(FeatureSelectionBenchmarkCandidate)
                .where(FeatureSelectionBenchmarkCandidate.id == candidate.id)
                .values(rank=outcome.rank, is_best=outcome.is_best)
                .execution_options(synchronize_session=False)
            )
        db.commit()

        db.refresh(record)
        if record.status == "cancelling" or record.cancel_requested_at is not None:
            raise BenchmarkCancelled(
                "Benchmark stopped at a safe cancellation checkpoint."
            )
        completed = sum(1 for item in stored if item.status == "completed")
        failed = sum(1 for item in stored if item.status == "failed")
        if completed and not failed:
            final_status, error_code, error_message = "completed", None, None
        elif completed:
            final_status = "partial_success"
            error_code = "some_candidates_failed"
            error_message = (
                f"{failed} candidate(s) failed in isolation; completed "
                "candidates remain comparable."
            )
        else:
            final_status = "failed"
            error_code = "all_candidates_failed"
            error_message = "Every benchmark candidate failed; see candidate errors."
        status = finalize(
            {
                "status": final_status,
                "finished_at": _now(),
                "current_step": final_status,
                "progress_percent": 100,
                "completed_units": total_units,
                "error_code": error_code,
                "error_message": error_message,
            }
        )
        return {"status": status, "benchmark_id": parsed}
    except BenchmarkCancelled:
        now = _now()
        # Fence candidate writes with the lease: if another attempt took
        # over, it owns candidate state now.
        lease_result = db.execute(
            update(FeatureSelectionBenchmark)
            .where(
                FeatureSelectionBenchmark.id == parsed,
                FeatureSelectionBenchmark.lease_attempt_id == attempt_id,
                FeatureSelectionBenchmark.status.in_(("running", "cancelling")),
            )
            .values(heartbeat_at=now)
            .execution_options(synchronize_session=False)
        )
        if lease_result.rowcount != 1:
            db.rollback()
            return {"status": "lease_lost", "benchmark_id": parsed}
        db.execute(
            update(FeatureSelectionBenchmarkCandidate)
            .where(
                FeatureSelectionBenchmarkCandidate.benchmark_id == parsed,
                FeatureSelectionBenchmarkCandidate.status.in_(
                    ("queued", "running")
                ),
            )
            .values(status="cancelled", finished_at=now)
            .execution_options(synchronize_session=False)
        )
        db.commit()
        status = finalize(
            {
                "status": "cancelled",
                "cancelled_at": now,
                "finished_at": now,
                "current_step": "cancelled",
            }
        )
        return {"status": status, "benchmark_id": parsed}
    except BenchmarkLeaseLost:
        db.rollback()
        return {"status": "lease_lost", "benchmark_id": parsed}
    except Exception as exc:
        db.rollback()
        logger.exception("Benchmark execution failed (benchmark_id=%s)", parsed)
        try:
            status = finalize(
                {
                    "status": "failed",
                    "finished_at": _now(),
                    "current_step": "failed",
                    "error_code": "benchmark_execution_failed",
                    "error_message": (
                        "The benchmark could not be completed "
                        f"({type(exc).__name__})."
                    ),
                }
            )
        except Exception:
            db.rollback()
            raise
        return {"status": status, "benchmark_id": parsed}
    finally:
        heartbeat.stop()


