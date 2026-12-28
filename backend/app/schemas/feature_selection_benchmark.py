"""Versioned request/response contracts for Feature Selection benchmarks (P3).

A benchmark compares a server-added baseline (no selector) against the
requested selector configurations from the nine existing methods, holding
the model, preprocessing, CV folds, and scoring fixed. Creating a
benchmark never trains a production model and never applies a selector;
adopting a candidate only creates a pending P2 recommendation that still
needs explicit approval.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from app.schemas.execution_configuration import ExecutionOptions
from app.schemas.feature_selection import FeatureSelectionConfig
from app.schemas.feature_selection_recommendation import (
    DatasetFingerprintRead,
    FeatureSelectionRecommendationResponse,
)


BENCHMARK_CONTRACT_VERSION = "melyron.feature_selection.benchmark.v1"

BenchmarkStatus = Literal[
    "queued",
    "running",
    "cancelling",
    "completed",
    "partial_success",
    "failed",
    "cancelled",
    "stale",
]
BenchmarkCandidateStatus = Literal[
    "queued", "running", "completed", "failed", "cancelled"
]
BenchmarkMethod = Literal[
    "baseline",
    "variance_filter",
    "correlation_filter",
    "mutual_information",
    "univariate_test",
    "chi2",
    "extra_trees",
    "l1_model",
    "rfe",
    "sfs",
]


class FeatureSelectionBenchmarkRequest(BaseModel):
    """Benchmark input: one dataset context plus selector configurations.

    ``options`` carries the shared training context (target, task,
    preprocessing, at most one model, CV folds/scoring). A selector in
    ``options.feature_selection`` is rejected: the compared configurations
    belong in ``candidates`` so every candidate is explicit and stored.
    The baseline candidate is always added by the server.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: StrictStr = Field(min_length=1, max_length=128)
    candidates: list[FeatureSelectionConfig] = Field(min_length=1, max_length=9)
    options: ExecutionOptions = Field(default_factory=ExecutionOptions)

    @field_validator("session_id")
    @classmethod
    def session_id_must_be_uuid(cls, value: str) -> str:
        try:
            return str(UUID(value))
        except (ValueError, TypeError, AttributeError):
            raise ValueError("session_id must be a valid UUID") from None

    @model_validator(mode="after")
    def reject_ambiguous_context(self):
        if self.options.feature_selection is not None:
            raise ValueError(
                "Put compared configurations in candidates; "
                "options.feature_selection is reserved for the training contract."
            )
        if self.options.feature_selection_opt_out:
            raise ValueError(
                "feature_selection_opt_out cannot be combined with a benchmark; "
                "the baseline candidate already represents no selection."
            )
        if self.options.tuning_enabled or self.options.tuning_trials is not None:
            raise ValueError(
                "Benchmarks compare selectors with one fixed model; "
                "hyperparameter tuning is not part of the comparison."
            )
        if self.options.model_selection is not None and len(self.options.model_selection) != 1:
            raise ValueError(
                "A benchmark holds the model fixed: choose exactly one model "
                "in options.model_selection, or omit it for the default model."
            )
        return self


class BenchmarkMetricSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float = Field(ge=0)
    fold_values: list[float]
    # CR8: fold aggregation is validation-size weighted.
    aggregation: str = "validation_size_weighted"


class BenchmarkFoldResultRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fold_index: int = Field(ge=1)
    fold_signature: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["completed", "failed", "cancelled"]
    train_row_count: int = Field(ge=0)
    validation_row_count: int = Field(ge=0)
    metrics: dict[str, float] | None = None
    selected_features: list[StrictStr] = Field(default_factory=list)
    selected_feature_count: int = Field(ge=0)
    selected_features_truncated: int = Field(default=0, ge=0)
    runtime_seconds: float | None = Field(default=None, ge=0)
    error_code: StrictStr | None = None
    error_message: StrictStr | None = None


class BenchmarkStabilityRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_pairwise_jaccard: float = Field(ge=0, le=1)
    fold_count: int = Field(ge=0)
    # Feature name -> fraction of completed folds that selected it.
    selection_frequency: dict[str, float] = Field(default_factory=dict)
    selection_frequency_truncated: int = Field(default=0, ge=0)


class BenchmarkCandidateRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: StrictStr
    position: int = Field(ge=0)
    method: BenchmarkMethod
    configuration: FeatureSelectionConfig | None = None
    configuration_fingerprint: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    status: BenchmarkCandidateStatus
    metrics: dict[str, BenchmarkMetricSummary] | None = None
    primary_metric_mean: float | None = None
    primary_metric_std: float | None = Field(default=None, ge=0)
    rank: int | None = Field(default=None, ge=1)
    is_best: bool = False
    selected_feature_count_mean: float | None = Field(default=None, ge=0)
    selected_feature_count_min: int | None = Field(default=None, ge=0)
    selected_feature_count_max: int | None = Field(default=None, ge=0)
    stability: BenchmarkStabilityRead | None = None
    runtime_seconds: float | None = Field(default=None, ge=0)
    error_code: StrictStr | None = None
    error_message: StrictStr | None = None
    fold_results: list[BenchmarkFoldResultRead] = Field(default_factory=list)
    # Adoption link into the P2 lifecycle, when converted. The training
    # run is read from the recommendation once it is reserved/consumed.
    recommendation_id: StrictStr | None = None
    recommendation_status: StrictStr | None = None
    recommendation_training_run_id: StrictStr | None = None
    adopted_at: datetime | None = None


class FeatureSelectionBenchmarkResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["melyron.feature_selection.benchmark.v1"] = (
        BENCHMARK_CONTRACT_VERSION
    )
    benchmark_id: StrictStr
    session_id: StrictStr
    status: BenchmarkStatus
    target_column: StrictStr
    task_type: Literal["classification", "regression"]
    model_name: StrictStr
    cv_folds: int = Field(ge=2, le=5)
    cv_scoring: StrictStr
    random_state: int
    # The holdout is reserved before benchmarking and never read by the
    # engine; these fields declare that policy on every response.
    holdout_policy: Literal["reserved_not_used_for_selection"] = (
        "reserved_not_used_for_selection"
    )
    holdout_row_count: int = Field(ge=0)
    holdout_rows_used_for_selection: Literal[0] = 0
    training_row_count: int = Field(ge=0)
    feature_column_count: int = Field(ge=0)
    estimated_transformed_width: int | None = Field(default=None, ge=0)
    dataset_fingerprint: DatasetFingerprintRead
    config_fingerprint: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    benchmark_fingerprint: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    config: dict[str, Any]
    progress_percent: int = Field(ge=0, le=100)
    current_step: StrictStr | None = None
    total_units: int = Field(ge=0)
    completed_units: int = Field(ge=0)
    attempt_count: int = Field(ge=0)
    heartbeat_at: datetime | None = None
    error_code: StrictStr | None = None
    error_message: StrictStr | None = None
    stale_reason: StrictStr | None = None
    # True only for a finished, non-stale benchmark; the final adoption
    # check re-verifies the dataset fingerprint at conversion time.
    adoption_eligible: bool = False
    best_candidate_id: StrictStr | None = None
    candidates: list[BenchmarkCandidateRead] = Field(default_factory=list)
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    cancel_requested_at: datetime | None = None
    cancelled_at: datetime | None = None
    stale_at: datetime | None = None


class FeatureSelectionBenchmarkListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    benchmarks: list[FeatureSelectionBenchmarkResponse] = Field(default_factory=list)


class BenchmarkAdoptionResponse(BaseModel):
    """Result of converting a candidate into a pending P2 recommendation."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: StrictStr
    candidate_id: StrictStr
    benchmark_fingerprint: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    recommendation: FeatureSelectionRecommendationResponse
