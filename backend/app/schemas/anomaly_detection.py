"""Typed targetless anomaly result and scoring API contracts."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


AnomalyScoreMethod = Literal["score_samples", "decision_function"]


class AnomalyScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1, max_length=1000)
    score_method: AnomalyScoreMethod = "score_samples"


class AnomalyResultRowRead(BaseModel):
    row_index: int = Field(ge=0)
    source_row_id: Any
    model_label: Literal[-1, 1]
    normalized_label: Literal["inlier", "anomaly"]
    raw_score: float
    raw_score_method: str
    raw_score_direction: str
    anomaly_score: float
    threshold_classification: Literal["inlier", "anomaly"] | None = None


class AnomalyResultsPageRead(BaseModel):
    operation: Literal["anomaly_results"] = "anomaly_results"
    output_scope: Literal["fitted_rows"]
    source_row_scope: str
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=200)
    total: int = Field(ge=0)
    label_filter: Literal["all", "inlier", "anomaly"] = "all"
    order: Literal["source_order", "most_anomalous"] = "source_order"
    raw_score_method: str
    raw_score_direction: str
    normalized_score_direction: Literal["higher_is_more_anomalous"] = "higher_is_more_anomalous"
    threshold: dict[str, Any]
    items: list[AnomalyResultRowRead]


class AnomalyScoredRowRead(BaseModel):
    row_index: int = Field(ge=0)
    model_label: Literal[-1, 1]
    normalized_label: Literal["inlier", "anomaly"]
    raw_score: float
    raw_score_method: AnomalyScoreMethod
    raw_score_direction: str
    anomaly_score: float


class AnomalyScoreResponse(BaseModel):
    operation: Literal["anomaly_score"] = "anomaly_score"
    estimator_id: str
    result_scope: Literal["new_rows"] = "new_rows"
    normalized_score_direction: Literal["higher_is_more_anomalous"] = "higher_is_more_anomalous"
    threshold: dict[str, Any]
    records: list[AnomalyScoredRowRead]


class AnomalyVisualizationPointRead(BaseModel):
    row_index: int = Field(ge=0)
    source_row_id: Any
    normalized_label: Literal["inlier", "anomaly"]
    anomaly_score: float
    x_value: float | None = None
    y_value: float | None = None


class AnomalyScoreBinRead(BaseModel):
    start: float
    end: float
    count: int = Field(ge=0)


class AnomalyVisualizationResponse(BaseModel):
    session_id: str
    run_id: str
    estimator_id: str
    row_count: int = Field(ge=0)
    sample_count: int = Field(ge=0)
    sampled: bool
    source_row_scope: str
    features: list[str] = Field(default_factory=list)
    x: str | None = None
    y: str | None = None
    fitted_row_outputs_available: bool
    model_score_method: str | None = None
    model_score_direction: str | None = None
    normalized_score_direction: Literal["higher_is_more_anomalous"] = "higher_is_more_anomalous"
    threshold: dict[str, Any] = Field(default_factory=dict)
    distribution: dict[str, int] = Field(default_factory=dict)
    anomaly_percentage: float | None = None
    score_quantiles: dict[str, float] = Field(default_factory=dict)
    score_histogram: list[AnomalyScoreBinRead] = Field(default_factory=list)
    top_anomalies: list[AnomalyVisualizationPointRead] = Field(default_factory=list)
    data: list[AnomalyVisualizationPointRead] = Field(default_factory=list)
    external_evaluation: dict[str, Any] | None = None
    limitations: list[str] = Field(default_factory=list)
