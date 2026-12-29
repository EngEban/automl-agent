from __future__ import annotations
from typing import Any, Literal, Union
from pydantic import BaseModel, ConfigDict, Field

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1, max_length=1_000)


class PredictSingleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record: dict[str, Any]


class LocalPredictionExplanationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record: dict[str, Any]
    prediction: Union[str, float, int, bool]


class PredictResponse(BaseModel):
    predictions: list[Union[str, float, int, bool]]
    probabilities: list[list[float]] | None = None
    class_labels: list[Union[str, float, int, bool]] | None = None
    confidences: list[float] | None = None
    # Low: probabilities are uncalibrated; say so beside the values.
    confidence_note: str | None = None
    model_version_id: str
    model_name: str


class LocalExplanationContribution(BaseModel):
    feature_name: str
    contribution: float
    relative_contribution: float


class LocalPredictionExplanationResponse(BaseModel):
    supported: bool
    reason: Literal[
        "unsupported_artifact",
        "unsupported_model",
        "unsupported_preprocessing",
        "feature_limit",
        "runtime_limit",
        "resource_limit",
        "invalid_output",
        "explanation_failed",
    ] | None = None
    task_type: Literal["classification", "regression"] | None = None
    prediction: Union[str, float, int, bool] | None = None
    score: float | None = None
    baseline_score: float | None = None
    score_type: Literal["class_probability", "regression_value"] | None = None
    contributions: list[LocalExplanationContribution] = Field(default_factory=list)


class BatchCsvPredictionRow(BaseModel):
    row_number: int
    status: Literal["success", "error"]
    prediction: Any | None = None
    probabilities: list[float] | None = None
    error: str | None = None


class BatchCsvPredictionResponse(BaseModel):
    model_version_id: str
    total_rows: int
    successful_rows: int
    failed_rows: int
    input_columns: list[str]
    ignored_columns: list[str]
    class_labels: list[Union[str, float, int, bool]] | None = None
    rows: list[BatchCsvPredictionRow]


# ---------------------------------------------------------------------------
# Image classification Playground (Phase 8).  Uploaded images are decoded
# in memory only: no dataset/session/run is created and no image bytes are
# retained; only bounded result metadata enters prediction history.
# ---------------------------------------------------------------------------


class ImageClassProbability(BaseModel):
    class_name: str
    probability: float = Field(ge=0.0, le=1.0)


class ImagePredictionItem(BaseModel):
    index: int = Field(ge=0)
    filename: str
    status: Literal["success", "error"]
    predicted_class: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_note: str | None = None  # uncalibrated probability
    probabilities: list[ImageClassProbability] = Field(default_factory=list)
    error: str | None = None


class ImagePredictionResponse(BaseModel):
    model_version_id: str
    model_name: str | None = None
    model_version: int
    architecture: str
    class_names: list[str]
    total_images: int = Field(ge=1)
    successful_images: int = Field(ge=0)
    failed_images: int = Field(ge=0)
    predictions: list[ImagePredictionItem]
    # Prediction-history operation id when the bounded result metadata was
    # recorded; None only if history persistence itself failed (the
    # prediction result above is still valid).
    history_id: str | None = None
    duration_ms: int = Field(ge=0)


class ImageModelOption(BaseModel):
    """One selectable image model version for the Playground."""

    model_version_id: str
    model_name: str | None = None
    version: int
    lifecycle_status: str
    architecture: str
    class_names: list[str]
    session_id: str
    dataset_name: str | None = None
    accuracy: float | None = None
    macro_f1: float | None = None
    artifact_available: bool
