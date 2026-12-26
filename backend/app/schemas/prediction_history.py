from __future__ import annotations

import math
import uuid
from datetime import datetime
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


HistoryScalar = Union[str, int, float, bool]
HistoryOperationType = Literal["single", "comparison", "batch"]
HistoryOperationStatus = Literal["success", "partial", "failed"]
HistoryModelStatus = Literal["success", "failed", "cancelled"]
HistoryErrorCode = Literal[
    "invalid_input",
    "invalid_result",
    "model_unavailable",
    "prediction_failed",
    "batch_rows_failed",
]


class PredictionHistoryResultInput(BaseModel):
    """Allowlist of prediction outputs; this schema intentionally has no input fields."""

    model_config = ConfigDict(extra="forbid")

    prediction: HistoryScalar
    class_labels: list[HistoryScalar] | None = Field(default=None, max_length=1000)
    probabilities: list[float] | None = Field(default=None, max_length=1000)

    @field_validator("prediction")
    @classmethod
    def bound_prediction_text(cls, value: HistoryScalar) -> HistoryScalar:
        if isinstance(value, str) and len(value) > 4096:
            raise ValueError("Prediction text is too large to retain in history.")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Prediction results must be finite.")
        return value

    @field_validator("class_labels")
    @classmethod
    def bound_class_label_text(cls, values: list[HistoryScalar] | None) -> list[HistoryScalar] | None:
        if values is not None and any(isinstance(value, str) and len(value) > 512 for value in values):
            raise ValueError("Class labels are too large to retain in history.")
        return values

    @model_validator(mode="after")
    def validate_probability_mapping(self) -> "PredictionHistoryResultInput":
        if self.probabilities is None:
            if self.class_labels is not None:
                raise ValueError("Class labels require a probability vector.")
            return self
        if (
            self.class_labels is None
            or len(self.class_labels) != len(self.probabilities)
            or not self.probabilities
            or any(not math.isfinite(value) or value < 0 or value > 1 for value in self.probabilities)
            or abs(sum(self.probabilities) - 1) > 1e-3
        ):
            raise ValueError("Prediction probabilities must map to valid class labels.")
        label_identities = [(type(value).__name__, value) for value in self.class_labels]
        if len(set(label_identities)) != len(label_identities):
            raise ValueError("Prediction class labels must be unique.")
        return self


class PredictionHistoryBatchSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_rows: int = Field(ge=1, le=10_000)
    successful_rows: int = Field(ge=0, le=10_000)
    failed_rows: int = Field(ge=0, le=10_000)

    @model_validator(mode="after")
    def counts_match(self) -> "PredictionHistoryBatchSummary":
        if self.successful_rows + self.failed_rows != self.total_rows:
            raise ValueError("Batch summary counts must add up to total rows.")
        return self


class PredictionHistoryModelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version_id: str = Field(min_length=36, max_length=36)
    status: HistoryModelStatus
    duration_ms: int | None = Field(default=None, ge=0, le=3_600_000)
    result: PredictionHistoryResultInput | None = None
    error_code: HistoryErrorCode | None = None

    @field_validator("model_version_id")
    @classmethod
    def normalize_model_version_id(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("model_version_id must be a UUID") from exc


class PredictionHistoryCreate(BaseModel):
    """Client submits only result metadata; raw feature inputs and files are rejected."""

    model_config = ConfigDict(extra="forbid")

    operation_type: HistoryOperationType
    status: HistoryOperationStatus
    duration_ms: int | None = Field(default=None, ge=0, le=3_600_000)
    models: list[PredictionHistoryModelInput] = Field(min_length=1, max_length=20)
    batch_summary: PredictionHistoryBatchSummary | None = None

    @model_validator(mode="after")
    def validate_operation_shape(self) -> "PredictionHistoryCreate":
        model_ids = [item.model_version_id for item in self.models]
        if len(set(model_ids)) != len(model_ids):
            raise ValueError("A model version may appear only once per operation.")
        if self.operation_type == "single":
            if len(self.models) != 1 or self.batch_summary is not None:
                raise ValueError("Single prediction history must contain one model result.")
            expected_status = "success" if self.models[0].status == "success" else "failed"
            if self.models[0].status == "cancelled" or self.status != expected_status:
                raise ValueError("Single prediction status must match its model result.")
        elif self.operation_type == "comparison":
            if len(self.models) < 2 or self.batch_summary is not None:
                raise ValueError("Comparison history must contain at least two model results.")
            if all(item.status == "cancelled" for item in self.models):
                raise ValueError("Cancelled comparisons without a result are not retained.")
            expected_status = (
                "success"
                if all(item.status == "success" for item in self.models)
                else "failed"
                if all(item.status == "failed" for item in self.models)
                else "partial"
            )
            if self.status != expected_status:
                raise ValueError("Comparison status must match its model outcomes.")
        else:
            if len(self.models) != 1 or self.batch_summary is None:
                raise ValueError("Batch history requires one model and a summary.")

        for model in self.models:
            if model.status == "success" and self.operation_type != "batch" and model.result is None:
                raise ValueError("Successful predictions require a result.")
            if model.status == "failed" and model.error_code is None:
                raise ValueError("Failed predictions require a safe error code.")
            if model.status != "success" and model.result is not None:
                raise ValueError("Only successful predictions may include a result.")
            if model.status != "failed" and model.error_code is not None:
                raise ValueError("Only failed predictions may include an error code.")

        if self.operation_type == "batch" and self.batch_summary is not None:
            expected_status: HistoryOperationStatus
            if self.batch_summary.failed_rows == 0:
                expected_status = "success"
            elif self.batch_summary.successful_rows == 0:
                expected_status = "failed"
            else:
                expected_status = "partial"
            expected_model_status: HistoryModelStatus = (
                "success" if self.batch_summary.successful_rows else "failed"
            )
            if self.status != expected_status or self.models[0].status != expected_model_status:
                raise ValueError("Batch history status must match its row summary.")
            if expected_model_status == "failed" and self.models[0].error_code is None:
                raise ValueError("A failed batch requires a safe error code.")
        return self


class PredictionHistoryModelSummary(BaseModel):
    model_version_id: str
    model_name: str
    model_version: int
    status: HistoryModelStatus


class PredictionHistoryModelRead(PredictionHistoryModelSummary):
    duration_ms: int | None = None
    result: PredictionHistoryResultInput | None = None
    error_code: HistoryErrorCode | None = None


class PredictionHistoryItem(BaseModel):
    id: str
    # History rows are submitted by the client after a prediction;
    # they are not server-verified audit records (CR2-16).
    source: Literal["client_reported"] = "client_reported"
    operation_type: HistoryOperationType
    status: HistoryOperationStatus
    created_at: datetime
    duration_ms: int | None = None
    batch_summary: PredictionHistoryBatchSummary | None = None
    models: list[PredictionHistoryModelSummary]


class PredictionHistoryDetail(PredictionHistoryItem):
    models: list[PredictionHistoryModelRead]


class PredictionHistoryPage(BaseModel):
    items: list[PredictionHistoryItem]
    page: int
    page_size: int
    total: int
    total_pages: int
    has_next: bool
    has_previous: bool


class PredictionHistoryModelFilterItem(BaseModel):
    model_version_id: str
    model_name: str
    model_version: int


class PredictionHistoryModelFilterPage(BaseModel):
    items: list[PredictionHistoryModelFilterItem]
    page: int
    page_size: int
    total: int
    total_pages: int
    has_next: bool
    has_previous: bool
