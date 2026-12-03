"""
Pydantic schemas for chat.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.feature_selection import FeatureSelectionConfig
from app.schemas.preprocessing import PreprocessingConfig
from app.schemas.reports import ReportMode


class AnalysisOptions(BaseModel):
    """Validated, structured controls for an Advanced Mode analysis."""

    model_config = ConfigDict(extra="forbid")

    target_column: str | None = Field(default=None, min_length=1)
    task_type: Literal["classification", "regression"] | None = None
    feature_selection: FeatureSelectionConfig | None = None
    preprocessing: PreprocessingConfig | None = None
    model_selection: list[Literal[
        "LogisticRegression",
        "LinearRegression",
        "Ridge",
        "DecisionTree",
        "RandomForest",
        "HistGradientBoosting",
        "GradientBoosting",
    ]] | None = Field(default=None, min_length=1, max_length=5)
    cv_folds: int | None = Field(default=None, ge=2, le=5)
    cv_scoring: Literal[
        "Accuracy", "F1_Weighted", "F1_Macro", "R2", "RMSE", "MAE"
    ] | None = None
    tuning_enabled: bool | None = None
    tuning_trials: int | None = Field(default=None, ge=1, le=10)

    @model_validator(mode="after")
    def validate_tuning_controls(self):
        if self.tuning_trials is not None and self.tuning_enabled is False:
            raise ValueError("tuning_trials cannot be set when tuning_enabled is false.")
        if self.task_type == "classification":
            incompatible_models = {"LinearRegression", "Ridge"}
            incompatible_metrics = {"R2", "RMSE", "MAE"}
        elif self.task_type == "regression":
            incompatible_models = {"LogisticRegression"}
            incompatible_metrics = {"Accuracy", "F1_Weighted", "F1_Macro"}
        else:
            incompatible_models = set()
            incompatible_metrics = set()
        if self.model_selection:
            invalid_models = incompatible_models.intersection(self.model_selection)
            if invalid_models:
                raise ValueError(
                    "Model candidate(s) incompatible with "
                    f"{self.task_type}: {', '.join(sorted(invalid_models))}."
                )
        if self.cv_scoring in incompatible_metrics:
            raise ValueError(
                f"cv_scoring '{self.cv_scoring}' is not compatible with {self.task_type}."
            )
        return self


class ChatRequest(BaseModel):
    """User sends a message to the agent."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=20_000)
    mode: Literal["simple", "advanced"] = "simple"
    analysis_options: AnalysisOptions | None = None
    report_mode: ReportMode | None = None

    @field_validator("message")
    @classmethod
    def message_must_contain_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank.")
        return value.strip()

    @field_validator("analysis_options")
    @classmethod
    def options_require_advanced_mode(cls, value, info):
        if value is not None and info.data.get("mode", "simple") != "advanced":
            raise ValueError("analysis_options are available only in advanced mode.")
        return value


class ToolCallRecord(BaseModel):
    """One tool invocation performed during an agent turn."""
    name: str
    arguments: dict[str, Any] = {}
    result: Optional[dict[str, Any]] = None


class ChatResponse(BaseModel):
    """Agent's reply for one turn."""
    session_id: str
    content: str
    iterations: int
    tool_calls: list[ToolCallRecord] = []


class MessageRead(BaseModel):
    """One persisted chat message."""
    id: str
    role: str
    content: str
    tool_calls: Optional[dict[str, Any]] = None
    tool_results: Optional[dict[str, Any]] = None
    created_at: datetime

    model_config = {"from_attributes": True}
