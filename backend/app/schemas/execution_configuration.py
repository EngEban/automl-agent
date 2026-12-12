"""Typed execution options shared by public requests and Core execution."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from app.schemas.feature_selection import FeatureSelectionConfig
from app.schemas.preprocessing import PreprocessingConfig
from app.schemas.reports import ReportMode


TaskType = Literal["classification", "regression"]
TaskTypeSource = Literal["explicit", "inferred"]
ModelCandidate = Literal[
    "LogisticRegression",
    "LinearRegression",
    "Ridge",
    "DecisionTree",
    "RandomForest",
    "HistGradientBoosting",
    "GradientBoosting",
]
CVScoring = Literal["Accuracy", "F1_Weighted", "F1_Macro", "R2", "RMSE", "MAE"]


class ExecutionOptions(BaseModel):
    """Current user-selectable options that influence deterministic training."""

    model_config = ConfigDict(extra="forbid")

    target_column: str | None = Field(default=None, min_length=1)
    task_type: TaskType | None = None
    feature_selection: FeatureSelectionConfig | None = None
    preprocessing: PreprocessingConfig | None = None
    model_selection: list[ModelCandidate] | None = Field(
        default=None, min_length=1, max_length=5
    )
    cv_folds: int | None = Field(default=None, ge=2, le=5)
    cv_scoring: CVScoring | None = None
    tuning_enabled: bool | None = None
    tuning_trials: int | None = Field(default=None, ge=1, le=10)

    @model_validator(mode="after")
    def validate_training_options(self):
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


class EffectiveTrainingSettings(BaseModel):
    """Dataset-resolved values the current Core trainer will use."""

    model_config = ConfigDict(extra="forbid")

    model_candidates: list[ModelCandidate] = Field(min_length=1, max_length=5)
    cv_folds: int = Field(ge=2, le=5)
    cv_scoring: CVScoring
    tuning_enabled: bool
    tuning_trials: int | None = Field(default=None, ge=1, le=10)
    test_size: float = Field(gt=0, lt=1)
    random_state: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_resolved_tuning(self):
        if self.tuning_enabled and self.tuning_trials is None:
            raise ValueError("Resolved tuning requires an effective trial count.")
        if not self.tuning_enabled and self.tuning_trials is not None:
            raise ValueError("Resolved tuning trials must be empty when tuning is disabled.")
        return self


class ExecutionConfiguration(ExecutionOptions):
    """Canonical, dataset-validated input to provider-free Core execution."""

    session_id: StrictStr = Field(min_length=1)
    target_column: StrictStr = Field(min_length=1)
    task_type: TaskType
    task_type_source: TaskTypeSource
    effective_training: EffectiveTrainingSettings
    report_mode: ReportMode = "standard"


class ExecutionNeedsInput(BaseModel):
    """Explicit non-error outcome when the dataset does not identify a target."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["needs_input"] = "needs_input"
    error: str
    error_type: Literal["TargetSelectionRequired"] = "TargetSelectionRequired"
    target_candidates: list[StrictStr] = Field(default_factory=list)


class LegacyAnalysisOptions(BaseModel):
    """Legacy worker's existing target and report-mode arguments."""

    model_config = ConfigDict(extra="forbid")

    target_column: str | None = Field(default=None, min_length=1)
    report_mode: ReportMode = "standard"
