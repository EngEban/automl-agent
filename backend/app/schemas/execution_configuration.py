"""Typed execution options shared by public requests and Core execution."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationInfo, field_validator, model_validator

from app.schemas.feature_selection import FeatureSelectionConfig
from app.schemas.preprocessing import PreprocessingConfig
from app.schemas.reports import ReportMode


TaskType = Literal["classification", "regression"]
TaskTypeSource = Literal["explicit", "inferred"]
ModelCandidate = StrictStr
CVScoring = Literal["Accuracy", "F1_Weighted", "F1_Macro", "R2", "RMSE", "MAE"]


class ExecutionOptions(BaseModel):
    """Current user-selectable options that influence deterministic training."""

    model_config = ConfigDict(extra="forbid")

    target_column: str | None = Field(default=None, min_length=1)
    task_type: TaskType | None = None
    feature_selection: FeatureSelectionConfig | None = None
    preprocessing: PreprocessingConfig | None = None
    model_selection: list[ModelCandidate] | None = Field(default=None, min_length=1)
    cv_folds: int | None = Field(default=None, ge=2, le=5)
    cv_scoring: CVScoring | None = None
    tuning_enabled: bool | None = None
    tuning_trials: int | None = Field(default=None, ge=1, le=10)

    @field_validator("model_selection")
    @classmethod
    def normalize_model_candidates(
        cls,
        value: list[str] | None,
        info: ValidationInfo,
    ) -> list[str] | None:
        if value is None:
            return None
        from app.core.model_selector import normalize_model_selection

        try:
            task_type = info.data.get("task_type")
            normalized = normalize_model_selection(value, task_type=task_type)
            # Preserve a task-specific stable ID until automatic task inference
            # resolves it; execution validation then checks it against that task.
            return value if task_type is None else normalized
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

    @model_validator(mode="after")
    def validate_training_options(self):
        if self.tuning_trials is not None and self.tuning_enabled is False:
            raise ValueError("tuning_trials cannot be set when tuning_enabled is false.")
        if self.task_type == "classification":
            incompatible_metrics = {"R2", "RMSE", "MAE"}
        elif self.task_type == "regression":
            incompatible_metrics = {"Accuracy", "F1_Weighted", "F1_Macro"}
        else:
            incompatible_metrics = set()
        if self.model_selection and self.task_type is not None:
            from app.core.model_selector import normalize_model_selection

            try:
                normalize_model_selection(self.model_selection, task_type=self.task_type)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        if self.cv_scoring in incompatible_metrics:
            raise ValueError(
                f"cv_scoring '{self.cv_scoring}' is not compatible with {self.task_type}."
            )
        return self


class EffectiveTrainingSettings(BaseModel):
    """Dataset-resolved values the current Core trainer will use."""

    model_config = ConfigDict(extra="forbid")

    model_candidates: list[ModelCandidate] = Field(min_length=1)
    cv_folds: int = Field(ge=2, le=5)
    cv_scoring: CVScoring
    tuning_enabled: bool
    tuning_trials: int | None = Field(default=None, ge=1, le=10)
    test_size: float = Field(gt=0, lt=1)
    random_state: int = Field(ge=0)

    @field_validator("model_candidates")
    @classmethod
    def normalize_resolved_model_candidates(cls, value: list[str]) -> list[str]:
        from app.core.model_selector import normalize_model_selection

        try:
            normalized = normalize_model_selection(value)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        assert normalized is not None
        return normalized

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

    @model_validator(mode="after")
    def validate_effective_model_candidates(self):
        from app.core.model_selector import normalize_model_selection

        try:
            normalize_model_selection(
                self.effective_training.model_candidates,
                task_type=self.task_type,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self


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
