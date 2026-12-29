"""Typed execution options shared by public requests and Core execution."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from app.schemas.feature_selection import FeatureSelectionConfig
from app.schemas.preprocessing import PreprocessingConfig
from app.schemas.reports import ReportMode


TaskType = Literal["classification", "regression"]
TaskTypeSource = Literal["explicit", "inferred"]
ModelCandidate = StrictStr
CVScoring = Literal[
    "Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy",
    "R2", "RMSE", "MAE",
]


class TargetlessPreprocessingConfig(PreprocessingConfig):
    """Targetless-only preprocessing declaration for explicit nonnegative scaling."""

    nonnegative_transform: Literal["minmax"] | None = None

    @model_validator(mode="after")
    def validate_nonnegative_transform(self):
        if self.nonnegative_transform == "minmax" and self.scaling in {"standard", "none"}:
            raise ValueError(
                "nonnegative_transform='minmax' cannot be combined with standard or no scaling."
            )
        return self


def _is_json_value(value: object) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_value(item)
            for key, item in value.items()
        )
    return False


class ExecutionOptions(BaseModel):
    """Current user-selectable options that influence deterministic training."""

    model_config = ConfigDict(extra="forbid")

    target_column: str | None = Field(default=None, min_length=1)
    task_type: TaskType | None = None
    feature_selection: FeatureSelectionConfig | None = None
    # Explicit user opt-out of the Simple-mode automatic selector. It is the
    # one option Simple mode accepts, because it only ever removes work.
    feature_selection_opt_out: bool | None = None
    preprocessing: PreprocessingConfig | None = None
    model_selection: list[ModelCandidate] | None = Field(default=None, min_length=1)
    cv_folds: int | None = Field(default=None, ge=2, le=5)
    cv_scoring: CVScoring | None = None
    tuning_enabled: bool | None = None
    tuning_trials: int | None = Field(default=None, ge=1, le=10)
    # Explicit leakage-safe splitting (group/time design). Absent fields
    # preserve the historical random/stratified holdout exactly.
    split_strategy: Literal["random", "group", "time"] | None = None
    group_column: str | None = Field(default=None, min_length=1)
    time_column: str | None = Field(default=None, min_length=1)
    # ML-21: optional per-run tabular seed.  Absent = deployment
    # RANDOM_STATE; the effective value is recorded in provenance.
    random_state: int | None = Field(default=None, ge=0, le=2**31 - 1)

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
        if self.feature_selection_opt_out and self.feature_selection is not None:
            raise ValueError(
                "feature_selection_opt_out cannot be combined with a manual "
                "feature_selection configuration."
            )
        if self.tuning_trials is not None and self.tuning_enabled is False:
            raise ValueError("tuning_trials cannot be set when tuning_enabled is false.")
        from app.core.split_strategy import normalize_split_options

        strategy, _ = normalize_split_options(
            self.split_strategy, self.group_column, self.time_column
        )
        if strategy != "random" and self.task_type is None:
            raise ValueError(
                "split_strategy 'group'/'time' requires an explicit task_type "
                "so the task-inference probe cannot leak across the split."
            )
        split_column = self.group_column or self.time_column
        if split_column is not None and split_column == self.target_column:
            raise ValueError("The split column cannot be the target column.")
        if self.task_type == "classification":
            incompatible_metrics = {"R2", "RMSE", "MAE"}
        elif self.task_type == "regression":
            incompatible_metrics = {
                "Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy",
            }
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


TargetlessTaskType = Literal[
    "clustering",
    "anomaly_detection",
    "dimensionality_reduction",
]


class TargetlessResourceLimits(BaseModel):
    """Server-derived limits captured with a future targetless run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_rows: int = Field(gt=0, le=1_000_000)
    max_features: int = Field(gt=0, le=10_000)
    max_memory_mb: int = Field(gt=0, le=16_384)
    max_execution_seconds: int = Field(gt=0, le=7_200)


class TargetlessFeatureSelectionConfig(BaseModel):
    """Label-free feature selection supported by targetless preparation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    method: Literal["variance_filter", "correlation_filter"]
    threshold: float | None = Field(default=None, ge=0, le=1_000_000_000_000)
    top_k: int | None = Field(default=None, ge=1, le=300)
    min_features: int = Field(default=1, ge=1, le=300)

    @model_validator(mode="after")
    def validate_method_parameters(self):
        if self.method == "variance_filter":
            if self.threshold is None:
                object.__setattr__(self, "threshold", 0.0)
        elif self.threshold is None:
            object.__setattr__(self, "threshold", 0.95)
        elif self.threshold > 1:
            raise ValueError("correlation_filter threshold must be between 0 and 1.")
        if self.top_k is not None and self.min_features > self.top_k:
            raise ValueError("min_features cannot exceed top_k.")
        return self


class TargetlessExecutionOptions(BaseModel):
    """Explicit targetless request controls; resource limits are server-owned."""

    model_config = ConfigDict(extra="forbid")

    operation_kind: Literal["targetless"]
    task_type: TargetlessTaskType
    estimator_id: StrictStr = Field(min_length=1)
    # None means all eligible columns. The canonical configuration always
    # stores the resolved, ordered list rather than this shorthand.
    feature_columns: list[StrictStr] | Literal["all"] | None = Field(
        default=None, min_length=1
    )
    evaluation_target_column: StrictStr | None = Field(default=None, min_length=1)
    evaluation_anomaly_label_value: StrictStr | StrictInt | StrictFloat | StrictBool | None = None
    estimator_parameters: dict[StrictStr, object] = Field(default_factory=dict)
    preprocessing: TargetlessPreprocessingConfig | None = None
    feature_selection: TargetlessFeatureSelectionConfig | None = None

    @field_validator("feature_columns")
    @classmethod
    def validate_requested_features(
        cls,
        value: list[str] | Literal["all"] | None,
    ) -> list[str] | Literal["all"] | None:
        if value is None or value == "all":
            return None
        if any(not column.strip() for column in value):
            raise ValueError("feature_columns must contain non-empty column names.")
        if len(value) != len(set(value)):
            raise ValueError("feature_columns must be unique.")
        return value

    @field_validator("estimator_parameters")
    @classmethod
    def validate_json_parameters(cls, value: dict[str, object]) -> dict[str, object]:
        if not _is_json_value(value):
            raise ValueError("estimator_parameters must contain finite JSON values.") from None
        return value

    @model_validator(mode="after")
    def exclude_evaluation_target(self):
        if (
            self.evaluation_target_column is not None
            and self.feature_columns is not None
            and self.evaluation_target_column in self.feature_columns
        ):
            raise ValueError(
                "evaluation_target_column cannot also be selected as a training feature."
            )
        if (
            self.evaluation_anomaly_label_value is not None
            and self.evaluation_target_column is None
        ):
            raise ValueError(
                "evaluation_anomaly_label_value requires evaluation_target_column."
            )
        if (
            self.evaluation_anomaly_label_value is not None
            and self.task_type != "anomaly_detection"
        ):
            raise ValueError(
                "evaluation_anomaly_label_value is only supported for anomaly_detection."
            )
        if (
            isinstance(self.evaluation_anomaly_label_value, str)
            and len(self.evaluation_anomaly_label_value) > 200
        ):
            raise ValueError("evaluation_anomaly_label_value cannot exceed 200 characters.")
        if isinstance(self.evaluation_anomaly_label_value, float) and not math.isfinite(
            self.evaluation_anomaly_label_value
        ):
            raise ValueError("evaluation_anomaly_label_value must be a finite JSON scalar.")
        return self


class TargetlessExecutionConfiguration(BaseModel):
    """Canonical targetless configuration after dataset and catalog validation."""

    model_config = ConfigDict(extra="forbid")

    operation_kind: Literal["targetless"]
    session_id: StrictStr = Field(min_length=1)
    task_type: TargetlessTaskType
    estimator_id: StrictStr = Field(min_length=1)
    feature_columns: list[StrictStr] = Field(min_length=1)
    evaluation_target_column: StrictStr | None = Field(default=None, min_length=1)
    evaluation_anomaly_label_value: StrictStr | StrictInt | StrictFloat | StrictBool | None = None
    estimator_parameters: dict[StrictStr, object] = Field(default_factory=dict)
    preprocessing: TargetlessPreprocessingConfig | None = None
    feature_selection: TargetlessFeatureSelectionConfig | None = None
    # Server-recorded leakage guard (P6): the session's stored supervised
    # target column that was automatically excluded from feature_columns.
    # Clients cannot set this; it is only produced by canonical validation.
    excluded_session_target_column: StrictStr | None = Field(
        default=None, min_length=1
    )
    resource_limits: TargetlessResourceLimits

    @field_validator("feature_columns")
    @classmethod
    def validate_resolved_features(cls, value: list[str]) -> list[str]:
        if any(not column.strip() for column in value):
            raise ValueError("feature_columns must contain non-empty column names.")
        if len(value) != len(set(value)):
            raise ValueError("feature_columns must be unique.")
        return value

    @field_validator("estimator_parameters")
    @classmethod
    def validate_json_parameters(cls, value: dict[str, object]) -> dict[str, object]:
        if not _is_json_value(value):
            raise ValueError("estimator_parameters must contain finite JSON values.") from None
        return value

    @model_validator(mode="after")
    def exclude_evaluation_target(self):
        if (
            self.evaluation_target_column is not None
            and self.evaluation_target_column in self.feature_columns
        ):
            raise ValueError(
                "evaluation_target_column cannot also be selected as a training feature."
            )
        if (
            self.excluded_session_target_column is not None
            and self.excluded_session_target_column in self.feature_columns
        ):
            raise ValueError(
                "The stored session target column cannot be selected as a "
                "targetless training feature."
            )
        if (
            self.evaluation_anomaly_label_value is not None
            and self.evaluation_target_column is None
        ):
            raise ValueError(
                "evaluation_anomaly_label_value requires evaluation_target_column."
            )
        if (
            self.evaluation_anomaly_label_value is not None
            and self.task_type != "anomaly_detection"
        ):
            raise ValueError(
                "evaluation_anomaly_label_value is only supported for anomaly_detection."
            )
        if (
            isinstance(self.evaluation_anomaly_label_value, str)
            and len(self.evaluation_anomaly_label_value) > 200
        ):
            raise ValueError("evaluation_anomaly_label_value cannot exceed 200 characters.")
        if isinstance(self.evaluation_anomaly_label_value, float) and not math.isfinite(
            self.evaluation_anomaly_label_value
        ):
            raise ValueError("evaluation_anomaly_label_value must be a finite JSON scalar.")
        return self


class DimensionalityReductionExecutionSummaryRead(BaseModel):
    """Bounded DR run metadata; component values and row IDs are not stored here."""

    model_config = ConfigDict(extra="forbid")

    fitted_row_count: int = Field(ge=0)
    raw_selected_feature_count: int = Field(ge=1)
    prepared_feature_count: int = Field(ge=1)
    output_component_count: int = Field(ge=1)
    input_shape: list[int] = Field(min_length=2, max_length=2)
    output_shape: list[int] = Field(min_length=2, max_length=2)
    output_dtype: StrictStr
    output_feature_name_count: int = Field(ge=1)
    output_feature_names_preview: list[StrictStr] = Field(max_length=50)
    source_row_scope: Literal["full_source", "loaded_sample", "provided_frame"]
    source_row_id_kind: StrictStr
    source_row_mapping_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    execution_duration_seconds: float = Field(ge=0)
    estimator_statistics: dict[str, object] = Field(default_factory=dict)
    resource_estimates: dict[str, int] = Field(default_factory=dict)


class TargetlessExecutionResultRead(BaseModel):
    """Bounded public targetless summary with task-specific artifact contracts."""

    model_config = ConfigDict(extra="forbid")

    operation_kind: Literal["targetless"]
    task_type: TargetlessTaskType
    estimator_id: StrictStr
    estimator_name: StrictStr
    input_row_count: int = Field(ge=0)
    processed_row_count: int = Field(ge=0)
    input_feature_count: int = Field(ge=0)
    output_feature_count: int = Field(ge=0)
    output_scope: Literal["fitted_rows", "new_rows"] | None = None
    supported_operations: list[StrictStr] = Field(default_factory=list, max_length=10)
    executed_operations: list[StrictStr] = Field(default_factory=list, max_length=10)
    warnings: list[StrictStr] = Field(default_factory=list, max_length=100)
    output_summary: dict[str, object] = Field(default_factory=dict)
    clustering_summary: dict[str, object] | None = None
    anomaly_summary: dict[str, object] | None = None
    dimensionality_reduction_summary: DimensionalityReductionExecutionSummaryRead | None = None
    effective_parameters: dict[str, object] = Field(default_factory=dict)
    resource_usage: dict[str, int | float] = Field(default_factory=dict)
    execution_metadata: dict[str, object] = Field(default_factory=dict)
    artifact_id: StrictStr | None = None
    model_artifact_id: StrictStr | None = None
    result_artifact_id: StrictStr | None = None

    @model_validator(mode="after")
    def validate_task_result_boundary(self):
        if self.task_type == "dimensionality_reduction":
            if self.dimensionality_reduction_summary is None:
                raise ValueError("Dimensionality Reduction results require their typed summary.")
            if (
                self.artifact_id is None
                or self.model_artifact_id is None
                or self.result_artifact_id is None
                or self.artifact_id != self.model_artifact_id
            ):
                raise ValueError("Dimensionality Reduction results require matching fitted-model and result artifact references.")
            if self.clustering_summary is not None or self.anomaly_summary is not None:
                raise ValueError("Dimensionality Reduction results cannot contain clustering or anomaly summaries.")
        elif self.dimensionality_reduction_summary is not None or self.artifact_id is None:
            raise ValueError("Non-DR targetless results require their existing artifact contract.")
        return self


CanonicalExecutionConfiguration = ExecutionConfiguration | TargetlessExecutionConfiguration


class LegacyAnalysisOptions(BaseModel):
    """Legacy worker's existing target and report-mode arguments."""

    model_config = ConfigDict(extra="forbid")

    target_column: str | None = Field(default=None, min_length=1)
    report_mode: ReportMode = "standard"
