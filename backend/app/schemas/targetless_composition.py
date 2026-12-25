"""Contracts for an explicitly selected DR and clustering composition.

This module describes configuration and state only. It does not execute stages.
"""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr,
    model_validator,
)

from app.schemas.execution_configuration import (
    TargetlessFeatureSelectionConfig,
    TargetlessPreprocessingConfig,
    TargetlessResourceLimits,
)

StageName = Literal["dimensionality_reduction", "clustering"]
StageStatus = Literal["pending", "running", "completed", "failed", "cancelled", "skipped"]
CompositionStatus = Literal["pending", "running", "completed", "failed", "cancelled"]
RowScope = Literal["full_source", "loaded_sample", "provided_frame"]
Scalar = StrictStr | StrictInt | StrictFloat | StrictBool | None
Parameters = Annotated[dict[StrictStr, Scalar], Field(max_length=64)]
Identifier = Annotated[StrictStr, Field(min_length=1, max_length=200)]


class CompositionContract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class ReductionStageConfiguration(CompositionContract):
    stage: Literal["dimensionality_reduction"]
    estimator_id: Identifier
    estimator_parameters: Parameters = Field(default_factory=dict)
    output_component_count: StrictInt = Field(ge=1, le=10_000)
    required_operation: Literal["fit_transform"] = "fit_transform"


class ClusteringEvaluationConfiguration(CompositionContract):
    # The existing evaluator also caps this at its memory-derived limit.
    max_metric_rows: StrictInt = Field(default=2_000, ge=2, le=2_000)


class ClusteringStageConfiguration(CompositionContract):
    stage: Literal["clustering"]
    estimator_id: Identifier
    estimator_parameters: Parameters = Field(default_factory=dict)
    evaluation: ClusteringEvaluationConfiguration = Field(default_factory=ClusteringEvaluationConfiguration)


class TargetlessCompositionConfiguration(CompositionContract):
    """Canonical ordered contract. Shared preparation runs once before stage one."""

    operation_kind: Literal["targetless_composition"]
    schema_version: Literal[1] = 1
    session_id: Identifier
    feature_columns: tuple[Annotated[StrictStr, Field(min_length=1, max_length=512)], ...] = Field(
        min_length=1, max_length=10_000
    )
    preprocessing: TargetlessPreprocessingConfig | None = None
    feature_selection: TargetlessFeatureSelectionConfig | None = None
    # Server-recorded leakage guard (P6): stored session target excluded
    # from feature_columns before the shared preparation stage.
    excluded_session_target_column: Identifier | None = None
    resource_limits: TargetlessResourceLimits
    stages: tuple[ReductionStageConfiguration, ClusteringStageConfiguration]

    @model_validator(mode="after")
    def validate_contract(self):
        from app.services.targetless_composition_validation import validate_composition_configuration

        if any(not name.strip() for name in self.feature_columns):
            raise ValueError("feature_columns must contain non-empty names.")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("feature_columns must be unique.")
        if (
            self.excluded_session_target_column is not None
            and self.excluded_session_target_column in self.feature_columns
        ):
            raise ValueError(
                "The stored session target column cannot be selected as a "
                "targetless training feature."
            )
        validate_composition_configuration(self)
        return self


class RowAlignmentProvenance(CompositionContract):
    """Fingerprint uses source_row_mapping_sha256 over the ordered mapping.

    The mapping stays in result storage. Scope describes what its identifiers mean.
    """

    scope: RowScope
    id_kind: Identifier
    row_count: StrictInt = Field(ge=0)
    mapping_sha256: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class MatrixDimensions(CompositionContract):
    rows: StrictInt = Field(ge=0)
    columns: StrictInt = Field(ge=1)


class StageArtifactReferences(CompositionContract):
    model_artifact_id: Identifier | None = None
    result_artifact_id: Identifier | None = None


class CompositionStageProvenance(CompositionContract):
    stage: StageName
    estimator_id: Identifier
    approved_parameters: Parameters
    status: StageStatus = "pending"
    input_dimensions: MatrixDimensions | None = None
    output_dimensions: MatrixDimensions | None = None
    artifacts: StageArtifactReferences = Field(default_factory=StageArtifactReferences)
    started_at: datetime | None = None
    ended_at: datetime | None = None

    @model_validator(mode="after")
    def validate_stage(self):
        from app.core import model_catalog

        try:
            spec = model_catalog.get_estimator_spec(self.estimator_id, task_type=self.stage)
            if spec.id != self.estimator_id:
                raise ValueError("Use a stable catalog estimator ID.")
            model_catalog.validate_estimator_parameters(spec, self.approved_parameters)
        except ValueError as exc:
            raise ValueError(f"{self.stage} provenance: {exc}") from exc
        for value in (self.started_at, self.ended_at):
            if value is not None and value.utcoffset() is None:
                raise ValueError("Stage timestamps must include a timezone.")
        if self.started_at and self.ended_at and self.ended_at < self.started_at:
            raise ValueError("Stage end must follow its start.")
        if self.status == "pending" and (self.started_at or self.ended_at):
            raise ValueError("Pending stages cannot have execution timestamps.")
        if self.status == "running" and self.ended_at:
            raise ValueError("Running stages cannot have an end timestamp.")
        return self


_VALID_STATES = {
    ("pending", "pending"): "pending",
    ("running", "pending"): "running",
    ("completed", "pending"): "running",
    ("completed", "running"): "running",
    ("completed", "completed"): "completed",
    ("failed", "skipped"): "failed",
    ("cancelled", "skipped"): "cancelled",
    ("completed", "failed"): "failed",
    ("completed", "cancelled"): "cancelled",
}


class CompositionProvenance(CompositionContract):
    operation_kind: Literal["targetless_composition"] = "targetless_composition"
    schema_version: Literal[1] = 1
    session_id: Identifier
    run_id: Identifier
    status: CompositionStatus = "pending"
    stages: tuple[CompositionStageProvenance, CompositionStageProvenance]
    row_alignment: RowAlignmentProvenance | None = None
    capabilities: CompositionCapabilityRequirements | None = None
    resources: CompositionResourceProvenance | None = None
    component_schema: ComponentSchemaProvenance | None = None
    # Bounded fitted feature-selection tracking (P6), recorded after the
    # shared preparation stage; None for runs recorded before P6.
    feature_selection: dict[str, object] | None = None

    @classmethod
    def from_configuration(cls, configuration: TargetlessCompositionConfiguration, run_id: str):
        from app.services.targetless_composition_validation import (
            composition_capability_requirements,
            composition_stage_parameters,
        )

        parameters = composition_stage_parameters(configuration)
        return cls(
            session_id=configuration.session_id,
            run_id=run_id,
            capabilities=composition_capability_requirements(configuration),
            stages=tuple(
                CompositionStageProvenance(stage=stage.stage, estimator_id=stage.estimator_id,
                                           approved_parameters=params)
                for stage, params in zip(configuration.stages, parameters, strict=True)
            ),
        )

    @model_validator(mode="after")
    def validate_stage_state(self):
        if tuple(stage.stage for stage in self.stages) != ("dimensionality_reduction", "clustering"):
            raise ValueError("Composition stages must be ordered dimensionality_reduction, clustering.")
        pair = tuple(stage.status for stage in self.stages)
        if _VALID_STATES.get(pair) != self.status:
            raise ValueError(f"Invalid composition status {self.status} for stages {pair}.")
        dr, clustering = self.stages
        if dr.output_dimensions and clustering.input_dimensions and dr.output_dimensions != clustering.input_dimensions:
            raise ValueError("Clustering input dimensions must match DR output dimensions.")
        if self.row_alignment:
            for stage in self.stages:
                for shape in (stage.input_dimensions, stage.output_dimensions):
                    if shape and shape.rows != self.row_alignment.row_count:
                        raise ValueError("Stage row counts must match the shared row alignment.")
        return self

    def transition(self, stage: StageName, status: StageStatus, at: datetime) -> CompositionProvenance:
        """Return a validated state snapshot. Terminal states cannot be restarted."""
        if stage not in ("dimensionality_reduction", "clustering"):
            raise ValueError("Unknown composition stage.")
        if self.status in {"completed", "failed", "cancelled"}:
            raise ValueError("A terminal composition cannot transition.")
        index = 0 if stage == "dimensionality_reduction" else 1
        stages = list(self.stages)
        current = stages[index].status
        allowed = {"pending": {"running", "cancelled"}, "running": {"completed", "failed", "cancelled"}}
        if status not in allowed.get(current, set()):
            raise ValueError(f"Invalid {stage} transition from {current} to {status}.")
        if index == 1 and stages[0].status != "completed":
            raise ValueError("Clustering requires successfully completed dimensionality reduction.")
        updates = {"status": status, "started_at" if status == "running" else "ended_at": at}
        stages[index] = CompositionStageProvenance.model_validate({**stages[index].model_dump(), **updates})
        if index == 0 and status in {"failed", "cancelled"}:
            stages[1] = CompositionStageProvenance.model_validate({**stages[1].model_dump(), "status": "skipped"})
        pair = tuple(item.status for item in stages)
        return CompositionProvenance.model_validate({**self.model_dump(), "stages": stages, "status": _VALID_STATES[pair]})


class CompositionCapabilityRequirements(CompositionContract):
    """Runtime facts must be verified by a future loader before inference is offered."""

    dr_transform_declared: bool
    clustering_predict_declared: bool
    preprocessing_available: bool = False
    artifacts_compatible: bool = False
    resources_permit_request: bool = False

    @property
    def new_row_assignment_available(self) -> bool:
        return all((self.dr_transform_declared, self.clustering_predict_declared,
                    self.preprocessing_available, self.artifacts_compatible, self.resources_permit_request))


class CompositionResourceProvenance(CompositionContract):
    """Optional bounded estimates. Actual allocation accounting belongs to execution."""

    prepared_dimensions: MatrixDimensions | None = None
    dr_output_dimensions: MatrixDimensions | None = None
    dr_workspace_estimate_bytes: StrictInt | None = Field(default=None, ge=0)
    clustering_workspace_estimate_bytes: StrictInt | None = Field(default=None, ge=0)
    evaluation_sample_limit: StrictInt | None = Field(default=None, ge=2, le=2_000)
    output_estimate_bytes: StrictInt | None = Field(default=None, ge=0)
    mapping_estimate_bytes: StrictInt | None = Field(default=None, ge=0)
    peak_estimate_bytes: StrictInt | None = Field(default=None, ge=0)
    preparation_peak_bytes: StrictInt | None = Field(default=None, ge=0)
    dr_peak_bytes: StrictInt | None = Field(default=None, ge=0)
    clustering_peak_bytes: StrictInt | None = Field(default=None, ge=0)
    persistence_peak_bytes: StrictInt | None = Field(default=None, ge=0)


class ComponentSchemaProvenance(CompositionContract):
    component_count: StrictInt = Field(ge=1)
    names_preview: tuple[Annotated[StrictStr, Field(max_length=200)], ...] = Field(max_length=50)
    names_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")


CompositionProvenance.model_rebuild()
