"""Public capability contract for currently implemented estimators."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelCatalogParameterRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value_type: Literal[
        "integer",
        "number",
        "boolean",
        "string",
        "number_or_auto",
        "number_or_mode",
        "integer_or_fraction",
        "integer_fraction_or_auto",
    ]
    minimum: float | None
    maximum: float | None
    allowed_values: list[str | int | float | bool]
    allow_none: bool


class DimensionalityReductionCapabilitiesRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supports_fit_transform: bool
    supports_transform: bool
    supports_inverse_transform: bool
    inverse_transform_requires: list[str]
    supports_partial_fit: bool
    supports_explained_variance: bool
    explained_variance_attributes: list[str]
    explained_variance_semantics: str | None
    supports_reconstruction_error: bool
    reconstruction_error_attribute: str | None
    component_metadata_type: Literal[
        "feature_loadings",
        "right_singular_vectors",
        "kernel_sample_eigenvectors",
        "nonnegative_basis",
        "ica_mixing_and_unmixing",
    ]
    component_metadata_attributes: list[str]
    supports_random_state: bool
    sparse_input_restrictions: list[str]
    resource_profile: Literal[
        "feature_factorization",
        "incremental_dense_batches",
        "sparse_low_rank_factorization",
        "kernel_matrix_quadratic",
        "nonnegative_factor_matrices",
        "dense_whitening",
    ]
    resource_notes: list[str]
    output_representation: Literal["dense"]
    output_size_estimate: Literal["rows_times_components"]


class ModelCatalogEntryRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str
    description: str
    task_type: Literal[
        "classification",
        "regression",
        "clustering",
        "anomaly_detection",
        "dimensionality_reduction",
        "image_classification",
    ]
    family: str
    legacy_name: str
    aliases: list[str]
    requires_scaling: bool
    supports_sparse_input: bool
    supports_dense_input: bool
    supports_missing_values: bool
    requires_nonnegative_input: bool
    requires_target: bool
    supported_methods: list[str]
    training_operations: list[str]
    inference_operations: list[str]
    new_row_operations: list[str]
    fitted_dataset_outputs: list[str]
    output_semantics: dict[str, str]
    raw_score_methods: list[str]
    raw_score_direction: str | None
    raw_score_directions: dict[str, str]
    output_label_semantics: dict[str, int]
    threshold_semantics: str | None
    threshold_source_attribute: str | None
    capability_mode_parameter: str | None
    mode_capabilities: dict[str, dict[str, object]]
    new_row_inference: bool
    supports_probability: bool
    supports_multiclass: bool
    resource_class: Literal["low", "medium", "high"]
    resource_units: int
    max_training_iterations: int | None
    is_fast: bool
    max_training_rows: int | None
    max_dense_features: int | None
    max_estimator_jobs: int | None = None
    tuning_parameters: list[str]
    optional_dependency: str | None
    default_parameters: dict[str, str | int | float | bool | None]
    parameter_schemas: list[ModelCatalogParameterRead]
    dimensionality_reduction: DimensionalityReductionCapabilitiesRead | None = None
