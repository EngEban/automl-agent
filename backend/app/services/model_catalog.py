"""Projection from canonical estimator metadata to the public API contract."""
from __future__ import annotations

from app.core.model_catalog import list_estimators, operation_capabilities
from app.config.settings import settings
from app.schemas.model_catalog import ModelCatalogEntryRead


def list_model_catalog(task_type: str | None = None) -> list[ModelCatalogEntryRead]:
    """Return metadata for implemented estimators without constructing them."""
    return [
        ModelCatalogEntryRead(
            id=entry.id,
            display_name=entry.display_name,
            description=entry.description or f"{entry.display_name} estimator for {entry.task_type}.",
            task_type=entry.task_type,
            family=entry.family,
            legacy_name=entry.legacy_name,
            aliases=list(entry.aliases),
            requires_scaling=entry.requires_scaling,
            supports_sparse_input=entry.supports_sparse_input,
            supports_dense_input=entry.supports_dense_input,
            supports_missing_values=entry.supports_missing_values,
            requires_nonnegative_input=entry.requires_nonnegative_input,
            requires_target=entry.requires_target,
            **operation_capabilities(entry),
            raw_score_methods=list(entry.raw_score_methods),
            raw_score_direction=entry.raw_score_direction,
            raw_score_directions=dict(entry.raw_score_directions),
            output_label_semantics=dict(entry.output_label_semantics),
            threshold_semantics=entry.threshold_semantics,
            threshold_source_attribute=entry.threshold_source_attribute,
            capability_mode_parameter=entry.capability_mode_parameter,
            mode_capabilities=(
                {
                    "false": operation_capabilities(
                        entry, {entry.capability_mode_parameter: False}
                    ),
                    "true": operation_capabilities(
                        entry, {entry.capability_mode_parameter: True}
                    ),
                }
                if entry.capability_mode_parameter is not None
                else {}
            ),
            supports_multiclass=entry.supports_multiclass,
            resource_class=entry.resource_class,
            resource_units=entry.resource_units,
            max_training_iterations=entry.max_training_iterations,
            is_fast=entry.is_fast,
            max_training_rows=entry.max_training_rows,
            max_dense_features=entry.max_dense_features,
            max_estimator_jobs=(
                settings.TARGETLESS_MAX_ESTIMATOR_JOBS
                if any(item.name == "n_jobs" for item in entry.parameter_schemas)
                else None
            ),
            tuning_parameters=list(entry.tuning_parameters),
            optional_dependency=entry.optional_dependency,
            default_parameters=dict(entry.default_parameters),
            parameter_schemas=[
                {
                    "name": parameter.name,
                    "value_type": parameter.value_type,
                    "minimum": parameter.minimum,
                    "maximum": parameter.maximum,
                    "allowed_values": list(parameter.allowed_values),
                    "allow_none": parameter.allow_none,
                }
                for parameter in entry.parameter_schemas
            ],
            dimensionality_reduction=(
                {
                    "supports_fit_transform": entry.dimensionality_reduction.supports_fit_transform,
                    "supports_transform": entry.dimensionality_reduction.supports_transform,
                    "supports_inverse_transform": entry.dimensionality_reduction.supports_inverse_transform,
                    "inverse_transform_requires": list(entry.dimensionality_reduction.inverse_transform_requires),
                    "supports_partial_fit": entry.dimensionality_reduction.supports_partial_fit,
                    "supports_explained_variance": entry.dimensionality_reduction.supports_explained_variance,
                    "explained_variance_attributes": list(entry.dimensionality_reduction.explained_variance_attributes),
                    "explained_variance_semantics": entry.dimensionality_reduction.explained_variance_semantics,
                    "supports_reconstruction_error": entry.dimensionality_reduction.supports_reconstruction_error,
                    "reconstruction_error_attribute": entry.dimensionality_reduction.reconstruction_error_attribute,
                    "component_metadata_type": entry.dimensionality_reduction.component_metadata_type,
                    "component_metadata_attributes": list(entry.dimensionality_reduction.component_metadata_attributes),
                    "supports_random_state": entry.dimensionality_reduction.supports_random_state,
                    "sparse_input_restrictions": list(entry.dimensionality_reduction.sparse_input_restrictions),
                    "resource_profile": entry.dimensionality_reduction.resource_profile,
                    "resource_notes": list(entry.dimensionality_reduction.resource_notes),
                    "output_representation": entry.dimensionality_reduction.output_representation,
                    "output_size_estimate": entry.dimensionality_reduction.output_size_estimate,
                }
                if entry.dimensionality_reduction is not None
                else None
            ),
        )
        for entry in list_estimators(task_type)
    ]
