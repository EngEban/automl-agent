"""Projection from canonical estimator metadata to the public API contract."""
from __future__ import annotations

from app.core.model_catalog import (
    effective_estimator_parameters,
    list_estimators,
    operation_capabilities,
)
from app.config.settings import settings
from app.schemas.model_catalog import ModelCatalogEntryRead


def _image_catalog_entries() -> list[ModelCatalogEntryRead]:
    architectures = [
        ("resnet18", "ResNet18", "Residual CNN; strong default for image classification.", "medium", 2),
        ("mobilenet_v3_small", "MobileNetV3 Small", "Efficient CNN for small datasets and CPU training.", "low", 1),
        ("efficientnet_b0", "EfficientNet-B0", "Compound-scaled CNN; best capacity per parameter.", "medium", 2),
    ]
    return [
        ModelCatalogEntryRead(
            id=arch, display_name=name, description=desc,
            task_type="image_classification", family="convolutional_neural_network",
            legacy_name=arch, aliases=[], requires_scaling=False,
            supports_sparse_input=False, supports_dense_input=True,
            supports_missing_values=False, requires_nonnegative_input=False,
            requires_target=True,
            supported_methods=["fit", "predict", "predict_proba"],
            training_operations=["fit"], inference_operations=["predict", "predict_proba"],
            new_row_operations=["predict", "predict_proba"],
            fitted_dataset_outputs=[], output_semantics={"prediction": "class_label"},
            raw_score_methods=["predict_proba"], raw_score_direction="higher_is_better",
            raw_score_directions={"predict_proba": "higher_is_better"},
            output_label_semantics={}, threshold_semantics=None,
            threshold_source_attribute=None, capability_mode_parameter=None,
            mode_capabilities={}, new_row_inference=True,
            supports_probability=True, supports_multiclass=True,
            resource_class=resource, resource_units=units,
            max_training_iterations=None, is_fast=resource == "low",
            max_training_rows=None, max_dense_features=None,
            tuning_parameters=["learning_rate", "epochs", "batch_size",
                               "augmentation", "freeze_backbone_epochs"],
            optional_dependency="torch/torchvision (CPU build pinned)",
            default_parameters={"epochs": 10, "batch_size": 32,
                                "learning_rate": 0.001, "image_size": 224},
            parameter_schemas=[],
        )
        for arch, name, desc, resource, units in architectures
    ]


def list_model_catalog(task_type: str | None = None) -> list[ModelCatalogEntryRead]:
    """Return metadata for implemented estimators without constructing them."""
    if task_type == "image_classification":
        return _image_catalog_entries()
    entries = [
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
            default_parameters=effective_estimator_parameters(entry),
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
    if task_type is None:
        entries.extend(_image_catalog_entries())
    return entries