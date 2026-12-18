"""Catalog validation for composition contracts. No fitting or data loading."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.core import model_catalog
from app.services.execution_configuration import _targetless_resource_limits

if TYPE_CHECKING:
    from app.schemas.targetless_composition import TargetlessCompositionConfiguration


def _stage_parameters(stage: Any, task_type: str) -> tuple[Any, dict[str, Any]]:
    try:
        spec = model_catalog.get_estimator_spec(stage.estimator_id, task_type=task_type)
        if spec.id != stage.estimator_id:
            raise ValueError("Use a stable catalog estimator ID.")
        supplied = dict(stage.estimator_parameters)
        if task_type == "dimensionality_reduction":
            count = stage.output_component_count
            if "n_components" in supplied and (
                type(supplied["n_components"]) is not int or supplied["n_components"] != count
            ):
                raise ValueError("n_components must match output_component_count.")
            supplied["n_components"] = count
        model_catalog.validate_estimator_parameters(spec, supplied)
        return spec, model_catalog.effective_estimator_parameters(spec, supplied)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{task_type} stage: {exc}") from exc


def composition_stage_parameters(configuration: TargetlessCompositionConfiguration) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve approved defaults and the declared component count through the catalog."""
    dr, clustering = configuration.stages
    return (_stage_parameters(dr, "dimensionality_reduction")[1],
            _stage_parameters(clustering, "clustering")[1])


def composition_capability_requirements(configuration: TargetlessCompositionConfiguration):
    """Return declared capabilities with runtime availability unconfirmed."""
    from app.schemas.targetless_composition import CompositionCapabilityRequirements

    dr, clustering = configuration.stages
    dr_spec, dr_params = _stage_parameters(dr, "dimensionality_reduction")
    cluster_spec, cluster_params = _stage_parameters(clustering, "clustering")
    return CompositionCapabilityRequirements(
        dr_transform_declared="transform" in model_catalog.supported_methods_for(dr_spec, dr_params),
        clustering_predict_declared="predict" in model_catalog.supported_methods_for(cluster_spec, cluster_params),
    )


def validate_composition_configuration(configuration: TargetlessCompositionConfiguration) -> None:
    """Validate declared contracts. Matrix-dependent checks remain execution work."""
    dr, clustering = configuration.stages
    dr_spec, dr_params = _stage_parameters(dr, "dimensionality_reduction")
    cluster_spec, cluster_params = _stage_parameters(clustering, "clustering")
    if dr_spec.requires_target or not {"fit_transform", "transform"}.issubset(
        model_catalog.supported_methods_for(dr_spec, dr_params)
    ) or dr_spec.dimensionality_reduction is None or not dr_spec.dimensionality_reduction.supports_transform:
        raise ValueError("dimensionality_reduction stage requires fit_transform and transform capabilities.")
    if cluster_spec.requires_target or "fit_predict" not in model_catalog.supported_methods_for(cluster_spec, cluster_params):
        raise ValueError("clustering stage requires fitted-row fit_predict capability.")
    if not cluster_spec.supports_dense_input:
        raise ValueError("clustering stage must accept the dense numeric DR output.")
    preprocessing = configuration.preprocessing
    nonnegative = preprocessing.nonnegative_transform if preprocessing else None
    scaling = preprocessing.scaling if preprocessing else "automatic"
    if dr_spec.id == "dimensionality_reduction.nmf" and nonnegative != "minmax":
        raise ValueError("dimensionality_reduction stage: NMF requires preprocessing.nonnegative_transform='minmax'.")
    if dr_spec.id != "dimensionality_reduction.nmf" and nonnegative is not None:
        raise ValueError("dimensionality_reduction stage: nonnegative_transform is supported only for NMF.")
    if dr_spec.requires_scaling and scaling == "none":
        raise ValueError("dimensionality_reduction stage: preprocessing.scaling cannot be none for this estimator.")
    if dr_spec.requires_nonnegative_input and scaling in {"none", "standard"}:
        raise ValueError("dimensionality_reduction stage requires nonnegative preprocessing.")
    # Match the existing targetless configuration's agglomerative parameter combinations.
    if cluster_spec.id == "clustering.agglomerative":
        if cluster_params.get("linkage") == "ward" and cluster_params.get("metric") != "euclidean":
            raise ValueError("clustering stage: Ward linkage requires metric='euclidean'.")
        if cluster_params.get("distance_threshold") is not None and cluster_params.get("n_clusters") is not None:
            raise ValueError("clustering stage: distance_threshold requires n_clusters=null.")
        if cluster_params.get("distance_threshold") is None and cluster_params.get("n_clusters") is None:
            raise ValueError("clustering stage: n_clusters=null requires distance_threshold.")
    server_limits = _targetless_resource_limits()
    for name, value in configuration.resource_limits.model_dump().items():
        if value > getattr(server_limits, name):
            raise ValueError(f"resource_limits.{name} exceeds the server targetless limit.")
    if len(configuration.feature_columns) > configuration.resource_limits.max_features:
        raise ValueError("feature_columns exceeds resource_limits.max_features.")
    # The number of prepared features and fitted rows is unknown until execution.
    # In particular, raw column count does not bound DR component count.
