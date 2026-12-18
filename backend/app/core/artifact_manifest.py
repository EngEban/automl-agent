"""Version-one artifact manifest creation and validation.

The manifest is an optional sibling in the existing v1 artifact dictionary.
It describes identity and capabilities; it does not alter the fitted pipeline
or the artifact-format version.
"""
from __future__ import annotations

import math
import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from app.core.model_catalog import (
    EstimatorSpec,
    anomaly_output_contract,
    get_estimator_spec,
    get_estimator_spec_for_instance,
    operation_capabilities,
    supported_methods_for,
    validate_estimator_parameters,
)


MANIFEST_SCHEMA_VERSION = 1
DIMENSIONALITY_REDUCTION_MANIFEST_SCHEMA_VERSION = 3
_DEPENDENCY_DISTRIBUTIONS = {
    "scikit_learn": "scikit-learn",
    "numpy": "numpy",
    "scipy": "scipy",
    "joblib": "joblib",
}
DEPENDENCY_COMPATIBILITY_POLICY = {
    "python": "exact",
    "scikit_learn": "exact",
    "numpy": "exact",
    "scipy": "exact",
    "joblib": "exact",
}
_OPERATION_NAMES = frozenset({
    "fit",
    "fit_predict",
    "predict",
    "predict_proba",
    "decision_function",
    "transform",
    "score_samples",
})
_OUTPUT_NAMES = frozenset({
    "class_label",
    "regression_value",
    "cluster_assignment",
    "anomaly_label",
    "anomaly_score",
    "class_probability",
    "decision_score",
    "transformed_features",
    "sample_score",
    "fitted_row_output",
    "fitted_row_class_label",
    "fitted_row_regression_value",
    "fitted_row_cluster_assignment",
    "fitted_row_anomaly_label",
})
_MANIFEST_V1_KEYS = frozenset({
    "manifest_schema_version",
    "estimator_id",
    "legacy_model_name",
    "task_type",
    "estimator",
    "training_operations",
    "inference_operations",
    "new_row_operations",
    "fitted_dataset_outputs",
    "output_semantics",
    "probability_available",
    "new_row_inference",
    "dependency_versions",
})
_MANIFEST_V2_KEYS = _MANIFEST_V1_KEYS | frozenset({"anomaly_output_contract"})
_MANIFEST_V3_KEYS = _MANIFEST_V1_KEYS | frozenset({"dimensionality_reduction"})
_DR_OPERATION_NAMES = _OPERATION_NAMES | frozenset({
    "fit_transform",
    "partial_fit",
    "inverse_transform",
})
_DR_MANIFEST_OPERATION_NAMES = frozenset({
    "fit_transform", "partial_fit", "transform", "inverse_transform",
})


class ArtifactManifestError(ValueError):
    """Raised when manifest metadata is malformed or contradicts the catalog."""


def dependency_version_snapshot() -> dict[str, str]:
    """Read versions for a compact compatibility diagnostic."""
    result = {"python": platform.python_version()}
    for key, distribution in _DEPENDENCY_DISTRIBUTIONS.items():
        try:
            result[key] = version(distribution)
        except PackageNotFoundError:
            continue
    return result


def dependency_version_mismatches(
    recorded: object,
    current: dict[str, str] | None = None,
) -> list[dict[str, str | None]]:
    """Apply the exact-version policy to every dependency recorded in a manifest."""
    current_versions = current if current is not None else dependency_version_snapshot()
    mismatches: list[dict[str, str | None]] = []
    for dependency in DEPENDENCY_COMPATIBILITY_POLICY:
        recorded_version = recorded.get(dependency) if isinstance(recorded, dict) else None
        current_version = current_versions.get(dependency)
        if (
            not isinstance(recorded_version, str)
            or not isinstance(current_version, str)
            or recorded_version != current_version
        ):
            mismatches.append({
                "dependency": dependency,
                "recorded_version": recorded_version if isinstance(recorded_version, str) else None,
                "current_version": current_version if isinstance(current_version, str) else None,
            })
    return mismatches


def _terminal_estimator(pipeline: Any) -> Any:
    named_steps = getattr(pipeline, "named_steps", None)
    if isinstance(named_steps, dict) and named_steps:
        return named_steps.get("model", next(reversed(named_steps.values())))
    return pipeline


def build_model_manifest(
    spec: EstimatorSpec,
    estimator: Any,
    task_type: str,
    *,
    estimator_parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build manifest data for a catalog estimator without changing its object."""
    if task_type == "dimensionality_reduction":
        raise ArtifactManifestError(
            "Dimensionality reduction artifacts require build_dimensionality_reduction_manifest and Manifest V3."
        )
    if task_type != spec.task_type:
        raise ArtifactManifestError("Estimator task does not match its catalog entry.")
    if type(estimator).__name__ != spec.estimator_class:
        raise ArtifactManifestError("Estimator class does not match its catalog entry.")
    module = type(estimator).__module__
    if module != spec.sklearn_module and not module.startswith(spec.sklearn_module + "."):
        raise ArtifactManifestError("Estimator module does not match its catalog entry.")
    schema_names = {parameter.name for parameter in spec.parameter_schemas}
    if estimator_parameters is None:
        estimator_parameters = {
            name: value
            for name, value in getattr(estimator, "get_params", lambda: {})().items()
            if name in schema_names
        }
    capabilities = operation_capabilities(spec, estimator_parameters)
    manifest_version = 2 if task_type == "anomaly_detection" else MANIFEST_SCHEMA_VERSION
    manifest = {
        "manifest_schema_version": manifest_version,
        "estimator_id": spec.id,
        "legacy_model_name": spec.legacy_name,
        "task_type": spec.task_type,
        "estimator": {"module": module, "class": type(estimator).__name__},
        "training_operations": capabilities["training_operations"],
        "inference_operations": capabilities["inference_operations"],
        "new_row_operations": capabilities["new_row_operations"],
        "fitted_dataset_outputs": capabilities["fitted_dataset_outputs"],
        "output_semantics": capabilities["output_semantics"],
        "probability_available": capabilities["supports_probability"],
        "new_row_inference": capabilities["new_row_inference"],
        "dependency_versions": dependency_version_snapshot(),
    }
    if task_type == "anomaly_detection":
        manifest["anomaly_output_contract"] = anomaly_output_contract(
            spec, estimator_parameters
        )
    return validate_model_manifest(manifest)


def build_dimensionality_reduction_manifest(
    spec: EstimatorSpec,
    estimator: Any,
    *,
    estimator_parameters: dict[str, Any],
    run_id: str,
    session_id: str,
    owner_id: str,
    input_shape: list[int],
    input_columns: list[str],
    input_feature_schema: dict[str, str],
    prepared_feature_names: list[str],
    output_shape: list[int],
    output_feature_names: list[str],
    preprocessing: dict[str, Any],
    estimator_statistics: dict[str, Any],
) -> dict[str, Any]:
    """Build the version-three manifest exclusively for fitted DR artifacts."""
    if spec.task_type != "dimensionality_reduction":
        raise ArtifactManifestError("Manifest schema version 3 is reserved for dimensionality reduction.")
    if type(estimator).__name__ != spec.estimator_class:
        raise ArtifactManifestError("Estimator class does not match its catalog entry.")
    module = type(estimator).__module__
    if module != spec.sklearn_module and not module.startswith(spec.sklearn_module + "."):
        raise ArtifactManifestError("Estimator module does not match its catalog entry.")
    parameter_names = {parameter.name for parameter in spec.parameter_schemas}
    supplied_parameters = dict(estimator_parameters)
    if set(supplied_parameters) - parameter_names:
        raise ArtifactManifestError("The dimensionality reduction manifest contains unsupported estimator parameters.")
    actual_parameters = getattr(estimator, "get_params", lambda **_: {})(deep=False)
    estimator_parameters = {
        parameter.name: supplied_parameters.get(parameter.name, actual_parameters.get(parameter.name))
        for parameter in spec.parameter_schemas
    }
    if any(value is None and name not in actual_parameters for name, value in estimator_parameters.items()):
        raise ArtifactManifestError("The dimensionality reduction estimator parameters are incomplete.")
    try:
        validate_estimator_parameters(spec, estimator_parameters)
    except ValueError as exc:
        raise ArtifactManifestError("The dimensionality reduction estimator parameters are invalid.") from exc
    inverse_available = spec.dimensionality_reduction is not None and spec.dimensionality_reduction.supports_inverse_transform
    if spec.id == "dimensionality_reduction.kernel_pca":
        inverse_available = bool(estimator_parameters.get("fit_inverse_transform", False))
    dr_contract = {
        "run_id": run_id,
        "session_id": session_id,
        "owner_id": owner_id,
        "estimator_parameters": dict(estimator_parameters),
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "input_columns": list(input_columns),
        "input_feature_schema": dict(input_feature_schema),
        "prepared_feature_names": list(prepared_feature_names),
        "output_feature_names": list(output_feature_names),
        "preprocessing": dict(preprocessing),
        "capabilities": {
            "fit_transform": True,
            "transform": True,
            "inverse_transform": bool(inverse_available),
        },
        "estimator_statistics": dict(estimator_statistics),
    }
    manifest = {
        "manifest_schema_version": DIMENSIONALITY_REDUCTION_MANIFEST_SCHEMA_VERSION,
        "estimator_id": spec.id,
        "legacy_model_name": spec.legacy_name,
        "task_type": spec.task_type,
        "estimator": {"module": module, "class": type(estimator).__name__},
        "training_operations": ["fit_transform"] + (["partial_fit"] if spec.id == "dimensionality_reduction.incremental_pca" else []),
        "inference_operations": ["transform"] + (["inverse_transform"] if inverse_available else []),
        "new_row_operations": ["transform"],
        "fitted_dataset_outputs": (
            ["transform"]
            if spec.id == "dimensionality_reduction.incremental_pca"
            else ["fit_transform"]
        ),
        "output_semantics": {
            "transform": "transformed_features",
            **(
                {}
                if spec.id == "dimensionality_reduction.incremental_pca"
                else {"fit_transform": "transformed_features"}
            ),
            **({"inverse_transform": "reconstructed_features"} if inverse_available else {}),
        },
        "probability_available": False,
        "new_row_inference": False,
        "dependency_versions": dependency_version_snapshot(),
        "dimensionality_reduction": dr_contract,
    }
    return validate_model_manifest(manifest)


def build_training_manifest(
    pipeline: Any,
    legacy_model_name: str,
    task_type: str,
) -> dict[str, Any] | None:
    """Build a manifest only when the fitted estimator matches a catalog entry."""
    estimator = _terminal_estimator(pipeline)
    spec = get_estimator_spec_for_instance(estimator)
    if spec is None:
        # Compatibility fixtures and older custom artifacts can still be
        # produced; they simply do not claim catalog identity they do not have.
        return None
    if task_type != spec.task_type:
        raise ArtifactManifestError("Trained estimator task does not match the catalog.")
    try:
        named_spec = get_estimator_spec(legacy_model_name, task_type=task_type)
    except ValueError as exc:
        raise ArtifactManifestError("Trained model name does not match the catalog.") from exc
    if named_spec.id != spec.id:
        raise ArtifactManifestError("Trained model name does not match the fitted estimator.")
    return build_model_manifest(spec, estimator, task_type)


def validate_model_manifest(value: object) -> dict[str, Any]:
    """Validate and copy the supported manifest schema without loading code."""
    if not isinstance(value, dict):
        raise ArtifactManifestError("The model manifest is malformed or unsupported.")
    schema_version = value.get("manifest_schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version not in {1, 2, 3}
        or set(value) != (
            _MANIFEST_V1_KEYS
            if schema_version == 1
            else _MANIFEST_V2_KEYS
            if schema_version == 2
            else _MANIFEST_V3_KEYS
        )
    ):
        raise ArtifactManifestError("The model manifest schema version is unsupported.")

    estimator_id = value.get("estimator_id")
    legacy_name = value.get("legacy_model_name")
    task_type = value.get("task_type")
    estimator = value.get("estimator")
    if (
        not isinstance(estimator_id, str)
        or not estimator_id
        or len(estimator_id) > 160
        or not isinstance(legacy_name, str)
        or not legacy_name
        or len(legacy_name) > 100
        or not isinstance(task_type, str)
        or not task_type
        or len(task_type) > 50
        or not isinstance(estimator, dict)
        or set(estimator) != {"module", "class"}
        or not all(isinstance(estimator.get(key), str) and estimator[key] for key in ("module", "class"))
        or len(estimator["module"]) > 200
        or len(estimator["class"]) > 120
        or not estimator_id.startswith(f"{task_type}.")
    ):
        raise ArtifactManifestError("The model manifest identity is invalid.")

    try:
        catalog_spec = get_estimator_spec(estimator_id, task_type=task_type)
    except ValueError as exc:
        raise ArtifactManifestError("The model manifest estimator ID is not supported.") from exc
    if (
        catalog_spec.legacy_name != legacy_name
        or catalog_spec.estimator_class != estimator["class"]
        or not (
            estimator["module"] == catalog_spec.sklearn_module
            or estimator["module"].startswith(catalog_spec.sklearn_module + ".")
        )
    ):
        raise ArtifactManifestError("The model manifest identity does not match the catalog.")

    anomaly_contract = None
    estimator_parameters: dict[str, Any] = {}
    dimensionality_reduction_contract = None
    if schema_version == 2:
        if task_type != "anomaly_detection":
            raise ArtifactManifestError("Manifest schema version 2 is reserved for anomaly artifacts.")
        anomaly_contract = value.get("anomaly_output_contract")
        if not isinstance(anomaly_contract, dict):
            raise ArtifactManifestError("The anomaly output contract is malformed.")
        estimator_parameters = anomaly_contract.get("estimator_parameters")
        if not isinstance(estimator_parameters, dict):
            raise ArtifactManifestError("The anomaly estimator parameters are malformed.")
        parameter_names = {parameter.name for parameter in catalog_spec.parameter_schemas}
        if set(estimator_parameters) - parameter_names:
            raise ArtifactManifestError("The anomaly manifest contains unsupported estimator parameters.")
        try:
            validate_estimator_parameters(catalog_spec, estimator_parameters)
        except ValueError as exc:
            raise ArtifactManifestError("The anomaly manifest estimator parameters are invalid.") from exc
        try:
            expected_contract = anomaly_output_contract(catalog_spec, estimator_parameters)
        except (TypeError, ValueError) as exc:
            raise ArtifactManifestError("The anomaly output contract is unsupported.") from exc
        if anomaly_contract != expected_contract:
            raise ArtifactManifestError("The anomaly output contract conflicts with the catalog.")
        if catalog_spec.capability_mode_parameter is not None:
            mode_value = estimator_parameters.get(catalog_spec.capability_mode_parameter)
            if type(mode_value) is not bool:
                raise ArtifactManifestError("The anomaly mode parameter is invalid.")
    elif task_type == "anomaly_detection":
        raise ArtifactManifestError("Anomaly artifacts require manifest schema version 2.")
    elif task_type == "dimensionality_reduction" and schema_version != 3:
        raise ArtifactManifestError("Dimensionality reduction artifacts require manifest schema version 3.")
    elif schema_version == 3:
        if task_type != "dimensionality_reduction":
            raise ArtifactManifestError("Manifest schema version 3 is reserved for dimensionality reduction artifacts.")
        dimensionality_reduction_contract = value.get("dimensionality_reduction")
        if not isinstance(dimensionality_reduction_contract, dict):
            raise ArtifactManifestError("The dimensionality reduction manifest contract is malformed.")
        expected_dr_keys = {
            "run_id",
            "session_id",
            "owner_id",
            "estimator_parameters",
            "input_shape",
            "output_shape",
            "input_columns",
            "input_feature_schema",
            "prepared_feature_names",
            "output_feature_names",
            "preprocessing",
            "capabilities",
            "estimator_statistics",
        }
        if set(dimensionality_reduction_contract) != expected_dr_keys:
            raise ArtifactManifestError("The dimensionality reduction manifest fields are invalid.")
        for key in ("run_id", "session_id", "owner_id"):
            item = dimensionality_reduction_contract.get(key)
            if not isinstance(item, str) or not item or len(item) > 100:
                raise ArtifactManifestError("The dimensionality reduction artifact references are invalid.")
        estimator_parameters = dimensionality_reduction_contract.get("estimator_parameters")
        if not isinstance(estimator_parameters, dict):
            raise ArtifactManifestError("The dimensionality reduction estimator parameters are malformed.")
        parameter_names = {parameter.name for parameter in catalog_spec.parameter_schemas}
        if set(estimator_parameters) - parameter_names:
            raise ArtifactManifestError("The dimensionality reduction manifest contains unsupported estimator parameters.")
        try:
            validate_estimator_parameters(catalog_spec, estimator_parameters)
        except ValueError as exc:
            raise ArtifactManifestError("The dimensionality reduction estimator parameters are invalid.") from exc
        input_shape = dimensionality_reduction_contract.get("input_shape")
        output_shape = dimensionality_reduction_contract.get("output_shape")
        if (
            not isinstance(input_shape, list)
            or len(input_shape) != 2
            or any(type(item) is not int or item < 1 for item in input_shape)
            or input_shape[0] > 100_000
            or not isinstance(output_shape, list)
            or len(output_shape) != 2
            or any(type(item) is not int or item < 1 for item in output_shape)
            or input_shape[0] != output_shape[0]
        ):
            raise ArtifactManifestError("The dimensionality reduction manifest dimensions are invalid.")
        input_columns = dimensionality_reduction_contract.get("input_columns")
        feature_schema = dimensionality_reduction_contract.get("input_feature_schema")
        prepared_names = dimensionality_reduction_contract.get("prepared_feature_names")
        output_names = dimensionality_reduction_contract.get("output_feature_names")

        def valid_names(names: object, *, maximum: int) -> bool:
            return (
                isinstance(names, list)
                and 1 <= len(names) <= maximum
                and all(isinstance(name, str) and name and len(name) <= 200 for name in names)
                and len(set(names)) == len(names)
            )

        if (
            not valid_names(input_columns, maximum=500)
            or not valid_names(prepared_names, maximum=25_000)
            or not valid_names(output_names, maximum=10_000)
            or not isinstance(feature_schema, dict)
            or list(feature_schema) != input_columns
            or any(
                not isinstance(name, str)
                or not isinstance(dtype, str)
                or not dtype
                or len(dtype) > 100
                for name, dtype in feature_schema.items()
            )
            or len(prepared_names) != input_shape[1]
            or len(output_names) != output_shape[1]
        ):
            raise ArtifactManifestError("The dimensionality reduction feature schemas are invalid.")
        preprocessing = dimensionality_reduction_contract.get("preprocessing")
        estimator_statistics = dimensionality_reduction_contract.get("estimator_statistics")
        capabilities = dimensionality_reduction_contract.get("capabilities")
        if (
            not isinstance(preprocessing, dict)
            or not isinstance(estimator_statistics, dict)
            or not isinstance(capabilities, dict)
            or set(capabilities) != {"fit_transform", "transform", "inverse_transform"}
            or any(type(flag) is not bool for flag in capabilities.values())
        ):
            raise ArtifactManifestError("The dimensionality reduction capability or preprocessing metadata is invalid.")
        dr_spec = catalog_spec.dimensionality_reduction
        expected_inverse = bool(dr_spec and dr_spec.supports_inverse_transform)
        if catalog_spec.id == "dimensionality_reduction.kernel_pca":
            expected_inverse = bool(estimator_parameters.get("fit_inverse_transform", False))
        if capabilities != {
            "fit_transform": True,
            "transform": True,
            "inverse_transform": expected_inverse,
        }:
            raise ArtifactManifestError("The dimensionality reduction capabilities conflict with the catalog configuration.")

        def json_safe(item: Any, depth: int = 0) -> bool:
            if depth > 8:
                return False
            if item is None or isinstance(item, (str, bool, int)):
                return True
            if isinstance(item, float):
                return math.isfinite(item)
            if isinstance(item, list):
                return len(item) <= 25_000 and all(json_safe(part, depth + 1) for part in item)
            if isinstance(item, dict):
                return len(item) <= 500 and all(
                    isinstance(key, str) and len(key) <= 200 and json_safe(part, depth + 1)
                    for key, part in item.items()
                )
            return False

        if (
            not json_safe(estimator_parameters)
            or not json_safe(preprocessing)
            or not json_safe(estimator_statistics)
        ):
            raise ArtifactManifestError("The dimensionality reduction metadata is not bounded finite JSON.")

    catalog_capabilities = operation_capabilities(catalog_spec, estimator_parameters)
    catalog_operations = set(supported_methods_for(catalog_spec, estimator_parameters))

    operation_names = _DR_OPERATION_NAMES if schema_version == 3 else _OPERATION_NAMES

    def operations(name: str, *, allowed: frozenset[str] = operation_names) -> list[str]:
        raw = value.get(name)
        if (
            not isinstance(raw, list)
            or len(raw) > len(operation_names)
            or any(not isinstance(item, str) or item not in allowed for item in raw)
            or len(set(raw)) != len(raw)
        ):
            raise ArtifactManifestError("The model manifest operations are invalid.")
        return list(raw)

    training_allowed = (
        _DR_MANIFEST_OPERATION_NAMES & {"fit_transform", "partial_fit"}
        if schema_version == 3
        else frozenset({"fit", "fit_predict"})
    )
    inference_allowed = (
        _DR_MANIFEST_OPERATION_NAMES - {"fit_transform", "partial_fit"}
        if schema_version == 3
        else _OPERATION_NAMES - {"fit", "fit_predict"}
    )
    training = operations("training_operations", allowed=training_allowed)
    inference = operations("inference_operations", allowed=inference_allowed)
    new_row = operations("new_row_operations", allowed=inference_allowed)
    fitted_outputs = operations(
        "fitted_dataset_outputs",
        allowed=(
            frozenset({"fit_transform", "transform"})
            if schema_version == 3
            else frozenset({"fit_predict"})
        ),
    )
    if not set(new_row) <= set(inference) or (
        schema_version != 3 and not set(fitted_outputs) <= set(training)
    ):
        raise ArtifactManifestError("The model manifest capability groups conflict.")
    if schema_version == 3 and not set(fitted_outputs) <= set(training + inference):
        raise ArtifactManifestError("The dimensionality reduction fitted outputs conflict with supported operations.")
    if not set(training + inference) <= catalog_operations:
        raise ArtifactManifestError("The model manifest claims an unsupported catalog operation.")
    if schema_version == 2 and (
        training != catalog_capabilities["training_operations"]
        or inference != catalog_capabilities["inference_operations"]
        or new_row != catalog_capabilities["new_row_operations"]
        or fitted_outputs != catalog_capabilities["fitted_dataset_outputs"]
    ):
        raise ArtifactManifestError("The anomaly manifest operations conflict with its selected mode.")
    if schema_version == 3:
        expected_training = ["fit_transform"] + (
            ["partial_fit"] if catalog_spec.id == "dimensionality_reduction.incremental_pca" else []
        )
        expected_inference = ["transform"] + (
            ["inverse_transform"]
            if dimensionality_reduction_contract["capabilities"]["inverse_transform"]
            else []
        )
        expected_fitted_outputs = (
            ["transform"]
            if catalog_spec.id == "dimensionality_reduction.incremental_pca"
            else ["fit_transform"]
        )
        if (
            training != expected_training
            or inference != expected_inference
            or new_row != ["transform"]
            or fitted_outputs != expected_fitted_outputs
            or "fit_transform" not in catalog_operations
        ):
            raise ArtifactManifestError("The dimensionality reduction operations conflict with the catalog.")

    semantics = value.get("output_semantics")
    if (
        not isinstance(semantics, dict)
        or any(
            not isinstance(operation, str)
            or operation not in (
                set(new_row) | set(fitted_outputs)
                | ({"inverse_transform"} if schema_version == 3 and "inverse_transform" in inference else set())
            )
            or not isinstance(semantic, str)
            or semantic not in (
                _OUTPUT_NAMES | {"reconstructed_features"}
                if schema_version == 3
                else _OUTPUT_NAMES
            )
            for operation, semantic in semantics.items()
        )
    ):
        raise ArtifactManifestError("The model manifest output semantics are invalid.")
    expected_semantics = catalog_capabilities["output_semantics"]
    for operation in set(new_row) | set(fitted_outputs):
        expected_semantic = expected_semantics.get(operation)
        if expected_semantic is not None and semantics.get(operation) != expected_semantic:
            raise ArtifactManifestError("The model manifest output semantics conflict with the catalog.")
    if schema_version == 3:
        expected_dr_semantics = {
            "transform": "transformed_features",
            **(
                {}
                if catalog_spec.id == "dimensionality_reduction.incremental_pca"
                else {"fit_transform": "transformed_features"}
            ),
            **(
                {"inverse_transform": "reconstructed_features"}
                if dimensionality_reduction_contract["capabilities"]["inverse_transform"]
                else {}
            ),
        }
        if semantics != expected_dr_semantics:
            raise ArtifactManifestError("The dimensionality reduction output semantics are invalid.")

    probability_available = value.get("probability_available")
    new_row_inference = value.get("new_row_inference")
    if (
        not isinstance(probability_available, bool)
        or probability_available != ("predict_proba" in new_row)
        or not isinstance(new_row_inference, bool)
        or new_row_inference != ("predict" in new_row)
    ):
        raise ArtifactManifestError("The model manifest capability flags are inconsistent.")

    dependencies = value.get("dependency_versions")
    if (
        not isinstance(dependencies, dict)
        or set(dependencies) != {"python", *_DEPENDENCY_DISTRIBUTIONS}
        or any(
            not isinstance(version_value, str)
            or not version_value
            or len(version_value) > 80
            for version_value in dependencies.values()
        )
    ):
        raise ArtifactManifestError("The model manifest dependency versions are invalid.")

    return {
        **value,
        "estimator": dict(estimator),
        "training_operations": training,
        "inference_operations": inference,
        "new_row_operations": new_row,
        "fitted_dataset_outputs": fitted_outputs,
        "output_semantics": dict(semantics),
        "dependency_versions": dict(dependencies),
        **({"anomaly_output_contract": dict(anomaly_contract)} if anomaly_contract is not None else {}),
        **(
            {"dimensionality_reduction": dict(dimensionality_reduction_contract)}
            if dimensionality_reduction_contract is not None
            else {}
        ),
    }
