"""Resolve and apply the fitted stages of a completed targetless composition."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from time import monotonic
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from app.core import model_catalog
from app.db import crud
from app.schemas.targetless_composition import (
    CompositionProvenance,
    TargetlessCompositionConfiguration,
)
from app.schemas.targetless_composite_inference import (
    CompositeInferenceResponse,
    CompositeModelRead,
)
from app.services.dimensionality_reduction_execution import (
    _checked_product,
    _checked_sum,
)
from app.services.targetless_artifacts import (
    TargetlessArtifactError,
    load_targetless_model_artifact,
    validate_targetless_manifest,
)
from app.services.targetless_composition_validation import composition_stage_parameters


class CompositeInferenceError(ValueError):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class LoadedComposition:
    description: CompositeModelRead
    pipeline: Any
    dr: Any
    clustering: Any
    dr_contract: dict
    memory_bytes: int
    max_rows: int


def _inconsistent(message):
    raise CompositeInferenceError("inconsistent_composite_artifacts", message)


def load_composition(
    db, *, session_id: str, run_id: str, user_id: str
) -> LoadedComposition:
    """Resolve only the artifact IDs recorded by the completed run."""
    run = crud.get_run(db, run_id)
    if run is None or str(run.session_id) != session_id:
        raise CompositeInferenceError(
            "composite_not_found", "Composite run not found.", 404
        )
    config = run.config_json or {}
    if run.status != "succeeded":
        raise CompositeInferenceError(
            "composite_incomplete",
            "The composite run must complete successfully first.",
        )
    if config.get("execution_kind") != "targetless":
        raise CompositeInferenceError(
            "invalid_composite_metadata", "This run is not a targetless composition."
        )
    try:
        configuration = TargetlessCompositionConfiguration.model_validate(
            config["execution_configuration"]
        )
        provenance = CompositionProvenance.model_validate(
            config["composition_provenance"]
        )
    except (KeyError, TypeError, ValueError):
        raise CompositeInferenceError(
            "invalid_composite_metadata",
            "The run has no valid composition description.",
        ) from None
    if (
        provenance.status != "completed"
        or provenance.run_id != run_id
        or provenance.session_id != session_id
        or configuration.session_id != session_id
    ):
        _inconsistent("The composition description does not match the completed run.")
    parameters = composition_stage_parameters(configuration)
    artifacts = {str(a.id): a for a in crud.list_artifacts(db, session_id)}
    bundles, manifests = [], []
    for index, stage in enumerate(provenance.stages):
        approved = configuration.stages[index]
        if (
            stage.status != "completed"
            or stage.estimator_id != approved.estimator_id
            or stage.approved_parameters != parameters[index]
        ):
            _inconsistent("The stage configuration differs from the completed run.")
        model = artifacts.get(stage.artifacts.model_artifact_id)
        result = artifacts.get(stage.artifacts.result_artifact_id)
        if model is None or result is None:
            raise CompositeInferenceError(
                "missing_composite_artifact",
                f"The {stage.stage} model or result is missing.",
            )
        mm, rm = model.meta or {}, result.meta or {}
        if (
            model.artifact_type != "targetless_model"
            or result.artifact_type != "targetless_result"
            or mm.get("run_id") != run_id
            or rm.get("run_id") != run_id
            or mm.get("task_type") != stage.stage
            or rm.get("task_type") != stage.stage
            or mm.get("estimator_id") != stage.estimator_id
            or rm.get("estimator_id") != stage.estimator_id
            or mm.get("result_artifact_id") != str(result.id)
            or rm.get("model_artifact_id") != str(model.id)
        ):
            _inconsistent(
                "A stage artifact does not match its recorded run and result."
            )
        try:
            manifest = validate_targetless_manifest(mm)
            if manifest is None or manifest != validate_targetless_manifest(rm):
                _inconsistent("Stage model and result manifests differ.")
            bundle = load_targetless_model_artifact(
                db, session_id=session_id, artifact_id=str(model.id), user_id=user_id
            )
        except TargetlessArtifactError as exc:
            raise CompositeInferenceError(exc.code, str(exc)) from None
        manifests.append(manifest)
        bundles.append(bundle)
    dr_manifest, cluster_manifest = manifests
    dr_bundle, cluster_bundle = bundles
    contract = dr_manifest.get("dimensionality_reduction")
    if (
        dr_manifest["task_type"] != "dimensionality_reduction"
        or not contract
        or cluster_manifest["task_type"] != "clustering"
    ):
        _inconsistent("The stage manifests have incompatible tasks.")
    if "transform" not in dr_manifest["new_row_operations"]:
        raise CompositeInferenceError(
            "unsupported_dr_transform",
            "The reduction model does not support transform.",
        )
    if any(
        contract["estimator_parameters"].get(k) != v for k, v in parameters[0].items()
    ):
        _inconsistent(
            "The reduction parameters differ from the approved configuration."
        )
    preprocessing = contract["preprocessing"]
    expected_preprocessing = (
        configuration.preprocessing.model_dump(mode="json")
        if configuration.preprocessing
        else {}
    )
    expected_selection = (
        configuration.feature_selection.model_dump(mode="json")
        if configuration.feature_selection
        else None
    )
    if (
        preprocessing.get("configuration") != expected_preprocessing
        or preprocessing.get("feature_selection") != expected_selection
        or preprocessing.get("resource_limits")
        != configuration.resource_limits.model_dump(mode="json")
    ):
        _inconsistent(
            "The saved preprocessing differs from the approved configuration."
        )
    cluster_meta = cluster_bundle.get("targetless_metadata") or {}
    link = cluster_meta.get("composition") or {}
    refs = provenance.stages[0].artifacts
    if (
        link.get("input_model_artifact_id") != refs.model_artifact_id
        or link.get("input_result_artifact_id") != refs.result_artifact_id
        or cluster_meta.get("effective_parameters") != parameters[1]
    ):
        _inconsistent(
            "The clustering stage does not match the approved reduction handoff."
        )
    names = contract["output_feature_names"]
    if (
        cluster_bundle.get("input_columns") != names
        or cluster_bundle.get("processed_feature_names") != names
        or list((cluster_bundle.get("feature_schema") or {}).keys()) != names
        or contract["input_columns"] != list(configuration.feature_columns)
        or provenance.stages[1].input_dimensions is None
        or provenance.stages[1].input_dimensions.columns != len(names)
    ):
        _inconsistent(
            "Reduction component order differs from the clustering input schema."
        )
    digest = hashlib.sha256(
        json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        provenance.component_schema is None
        or provenance.component_schema.names_sha256 != digest
    ):
        _inconsistent("The component schema differs from the run description.")
    pipeline = dr_bundle.get("pipeline")
    preprocessor = getattr(pipeline, "named_steps", {}).get("preprocessor")
    if (
        not callable(getattr(pipeline, "transform", None))
        or not hasattr(preprocessor, "column_transformer_")
        or list(getattr(preprocessor, "feature_names_in_", []))
        != contract["input_columns"]
    ):
        _inconsistent("The fitted preprocessing pipeline is missing or incompatible.")
    try:
        prepared_names = preprocessor.get_feature_names_out()
        selector = pipeline.named_steps.get("feature_selection")
        if selector is not None:
            prepared_names = selector.get_feature_names_out(prepared_names)
    except (AttributeError, ValueError):
        _inconsistent("The fitted preprocessing feature schema is unavailable.")
    if list(prepared_names) != contract["prepared_feature_names"]:
        _inconsistent(
            "The fitted preprocessing feature order differs from the manifest."
        )
    dr = dr_bundle.get("estimator")
    cluster = cluster_bundle.get("estimator")
    if not callable(getattr(dr, "transform", None)):
        _inconsistent("The fitted reduction estimator cannot transform.")
    actual = getattr(cluster, "get_params", lambda **_: {})(deep=False)
    identity = cluster_manifest["estimator"]
    if (
        type(cluster).__name__ != identity["class"]
        or not (
            type(cluster).__module__ == identity["module"]
            or type(cluster).__module__.startswith(identity["module"] + ".")
        )
        or any(actual.get(k) != v for k, v in parameters[1].items())
    ):
        _inconsistent("The fitted clustering parameters differ from the run.")
    available = "predict" in cluster_manifest["new_row_operations"]
    if available and not callable(getattr(cluster, "predict", None)):
        _inconsistent(
            "The clustering manifest declares an unavailable predict operation."
        )
    description = CompositeModelRead(
        run_id=run_id,
        dr_estimator_id=dr_manifest["estimator_id"],
        dr_model_artifact_id=provenance.stages[0].artifacts.model_artifact_id,
        dr_result_artifact_id=provenance.stages[0].artifacts.result_artifact_id,
        clustering_model_artifact_id=provenance.stages[1].artifacts.model_artifact_id,
        clustering_result_artifact_id=provenance.stages[1].artifacts.result_artifact_id,
        clustering_estimator_id=cluster_manifest["estimator_id"],
        input_columns=contract["input_columns"],
        input_feature_schema=contract["input_feature_schema"],
        feature_metadata={name: {"logical_type": "date_like"} for name in getattr(preprocessor, "date_columns_", ())},
        prepared_feature_names=contract["prepared_feature_names"],
        component_names=names,
        clustering_input_columns=cluster_bundle["input_columns"],
        dr_operations=dr_manifest["new_row_operations"],
        clustering_operations=cluster_manifest["new_row_operations"],
        prediction_available=available,
        dependency_versions=dr_manifest["dependency_versions"],
    )
    return LoadedComposition(
        description,
        pipeline,
        dr,
        cluster,
        contract,
        min(configuration.resource_limits.max_memory_mb * 1024**2, 128 * 1024**2),
        min(configuration.resource_limits.max_rows, 1_000),
    )


def _finite(matrix):
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return values.dtype.kind in "fiu" and bool(np.isfinite(values).all())


def _validate_records(records, description, budget, max_rows):
    if not 1 <= len(records) <= max_rows:
        raise CompositeInferenceError(
            "input_limit_exceeded",
            "Request row count exceeds the configured limit.",
            413,
        )
    expected = set(description.input_columns)
    size = 0
    for index, record in enumerate(records):
        if set(record) != expected:
            raise CompositeInferenceError(
                "invalid_feature_schema",
                f"Record {index} must contain exactly the saved input columns.",
                422,
            )
        for name, value in record.items():
            dtype = description.input_feature_schema[name]
            if isinstance(value, (list, dict)) or not (
                value is None or isinstance(value, (str, bool, int, float))
            ):
                raise CompositeInferenceError(
                    "invalid_transform_input", f"Unsupported value for {name}.", 422
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise CompositeInferenceError(
                    "invalid_transform_input", f"Non-finite value for {name}.", 422
                )
            if (
                value is not None
                and dtype.startswith(("int", "uint", "float", "Int", "Float"))
                and (isinstance(value, (str, bool)))
            ):
                raise CompositeInferenceError(
                    "invalid_transform_input",
                    f"Expected a numeric value for {name}.",
                    422,
                )
            if isinstance(value, str):
                if len(value) > 10_000:
                    raise CompositeInferenceError(
                        "input_limit_exceeded", "An input value is too long.", 413
                    )
                size += len(value.encode("utf-8"))
            size += 64 + len(name.encode("utf-8"))
            if size > budget:
                raise CompositeInferenceError(
                    "input_limit_exceeded",
                    "Input exceeds the request memory budget.",
                    413,
                )
    return size


def predict_composition(
    model: LoadedComposition, records: list[dict]
) -> CompositeInferenceResponse:
    started = monotonic()
    desc = model.description
    if not desc.prediction_available:
        raise CompositeInferenceError(
            "unsupported_clustering_prediction",
            "This clustering model cannot assign new rows.",
        )
    raw_bytes = _validate_records(records, desc, model.memory_bytes, model.max_rows)
    rows, width, components = (
        len(records),
        len(desc.prepared_feature_names),
        len(desc.component_names),
    )
    try:
        output_bytes = _checked_product("response", rows, components + 2, 40)
        fixed = _checked_sum("response and input", raw_bytes, output_bytes)
        if fixed >= model.memory_bytes:
            raise ValueError("Response exceeds memory budget.")
        fitted_rows = int(model.dr_contract["input_shape"][0])
        estimator_id = desc.dr_estimator_id
        centers = getattr(model.clustering, "subcluster_centers_", None)
        if centers is None:
            centers = getattr(model.clustering, "cluster_centers_", None)
        center_count = int(centers.shape[0]) if centers is not None else 1

        def workspace(n):
            frame_bytes = _checked_product(
                "input frame", n, len(desc.input_columns), 32
            )
            prepared = _checked_product("prepared", n, width, 8, 3)
            transformed = _checked_product("coordinates", n, components, 8, 3)
            extra = 0
            if estimator_id.endswith("kernel_pca"):
                extra = _checked_product("kernel", n, fitted_rows, 8, 4)
            elif estimator_id.endswith("fast_ica"):
                extra = _checked_product("ICA", width, width, 8, 6)
            elif estimator_id.endswith("nmf"):
                extra = _checked_product("NMF", n + width, components, 8, 3)
            else:
                extra = _checked_product("transform", width, components, 8, 4)
            clustering = _checked_product(
                "clustering prediction", n, center_count, 8, 2
            )
            return _checked_sum(
                "workspace",
                fixed,
                frame_bytes,
                prepared,
                transformed,
                extra,
                clustering,
            )

        # NMF's iterative transform can stop according to a batch-wide criterion.
        # Keep the request together to preserve its fitted transform semantics.
        batch_size = rows if estimator_id.endswith("nmf") else min(rows, 64)
        while (
            not estimator_id.endswith("nmf")
            and batch_size > 1
            and workspace(batch_size) > model.memory_bytes
        ):
            batch_size //= 2
        if workspace(batch_size) > model.memory_bytes:
            raise ValueError("A single row exceeds the workspace budget.")
    except ValueError:
        raise CompositeInferenceError(
            "inference_resource_limit",
            "Estimated inference workspace exceeds the configured budget.",
            413,
        ) from None
    coordinates, assignments = [], []
    for start in range(0, rows, batch_size):
        batch = records[start : start + batch_size]
        frame = pd.DataFrame(batch, columns=desc.input_columns)
        try:
            preprocessor = model.pipeline.named_steps["preprocessor"]
            for name in getattr(preprocessor, "date_columns_", ()):
                values = frame[name]
                parsed = pd.to_datetime(
                    values, errors="coerce", format="mixed", utc=True
                )
                if (values.notna() & parsed.isna()).any():
                    raise ValueError()
            for name in getattr(preprocessor, "numeric_source_columns_", ()):
                values = frame[name]
                parsed = pd.to_numeric(values, errors="coerce")
                if (values.notna() & parsed.isna()).any():
                    raise ValueError()
            prepared = model.pipeline.transform(frame)
            if prepared.shape != (len(batch), width) or not _finite(prepared):
                raise ValueError()
            values = (
                prepared.data if sparse.issparse(prepared) else np.asarray(prepared)
            )
            negative = bool(np.any(values < 0))
            if estimator_id.endswith("nmf"):
                if negative:
                    raise CompositeInferenceError(
                        "nmf_nonnegative_required",
                        "NMF requires non-negative prepared values.",
                        422,
                    )
            model_catalog.validate_dimensionality_reduction_input(
                estimator_id,
                n_samples=max(len(batch), components + 1),
                n_features=width,
                input_format="sparse" if sparse.issparse(prepared) else "dense",
                parameters=model.dr_contract["estimator_parameters"],
                contains_negative_values=negative,
                required_operation="transform",
            )
            if estimator_id.endswith("fast_ica") and sparse.issparse(prepared):
                prepared = prepared.toarray()
        except CompositeInferenceError:
            raise
        except Exception:
            raise CompositeInferenceError(
                "invalid_transform_input",
                "Saved preprocessing could not transform the supplied records.",
                422,
            ) from None
        try:
            transformed = model.dr.transform(prepared)
            if sparse.issparse(transformed):
                transformed = transformed.toarray()
            transformed = np.asarray(transformed)
            if transformed.shape != (len(batch), components) or not _finite(
                transformed
            ):
                raise ValueError()
        except Exception:
            raise CompositeInferenceError(
                "dr_transform_failed",
                "The reduction model returned invalid coordinates or could not transform the input.",
            ) from None
        try:
            labels = np.asarray(model.clustering.predict(transformed))
            if labels.shape != (len(batch),) or not np.issubdtype(
                labels.dtype, np.integer
            ):
                raise ValueError()
        except Exception:
            raise CompositeInferenceError(
                "clustering_prediction_failed",
                "The clustering model could not assign these coordinates.",
            ) from None
        coordinates.extend(transformed.tolist())
        assignments.extend(int(label) for label in labels)
    return CompositeInferenceResponse(
        run_id=desc.run_id,
        dr_estimator_id=desc.dr_estimator_id,
        clustering_estimator_id=desc.clustering_estimator_id,
        row_count=rows,
        component_names=desc.component_names,
        coordinates=coordinates,
        cluster_assignments=assignments,
        row_indices=list(range(rows)),
        duration_seconds=monotonic() - started,
        chunked=rows > batch_size,
        batch_size=batch_size,
        estimated_workspace_bytes=workspace(batch_size),
    )
