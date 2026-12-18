"""Bounded projections of recorded composite runs and their associated artifacts."""
from __future__ import annotations

from app.schemas.targetless_composition import CompositionProvenance
from app.core import model_catalog
from app.services.targetless_artifacts import project_targetless_metadata


def composition_snapshot(config, run_id, session_id):
    if not isinstance(config, dict):
        return None
    try:
        snapshot = CompositionProvenance.model_validate(config.get("composition_provenance"))
    except (TypeError, ValueError):
        return None
    return snapshot if snapshot.run_id == str(run_id) and snapshot.session_id == str(session_id) else None


def composition_summary(config, run_id, session_id, run_status, artifacts, attachments):
    snapshot = composition_snapshot(config, run_id, session_id)
    if snapshot is None:
        return None
    result = config.get("targetless_result")
    result = result if isinstance(result, dict) else {}
    stages = []
    models = []
    for stage in snapshot.stages:
        refs = stage.artifacts
        model = artifacts.get(refs.model_artifact_id)
        outcome = artifacts.get(refs.result_artifact_id)
        valid = bool(
            model and outcome and str(model.session_id) == str(session_id)
            and str(outcome.session_id) == str(session_id)
            and model.artifact_type == "targetless_model" and outcome.artifact_type == "targetless_result"
        )
        if valid:
            mm, rm = model.meta or {}, outcome.meta or {}
            valid = (
                mm.get("run_id") == str(run_id) == rm.get("run_id")
                and mm.get("task_type") == stage.stage == rm.get("task_type")
                and mm.get("estimator_id") == stage.estimator_id == rm.get("estimator_id")
                and mm.get("result_artifact_id") == str(outcome.id)
                and rm.get("model_artifact_id") == str(model.id)
                and isinstance(mm.get("model_manifest"), dict)
                and mm.get("model_manifest") == rm.get("model_manifest")
            )
        projection = project_targetless_metadata(model) if valid else None
        if valid and projection:
            if stage.stage == "clustering":
                link = (model.meta or {}).get("targetless_metadata", {}).get("composition") or {}
                valid = (link.get("input_model_artifact_id") == snapshot.stages[0].artifacts.model_artifact_id
                         and link.get("input_result_artifact_id") == snapshot.stages[0].artifacts.result_artifact_id)
        models.append(projection if valid else None)
        stages.append({
            "stage": stage.stage, "estimator_id": stage.estimator_id, "status": stage.status,
            "input_dimensions": stage.input_dimensions.model_dump() if stage.input_dimensions else None,
            "output_dimensions": stage.output_dimensions.model_dump() if stage.output_dimensions else None,
            "artifacts": refs.model_dump(), "artifacts_available": bool(valid and projection),
        })
    dr, cluster = models
    dr_ops = (dr or {}).get("new_row_operations", [])
    cluster_ops = (cluster or {}).get("new_row_operations", [])
    compatible = bool(dr and cluster and dr.get("dependency_compatibility") == "verified"
                      and cluster.get("dependency_compatibility") == "verified")
    dependency_states = {(model or {}).get("dependency_compatibility", "unavailable") for model in models}
    dependency_state = ("incompatible" if "incompatible" in dependency_states
                        else "verified" if compatible else "unavailable")
    for stage, operations in zip(snapshot.stages, (dr_ops, cluster_ops), strict=True):
        spec = model_catalog.get_estimator_spec(stage.estimator_id, task_type=stage.stage)
        declared = model_catalog.supported_methods_for(spec, stage.approved_parameters)
        operations[:] = [operation for operation in operations if operation in declared]
    preprocessing = bool(dr and (artifacts[snapshot.stages[0].artifacts.model_artifact_id].meta or {})
                         .get("model_manifest", {}).get("dimensionality_reduction", {}).get("preprocessing"))
    summary = result.get("clustering_summary")
    summary = summary if isinstance(summary, dict) else {}
    return {
        "run_id": str(run_id), "session_id": str(session_id), "status": snapshot.status, "stages": stages,
        "fitted_row_count": snapshot.row_alignment.row_count if snapshot.row_alignment else None,
        "original_feature_count": len((config.get("execution_configuration") or {}).get("feature_columns") or []),
        "prepared_dimensions": snapshot.resources.prepared_dimensions.model_dump()
        if snapshot.resources and snapshot.resources.prepared_dimensions else None,
        "component_count": snapshot.component_schema.component_count if snapshot.component_schema else None,
        "component_names": list(snapshot.component_schema.names_preview) if snapshot.component_schema else [],
        "input_schema": (dr or {}).get("feature_schema", {}),
        "input_schema_truncated": bool((dr or {}).get("feature_schema_truncated")),
        "dr_operations": dr_ops, "clustering_operations": cluster_ops,
        "dependency_compatibility": dependency_state,
        "prediction_available": bool(run_status == "succeeded" and snapshot.status == "completed"
                                     and compatible and preprocessing and "transform" in dr_ops and "predict" in cluster_ops),
        "cluster_summary": {key: summary[key] for key in ("cluster_count", "noise_count", "noise_ratio") if key in summary},
        "warnings": [str(value)[:400] for value in (result.get("warnings") or [])[:20]],
        "report_artifact_id": attachments.get("report"), "notebook_artifact_id": attachments.get("notebook"),
    }
