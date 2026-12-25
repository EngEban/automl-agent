"""Execute the explicitly ordered targetless stages in one run."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import replace

from app.core import model_catalog
from app.db import crud
from app.schemas.execution_configuration import TargetlessExecutionOptions
from app.schemas.targetless_composition import (
    ComponentSchemaProvenance,
    CompositionProvenance,
    CompositionResourceProvenance,
    MatrixDimensions,
    RowAlignmentProvenance,
    StageArtifactReferences,
    TargetlessCompositionConfiguration,
)
from app.services.clustering_core import (
    ClusteringFitConfiguration,
    clustering_input_from_dr,
    estimate_clustering_resources,
    fit_clustering,
)
from app.services.dimensionality_reduction_execution import (
    _checked_product,
    _checked_sum,
    estimate_dimensionality_reduction_resources,
    execute_dimensionality_reduction,
)
from app.services.execution_configuration import (
    validate_targetless_execution_configuration,
)
from app.services.targetless_composition_validation import composition_stage_parameters
from app.services.targetless_preparation import prepare_targetless_features

logger = logging.getLogger(__name__)


class CompositionResourceError(ValueError):
    """The combined estimated peak exceeds the configured budget."""


def resolve_composition(
    configuration: TargetlessCompositionConfiguration,
    session_id: str,
    frame,
    *,
    stored_target_column: str | None = None,
):
    """Resolve the shared features through the existing targetless validator.

    P6 leakage guard: the stored session target is excluded from the shared
    feature list (recorded on the resolved DR configuration) even when the
    composition explicitly listed it.
    """
    if configuration.session_id != str(session_id):
        raise ValueError("Composition session does not match the selected dataset.")
    dr_parameters, cluster_parameters = composition_stage_parameters(configuration)
    dr = configuration.stages[0]
    options = TargetlessExecutionOptions(
        operation_kind="targetless",
        task_type="dimensionality_reduction",
        estimator_id=dr.estimator_id,
        feature_columns=list(configuration.feature_columns),
        estimator_parameters=dr_parameters,
        preprocessing=configuration.preprocessing,
        feature_selection=configuration.feature_selection,
    )
    resolved = validate_targetless_execution_configuration(
        session_id, options, frame, stored_target_column=stored_target_column
    )
    if (
        resolved.excluded_session_target_column is None
        and configuration.excluded_session_target_column is not None
        and configuration.excluded_session_target_column
        not in resolved.feature_columns
    ):
        resolved = resolved.model_copy(
            update={
                "excluded_session_target_column": (
                    configuration.excluded_session_target_column
                )
            }
        )
    resolved = resolved.model_copy(
        update={"resource_limits": configuration.resource_limits}
    )
    return resolved, cluster_parameters


def exclude_stored_target_from_composition(configuration, stored_target_column):
    """Return the composition with the stored session target removed (P6)."""
    stored = (
        stored_target_column.strip()
        if isinstance(stored_target_column, str) and stored_target_column.strip()
        else None
    )
    if stored is None or stored not in configuration.feature_columns:
        return configuration
    remaining = tuple(
        column for column in configuration.feature_columns if column != stored
    )
    if not remaining:
        raise ValueError(
            "Targetless composition requires at least one eligible feature "
            "after excluding the stored session target column."
        )
    return TargetlessCompositionConfiguration.model_validate(
        {
            **configuration.model_dump(mode="json"),
            "feature_columns": list(remaining),
            "excluded_session_target_column": stored,
        }
    )


def _update(snapshot: CompositionProvenance, **changes) -> CompositionProvenance:
    return CompositionProvenance.model_validate({**snapshot.model_dump(), **changes})


def _stage_update(snapshot, index, **changes):
    stages = list(snapshot.stages)
    stages[index] = stages[index].model_copy(update=changes)
    return _update(snapshot, stages=stages)


def _save(db, run, snapshot):
    config = dict(run.config_json or {})
    config["composition_provenance"] = snapshot.model_dump(mode="json")
    run.config_json = config
    db.commit()


def _resource_plan(prepared, dr_spec, dr_config, cluster_config, source_extra_bytes=0):
    """Conservative phase peaks, counting the shared projection once per phase."""
    estimates = estimate_dimensionality_reduction_resources(
        dr_spec, prepared, dr_config
    )
    rows = int(prepared.output_row_count)
    features = int(dr_config.estimator_parameters["n_components"])
    projection = estimates["dr_transformed_output_estimate_bytes"]
    cluster_estimates = estimate_clustering_resources(
        cluster_config,
        rows=rows,
        features=features,
        input_bytes=projection,
    )
    pairwise = sum(cluster_estimates.values())
    metric_rows = min(
        rows,
        cluster_config.max_metric_rows,
        max(
            2,
            int(
                ((dr_config.resource_limits.max_memory_mb * 1024 * 1024 // 4) / 8)
                ** 0.5
            ),
        ),
    )
    metric = _checked_product("clustering evaluation", metric_rows, metric_rows, 8)
    cluster_spec = model_catalog.get_estimator_spec(
        cluster_config.estimator_id, task_type="clustering"
    )
    clusters = cluster_config.estimator_parameters.get("n_clusters") or rows
    centers = (
        _checked_product("clustering centers", min(rows, clusters), features, 8)
        if cluster_spec.id
        in {"clustering.kmeans", "clustering.minibatch_kmeans", "clustering.birch"}
        else 0
    )
    cluster_workspace = _checked_sum(
        "clustering workspace",
        pairwise,
        metric,
        _checked_product("clustering input workspace", projection, 2),
        _checked_product("clustering assignments", rows, 8),
        centers,
    )
    # The fitted DR model can retain training data, especially Kernel PCA.
    prepared_bytes = int(prepared.resource_usage["output_memory_bytes"])
    mapping_bytes = _checked_sum(
        "row mapping",
        sys.getsizeof(prepared.source_row_mapping),
        sum(sys.getsizeof(value) for value in prepared.source_row_mapping),
    )
    model_state = _checked_sum(
        "DR retained state",
        _checked_product(
            "DR factors", int(prepared.output_feature_count), features, 8, 4
        ),
        _checked_product("DR row factors", rows, features, 8, 2),
        estimates["dr_kernel_matrix_estimate_bytes"]
        if dr_config.estimator_parameters.get("fit_inverse_transform")
        else 0,
    )
    retained = _checked_sum(
        "retained preparation",
        source_extra_bytes,
        int(prepared.resource_usage["input_memory_bytes"]),
        prepared_bytes,
        mapping_bytes,
        model_state,
    )
    preparation_peak = _checked_sum(
        "preparation peak",
        source_extra_bytes,
        max(
            int(prepared.resource_usage["estimated_working_set_bytes"]),
            int(prepared.resource_usage["actual_working_set_estimate_bytes"]),
        ),
    )
    dr_peak = _checked_sum(
        "DR peak", source_extra_bytes, estimates["dr_total_working_set_estimate_bytes"]
    )
    clustering_peak = _checked_sum(
        "clustering peak", retained, projection, cluster_workspace
    )
    persistence_peak = _checked_sum(
        "persistence peak",
        retained,
        projection,
        centers,
        model_state,
        _checked_product("serialization mapping buffers", mapping_bytes, 3),
        _checked_product("assignment buffers", rows, 16),
        1024 * 1024,
    )
    peak = max(preparation_peak, dr_peak, clustering_peak, persistence_peak)
    budget = dr_config.resource_limits.max_memory_mb * 1024 * 1024
    if peak > budget:
        raise CompositionResourceError(
            f"Composite peak estimate {peak} bytes exceeds the {budget} byte budget."
        )
    return CompositionResourceProvenance(
        prepared_dimensions=MatrixDimensions(
            rows=rows, columns=prepared.output_feature_count
        ),
        dr_output_dimensions=MatrixDimensions(rows=rows, columns=features),
        dr_workspace_estimate_bytes=_checked_sum(
            "DR workspace",
            estimates["dr_estimator_workspace_estimate_bytes"],
            estimates["dr_kernel_matrix_estimate_bytes"],
            estimates["dr_dense_conversion_estimate_bytes"],
            estimates["dr_dense_batch_estimate_bytes"],
        ),
        clustering_workspace_estimate_bytes=cluster_workspace,
        evaluation_sample_limit=max(2, metric_rows),
        output_estimate_bytes=projection,
        mapping_estimate_bytes=mapping_bytes,
        preparation_peak_bytes=preparation_peak,
        dr_peak_bytes=dr_peak,
        clustering_peak_bytes=clustering_peak,
        persistence_peak_bytes=persistence_peak,
        peak_estimate_bytes=peak,
    )


def execute_targetless_composition(
    configuration,
    db,
    *,
    run,
    session,
    frame,
    user_id,
    checkpoint,
    progress,
    monotonic,
    utcnow,
    started_clock,
    prepare_estimator,
):
    from app.services.targetless_execution_service import (
        _bounded_clustering_summary,
        _bounded_dimensionality_reduction_statistics,
        _persist_dimensionality_reduction_artifacts,
    )
    from app.services.targetless_composition_persistence import (
        StagePublication,
        persist_clustering_stage,
    )

    snapshot = CompositionProvenance.from_configuration(configuration, str(run.id))
    publication = StagePublication(db)
    try:
        dr_config, cluster_parameters = resolve_composition(
            configuration,
            str(session.id),
            frame,
            stored_target_column=getattr(session, "target_column", None),
        )
        dr_spec = model_catalog.get_estimator_spec(
            dr_config.estimator_id, task_type="dimensionality_reduction"
        )
        cluster_spec = model_catalog.get_estimator_spec(
            configuration.stages[1].estimator_id, task_type="clustering"
        )
        cluster_config = ClusteringFitConfiguration(
            cluster_spec.id,
            cluster_parameters,
            configuration.resource_limits,
            configuration.stages[1].evaluation.max_metric_rows,
        )
        checkpoint("composition preparation")
        source_bytes = int(frame.memory_usage(index=True, deep=True).sum())
        selected_bytes = int(
            frame.loc[:, dr_config.feature_columns]
            .memory_usage(index=True, deep=True)
            .sum()
        )
        source_extra = max(0, source_bytes - selected_bytes)
        if source_bytes > dr_config.resource_limits.max_memory_mb * 1024 * 1024:
            raise CompositionResourceError(
                "Source frame exceeds the composite memory budget."
            )
        if progress:
            progress("preprocessing", 20, "Preparing shared features.")
        prepared = prepare_targetless_features(
            frame,
            dr_config,
            defer_dense_conversion=True,
            stored_target_column=getattr(session, "target_column", None),
        )
        resources = _resource_plan(
            prepared, dr_spec, dr_config, cluster_config, source_extra
        )
        snapshot = _update(
            snapshot,
            resources=resources,
            row_alignment=RowAlignmentProvenance(
                scope=prepared.source_row_scope,
                id_kind=prepared.source_row_id_kind,
                row_count=prepared.output_row_count,
            ),
        )
        snapshot = _update(
            snapshot, feature_selection=prepared.feature_selection_tracking
        )
        snapshot = _stage_update(
            snapshot, 0, input_dimensions=resources.prepared_dimensions
        )
        snapshot = snapshot.transition("dimensionality_reduction", "running", utcnow())
        _save(db, run, snapshot)
        dr = execute_dimensionality_reduction(
            dr_spec,
            prepared,
            dr_config,
            prepare_estimator=lambda: prepare_estimator(
                dr_spec, dr_config.estimator_parameters
            ),
            checkpoint=checkpoint,
            progress=progress,
            monotonic=monotonic,
        )
        # Persistence needs the fitted pipeline and metadata. The DR estimator
        # may still retain the underlying training buffer, budgeted above.
        prepared = replace(prepared, matrix=None)
        request = clustering_input_from_dr(dr, cluster_config)
        snapshot = _stage_update(
            snapshot,
            0,
            output_dimensions=MatrixDimensions(
                rows=dr.fitted_row_count, columns=dr.output_component_count
            ),
        )
        snapshot = _update(
            snapshot,
            row_alignment=RowAlignmentProvenance(
                scope=dr.source_row_scope,
                id_kind=dr.source_row_id_kind,
                row_count=dr.fitted_row_count,
                mapping_sha256=dr.source_row_mapping_sha256,
            ),
            component_schema=ComponentSchemaProvenance(
                component_count=dr.output_component_count,
                names_preview=tuple(
                    name[:200] for name in dr.output_feature_names[:50]
                ),
                names_sha256=hashlib.sha256(
                    json.dumps(
                        dr.output_feature_names,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
            ),
        )
        snapshot = snapshot.transition(
            "dimensionality_reduction", "completed", utcnow()
        )
        _save(db, run, snapshot)
        checkpoint("clustering handoff")
        snapshot = _stage_update(
            snapshot,
            1,
            input_dimensions=MatrixDimensions(
                rows=request.row_count, columns=request.feature_count
            ),
        )
        snapshot = snapshot.transition("clustering", "running", utcnow())
        _save(db, run, snapshot)
        if progress:
            progress("clustering", 65, "Fitting clustering on the DR components.")
        clustered = fit_clustering(
            request, prepare_estimator=prepare_estimator, checkpoint=checkpoint
        )
        checkpoint("stage publication")
        compact = _bounded_dimensionality_reduction_statistics(dr.estimator_statistics)
        dr_summary = {
            "fitted_row_count": dr.fitted_row_count,
            "raw_selected_feature_count": dr.raw_selected_feature_count,
            "prepared_feature_count": dr.prepared_feature_count,
            "output_component_count": dr.output_component_count,
            "input_shape": list(dr.input_shape),
            "output_shape": list(dr.output_shape),
            "output_dtype": dr.output_dtype,
            "output_feature_name_count": dr.output_component_count,
            "output_feature_names_preview": list(dr.output_feature_names[:50]),
            "source_row_scope": dr.source_row_scope,
            "source_row_id_kind": dr.source_row_id_kind,
            "source_row_mapping_sha256": dr.source_row_mapping_sha256,
            "execution_duration_seconds": dr.execution_duration_seconds,
            "estimator_statistics": compact,
            "resource_estimates": dr.resource_estimates,
        }
        dr_artifacts = _persist_dimensionality_reduction_artifacts(
            db,
            run=run,
            session=session,
            user_id=user_id,
            spec=dr_spec,
            validated=dr_config,
            frame=frame,
            prepared=prepared,
            outcome=dr,
            summary=dr_summary,
            compact_statistics=compact,
            checkpoint=checkpoint,
            publication=publication,
        )
        cluster_artifacts = persist_clustering_stage(
            db,
            publication=publication,
            run=run,
            spec=cluster_spec,
            parameters=cluster_parameters,
            outcome=clustered,
            dr_model_id=dr_artifacts["model_artifact_id"],
            dr_result_id=dr_artifacts["result_artifact_id"],
            input_dtype=dr.output_dtype,
            checkpoint=checkpoint,
        )
        snapshot = _stage_update(
            snapshot,
            0,
            artifacts=StageArtifactReferences(
                model_artifact_id=dr_artifacts["model_artifact_id"],
                result_artifact_id=dr_artifacts["result_artifact_id"],
            ),
        )
        snapshot = _stage_update(
            snapshot,
            1,
            output_dimensions=MatrixDimensions(rows=request.row_count, columns=1),
            artifacts=StageArtifactReferences(
                model_artifact_id=cluster_artifacts["model_artifact_id"],
                result_artifact_id=cluster_artifacts["result_artifact_id"],
            ),
        )
        completed_snapshot = snapshot.transition("clustering", "completed", utcnow())
        summary = _bounded_clustering_summary(clustered.evaluation)
        from app.services.targetless_execution_service import _artifact_directory
        from app.services.targetless_report_service import (
            register_composition_deliverables,
        )

        deliverables = register_composition_deliverables(
            db,
            run=run,
            session=session,
            configuration=configuration,
            dr_configuration=dr_config,
            clustering_parameters=cluster_parameters,
            prepared=prepared,
            dr_outcome=dr,
            clustering_summary=summary,
            warnings=[*prepared.warnings, *clustered.warnings],
            output_directory=_artifact_directory(str(session.id), str(run.id)),
            publication=publication,
        )
        result = {
            "operation_kind": "targetless",
            "task_type": "clustering",
            "estimator_id": cluster_spec.id,
            "estimator_name": cluster_spec.display_name,
            "input_row_count": prepared.input_row_count,
            "processed_row_count": request.row_count,
            "input_feature_count": prepared.input_feature_count,
            "output_feature_count": request.feature_count,
            "output_scope": "fitted_rows",
            "supported_operations": sorted(
                set(
                    model_catalog.operation_capabilities(
                        cluster_spec, cluster_parameters
                    )["training_operations"]
                )
                | set(
                    model_catalog.operation_capabilities(
                        cluster_spec, cluster_parameters
                    )["new_row_operations"]
                )
            ),
            "executed_operations": list(clustered.executed_operations),
            "warnings": [
                str(value)[:400]
                for value in (
                    *prepared.warnings,
                    *clustered.warnings,
                    *deliverables["warnings"],
                )[:100]
            ],
            "output_summary": {
                "fit_predict": {
                    "shape": [request.row_count],
                    "dtype": str(clustered.assignments.dtype),
                    "unique_value_count": len(
                        clustered.evaluation["cluster_size_distribution"]
                    ),
                }
            },
            "clustering_summary": summary,
            "effective_parameters": cluster_parameters,
            "resource_usage": {
                "composite_peak_estimate_bytes": resources.peak_estimate_bytes
            },
            "execution_metadata": {
                "source_row_scope": dr.source_row_scope,
                "source_row_id_kind": dr.source_row_id_kind,
                "duration_seconds": max(0.0, monotonic() - started_clock),
                "feature_selection": prepared.feature_selection_tracking,
                "report_artifact_id": deliverables["report_artifact_id"],
                "notebook_artifact_id": deliverables["notebook_artifact_id"],
            },
            "artifact_id": cluster_artifacts["model_artifact_id"],
            **{
                key: cluster_artifacts[key]
                for key in ("model_artifact_id", "result_artifact_id")
            },
        }
        checkpoint("composition publication")
        config = dict(run.config_json or {})
        config["composition_provenance"] = completed_snapshot.model_dump(mode="json")
        config["targetless_result"] = result
        run.config_json = config
        publication.commit()
        return result
    except Exception as exc:
        publication.rollback()
        run = crud.get_run(db, str(snapshot.run_id))
        from app.services.core_execution_service import OperationCancelled

        status = "cancelled" if isinstance(exc, OperationCancelled) else "failed"
        if snapshot.stages[0].status in {"pending", "running"}:
            if snapshot.stages[0].status == "pending" and status == "failed":
                snapshot = snapshot.transition(
                    "dimensionality_reduction", "running", utcnow()
                )
            snapshot = snapshot.transition("dimensionality_reduction", status, utcnow())
        elif snapshot.stages[1].status in {"pending", "running"}:
            if snapshot.stages[1].status == "pending" and status == "failed":
                snapshot = snapshot.transition("clustering", "running", utcnow())
            snapshot = snapshot.transition("clustering", status, utcnow())
        # A rolled-back attempt must never retain references to unpublished files.
        for index in range(2):
            snapshot = _stage_update(
                snapshot, index, artifacts=StageArtifactReferences()
            )
        if run is not None:
            try:
                config = dict(run.config_json or {})
                config["composition_failure"] = {
                    "error_type": type(exc).__name__[:100],
                    "stage": "dimensionality_reduction"
                    if snapshot.stages[0].status in {"failed", "cancelled"}
                    else "clustering",
                }
                run.config_json = config
                _save(db, run, snapshot)
            except Exception:
                db.rollback()
                logger.exception("Could not save composite failure state")
        raise
