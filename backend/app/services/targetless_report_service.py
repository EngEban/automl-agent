"""Register bounded clustering reports and reproducibility notebooks."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.core import code_generator, report_generator
from app.core.model_catalog import EstimatorSpec
from app.core.preprocessing import normalize_preprocessing_config
from app.db import crud
from app.db.models import Artifact, AnalysisRun, Session as DatasetSession
from app.schemas.execution_configuration import TargetlessExecutionConfiguration
from app.services.targetless_preparation import TargetlessFeaturePreparationResult

logger = logging.getLogger(__name__)


def register_dimensionality_reduction_deliverables(
    db: DBSession,
    *,
    run: AnalysisRun,
    session: DatasetSession,
    configuration: TargetlessExecutionConfiguration,
    estimator_spec: EstimatorSpec,
    model_manifest: dict[str, Any],
    prepared: TargetlessFeaturePreparationResult,
    outcome: Any,
    resource_usage: dict[str, int | float],
    duration_seconds: float,
    output_directory: Path,
) -> dict[str, Any]:
    """Attach DR deliverables to the run already resolved by targetless execution."""
    from app.services.dimensionality_reduction_visualization import diagnostic_view, report_component_preview, report_scatter

    contract = model_manifest["dimensionality_reduction"]
    preprocessing = normalize_preprocessing_config(configuration.preprocessing)
    fitted_preprocessor = prepared.fitted_pipeline.named_steps.get("preprocessor")
    preprocessing["effective_numeric_scaling"] = bool(getattr(fitted_preprocessor, "effective_scale_numeric_", False))
    preprocessing["effective_nonnegative_scaling"] = bool(getattr(fitted_preprocessor, "effective_nonnegative_numeric_", False))
    preprocessing["representation"] = prepared.representation
    preprocessing["prepared_dtype"] = str(prepared.matrix.dtype)
    preprocessing["feature_selection"] = (
        configuration.feature_selection.model_dump(mode="json") if configuration.feature_selection is not None else None
    )
    preprocessing["feature_selection_tracking"] = prepared.feature_selection_tracking
    preprocessing["dropped_features"] = [dict(item) for item in prepared.dropped_features[:30]]
    preprocessing["dropped_features_total_count"] = len(prepared.dropped_features)
    preprocessing["dropped_features_truncated_count"] = max(
        0, len(prepared.dropped_features) - 30
    )
    metadata = {
        "run_id": str(run.id),
        "operation_kind": "targetless",
        "task_type": "dimensionality_reduction",
        "estimator_id": estimator_spec.id,
        "feature_schema": dict(list(contract["input_feature_schema"].items())[:100]),
        "manifest_schema_version": 3,
        "output_scope": "fitted_rows",
        "source_row_scope": prepared.source_row_scope,
        "source_row_id_kind": prepared.source_row_id_kind,
        "source_row_mapping_sha256": outcome.source_row_mapping_sha256,
        "dependency_versions": model_manifest.get("dependency_versions", {}),
        "dependency_compatibility": "verified",
        "processed_row_count": int(prepared.output_row_count),
        "feature_selection_tracking": prepared.feature_selection_tracking,
    }
    report_payload = {
        "dataset_name": str(session.name or "Dataset"),
        "status": "succeeded",
        "overview": {
            "fitted_rows": outcome.fitted_row_count,
            "raw_features": outcome.raw_selected_feature_count,
            "prepared_features": outcome.prepared_feature_count,
            "components": outcome.output_component_count,
            "input_shape": list(outcome.input_shape),
            "output_shape": list(outcome.output_shape),
            "source_row_scope": outcome.source_row_scope,
        },
        "estimator": {"display_name": estimator_spec.display_name, "estimator_id": estimator_spec.id,
                      "parameters": dict(configuration.estimator_parameters)},
        "input_features": list(prepared.resolved_input_columns[:100]),
        "input_schema": dict(list(contract["input_feature_schema"].items())[:100]),
        "input_truncated": len(prepared.resolved_input_columns) > 100,
        "prepared_features": list(prepared.output_feature_names[:100]),
        "prepared_truncated": len(prepared.output_feature_names) > 100,
        "preprocessing": preprocessing,
        "nonnegative": getattr(configuration.preprocessing, "nonnegative_transform", None) == "minmax",
        "duration_seconds": duration_seconds,
        "resources": dict(list(resource_usage.items())[:40]),
        "warnings": [str(value)[:400] for value in (*prepared.warnings, *outcome.warnings, *outcome.resource_warnings)[:20]],
    }
    warnings: list[str] = []
    report_id = notebook_id = None
    try:
        report_payload["diagnostic"] = diagnostic_view(estimator_spec.id, outcome.estimator_statistics)
        report_payload["component_preview"] = report_component_preview(estimator_spec.id, outcome.estimator, prepared.output_feature_names)
        report_payload["plot"] = report_scatter(outcome.transformed_values, outcome.source_row_mapping, outcome.output_feature_names)
        pdf_path, html_path = report_generator.generate_dimensionality_reduction_report(str(run.id), report_payload)
        with db.begin_nested():
            artifact = Artifact(session_id=str(session.id), artifact_type="report", file_path=str(pdf_path or html_path), meta={
                **metadata, "artifact_kind": "dimensionality_reduction_report",
                "report_type": "dimensionality_reduction", "generator": "melyron.targetless.dimensionality_reduction",
                "generation_status": "success" if pdf_path is not None else "html_only", "pdf_available": pdf_path is not None, "html_path": str(html_path),
            })
            db.add(artifact)
            db.flush()
            report_id = str(artifact.id)
        if pdf_path is None:
            warnings.append("Dimensionality reduction report PDF was unavailable; the HTML report is available.")
    except Exception:
        logger.exception("Could not generate/register dimensionality reduction report for run %s", run.id)
        warnings.append("Dimensionality reduction report generation failed; the fitted result remains available.")
    try:
        notebook_path = code_generator.generate_dimensionality_reduction_notebook(
            session_id=str(session.id), dataset_name=str(session.name or "dataset"), configuration=configuration,
            model_manifest=model_manifest, source_row_scope=prepared.source_row_scope,
            source_row_count=prepared.original_source_row_count, processed_row_count=prepared.output_row_count,
            source_row_mapping_sha256=outcome.source_row_mapping_sha256, output_dir=output_directory,
            feature_selection_tracking=prepared.feature_selection_tracking,
        )
        with db.begin_nested():
            artifact = Artifact(session_id=str(session.id), artifact_type="notebook", file_path=str(notebook_path), meta={
                **metadata, "artifact_kind": "dimensionality_reduction_reproduction_notebook",
                "generator": "melyron.targetless.dimensionality_reduction", "generation_status": "success",
            })
            db.add(artifact)
            db.flush()
            notebook_id = str(artifact.id)
    except Exception:
        logger.exception("Could not generate/register dimensionality reduction notebook for run %s", run.id)
        warnings.append("Dimensionality reduction notebook generation failed; the fitted result remains available.")
    return {"report_artifact_id": report_id, "notebook_artifact_id": notebook_id, "warnings": warnings}


def source_row_mapping_sha256(mapping: tuple[Any, ...]) -> str:
    serialized = json.dumps(
        list(mapping), ensure_ascii=False, separators=(",", ":"), default=str
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _bounded_feature_names(values: tuple[str, ...], limit: int = 100) -> list[str]:
    return [str(value)[:200] for value in values[:limit]]


def register_clustering_deliverables(
    db: DBSession,
    *,
    run_id: str,
    session_id: str,
    user_id: str,
    configuration: TargetlessExecutionConfiguration,
    estimator_spec: EstimatorSpec,
    estimator: Any,
    model_manifest: dict[str, Any],
    frame: pd.DataFrame,
    prepared: TargetlessFeaturePreparationResult,
    clustering_evaluation: dict[str, Any],
    clustering_summary: dict[str, Any],
    resource_usage: dict[str, int | float],
    duration_seconds: float,
    output_directory: Path,
    source_mapping_digest: str,
) -> dict[str, Any]:
    """Create report/notebook files only after confirming run ownership.

    File paths remain in the Artifact table for the existing owner-scoped
    download routes. This function never serializes row-level outputs into
    relational JSON.
    """
    if configuration.task_type != "clustering":
        return {"warnings": []}

    run: AnalysisRun | None = crud.get_run(db, run_id)
    session: DatasetSession | None = crud.get_session(db, session_id)
    if (
        run is None
        or session is None
        or str(run.session_id) != str(session_id)
        or str(run.requested_by) != str(user_id)
        or str(session.user_id) != str(user_id)
    ):
        raise PermissionError("Clustering deliverable ownership does not match the run and dataset.")

    warnings: list[str] = []
    feature_columns = list(configuration.feature_columns)
    loading_metadata = frame.attrs.get("loading_metadata")
    loading_metadata = loading_metadata if isinstance(loading_metadata, dict) else {}
    source_row_count = prepared.original_source_row_count
    if source_row_count is None:
        source_row_count = int(loading_metadata.get("original_row_count", len(frame)))
    # Avoid allocating a second full-frame duplicate mask in this report path;
    # duplicate rows are retained and source mapping remains authoritative.
    missing_values = sum(int(frame[column].isna().sum()) for column in feature_columns)
    selected_names = _bounded_feature_names(prepared.resolved_input_columns)
    preprocessing_configuration = normalize_preprocessing_config(configuration.preprocessing)
    fitted_preprocessor = prepared.fitted_pipeline.named_steps.get("preprocessor")
    preprocessing_configuration["effective_numeric_scaling"] = (
        "standard_scaler"
        if bool(getattr(fitted_preprocessor, "effective_scale_numeric_", False))
        else "none"
    )
    preprocessing_configuration["effective_nonnegative_scaling"] = bool(
        getattr(fitted_preprocessor, "effective_nonnegative_numeric_", False)
    )
    input_feature_schema = {
        str(column)[:200]: str(frame[column].dtype)[:80]
        for column in feature_columns[:100]
    }
    supported_operations = sorted(
        set(model_manifest.get("training_operations", []))
        | set(model_manifest.get("new_row_operations", []))
        | set(model_manifest.get("fitted_dataset_outputs", []))
    )[:10]
    common_metadata = {
        "run_id": str(run.id),
        "artifact_kind": None,
        "operation_kind": "targetless",
        "task_type": "clustering",
        "estimator_id": estimator_spec.id,
        "feature_schema": input_feature_schema,
        "feature_schema_truncated": len(feature_columns) > len(input_feature_schema),
        "model_manifest": model_manifest,
        "supported_operations": supported_operations,
        "output_semantics": dict(list(model_manifest.get("output_semantics", {}).items())[:10]),
        "output_scope": "fitted_rows",
        "source_row_scope": prepared.source_row_scope,
        "source_row_id_kind": prepared.source_row_id_kind,
        "source_row_count": int(source_row_count),
        "source_row_mapping_sha256": source_mapping_digest,
        "manifest_schema_version": model_manifest.get("manifest_schema_version"),
        "dependency_versions": model_manifest.get("dependency_versions", {}),
        "dependency_compatibility": "verified",
        "reproducibility": "requires_exact_manifest_dependencies_and_matching_source_row_mapping",
        "feature_selection_tracking": prepared.feature_selection_tracking,
    }
    report_payload = {
        "dataset_name": Path(str(session.name or "Dataset").replace("\\", "/")).name,
        "dataset": {
            "input_rows": int(prepared.input_row_count),
            "processed_rows": int(prepared.output_row_count),
            "input_columns": int(frame.shape[1]),
            "selected_features": selected_names,
            "selected_features_truncated": len(prepared.resolved_input_columns) > len(selected_names),
            "selected_feature_count": int(prepared.input_feature_count),
            "missing_values": missing_values,
            "duplicate_rows": None,
            "source_row_scope": prepared.source_row_scope,
            "source_row_count": int(source_row_count),
        },
        "estimator": {
            "display_name": estimator_spec.display_name,
            "estimator_id": estimator_spec.id,
            "parameters": dict(configuration.estimator_parameters),
        },
        "clustering": clustering_summary,
        "preprocessing": {
            "method": "Melyron IntelligentPreprocessor",
            "configuration": preprocessing_configuration,
            "representation": prepared.representation,
            "output_feature_count": int(prepared.output_feature_count),
            "feature_selection": (
                configuration.feature_selection.model_dump(mode="json")
                if configuration.feature_selection is not None
                else None
            ),
            "dropped_features": list(prepared.dropped_features[:30]),
            "dropped_features_total_count": len(prepared.dropped_features),
            "dropped_features_truncated_count": max(
                0, len(prepared.dropped_features) - 30
            ),
            "feature_selection_tracking": prepared.feature_selection_tracking,
        },
        "center_summary": {
            "available": getattr(estimator, "cluster_centers_", None) is not None
            or getattr(estimator, "subcluster_centers_", None) is not None,
            "count": int(
                getattr(estimator, "cluster_centers_", None).shape[0]
                if getattr(estimator, "cluster_centers_", None) is not None
                else getattr(estimator, "subcluster_centers_", None).shape[0]
                if getattr(estimator, "subcluster_centers_", None) is not None
                else 0
            ),
            "dimensions": int(prepared.output_feature_count),
        },
        "duration_seconds": round(max(0.0, float(duration_seconds)), 6),
        "resources": dict(list(resource_usage.items())[:30]),
        "warnings": [str(item)[:400] for item in [*prepared.warnings, *clustering_evaluation.get("warnings", [])][:20]],
        "limitations": [
            "Cluster assignments are fitted-row outputs and do not imply new-row prediction support.",
            "Cluster labels are arbitrary identifiers; compare partitions using the recorded feature and estimator settings.",
        ],
    }

    report_artifact: Artifact | None = None
    pdf_path: Path | None = None
    html_path: Path | None = None
    try:
        pdf_path, html_path = report_generator.generate_clustering_report(run_id, report_payload)
        report_root = Path(settings.STORAGE_DIR).resolve()
        for candidate in (pdf_path, html_path):
            if candidate is not None:
                candidate.resolve().relative_to(report_root)
        report_artifact = Artifact(
            session_id=str(session.id),
            artifact_type="report",
            file_path=str(pdf_path or html_path),
            meta={
                **common_metadata,
                "artifact_kind": "clustering_report",
                "report_type": "clustering",
                "generator": "melyron.targetless.clustering",
                "generation_status": (
                    "success" if pdf_path is not None else "html_only"
                ),
                "pdf_available": pdf_path is not None,
                "html_path": str(html_path),
                "processed_row_count": int(prepared.output_row_count),
            },
        )
        db.add(report_artifact)
        db.flush()
        if pdf_path is None:
            warnings.append("Clustering report PDF rendering was unavailable; the HTML report is available.")
    except Exception:
        logger.exception("Could not generate/register clustering report for run %s", run_id)
        warnings.append("Clustering report generation failed; review worker logs or rerun the clustering task.")

    notebook_artifact: Artifact | None = None
    try:
        notebook_path = code_generator.generate_clustering_notebook(
            session_id=str(session.id),
            dataset_name=str(session.name or "dataset"),
            configuration=configuration,
            model_manifest=model_manifest,
            source_row_scope=prepared.source_row_scope,
            source_row_count=int(source_row_count),
            processed_row_count=int(prepared.output_row_count),
            source_row_mapping_sha256=source_mapping_digest,
            metric_sample_rows=int(clustering_summary.get("metric_sample_rows", 0)),
            output_dir=output_directory,
            feature_selection_tracking=prepared.feature_selection_tracking,
        )
        notebook_path.resolve().relative_to(Path(settings.STORAGE_DIR).resolve())
        notebook_artifact = Artifact(
            session_id=str(session.id),
            artifact_type="notebook",
            file_path=str(notebook_path),
            meta={
                **common_metadata,
                "artifact_kind": "clustering_reproduction_notebook",
                "generator": "melyron.targetless.clustering",
                "generation_status": "success",
                "processed_row_count": int(prepared.output_row_count),
            },
        )
        db.add(notebook_artifact)
        db.flush()
    except Exception:
        logger.exception("Could not generate/register clustering notebook for run %s", run_id)
        warnings.append("Clustering reproduction notebook generation failed; review worker logs.")

    return {
        "report_artifact_id": str(report_artifact.id) if report_artifact is not None else None,
        "notebook_artifact_id": str(notebook_artifact.id) if notebook_artifact is not None else None,
        "warnings": warnings,
    }


def register_anomaly_deliverables(
    db: DBSession,
    *,
    run_id: str,
    session_id: str,
    user_id: str,
    configuration: TargetlessExecutionConfiguration,
    estimator_spec: EstimatorSpec,
    estimator: Any,
    model_manifest: dict[str, Any],
    frame: pd.DataFrame,
    prepared: TargetlessFeaturePreparationResult,
    anomaly_summary: dict[str, Any],
    resource_usage: dict[str, int | float],
    duration_seconds: float,
    output_directory: Path,
    source_mapping_digest: str,
) -> dict[str, Any]:
    """Register anomaly deliverables in the existing report/notebook pipeline."""
    if configuration.task_type != "anomaly_detection":
        return {"warnings": []}
    run: AnalysisRun | None = crud.get_run(db, run_id)
    session: DatasetSession | None = crud.get_session(db, session_id)
    if (
        run is None
        or session is None
        or str(run.session_id) != str(session_id)
        or str(run.requested_by) != str(user_id)
        or str(session.user_id) != str(user_id)
    ):
        raise PermissionError("Anomaly deliverable ownership does not match the run and dataset.")

    feature_columns = list(configuration.feature_columns)
    loading_metadata = frame.attrs.get("loading_metadata")
    loading_metadata = loading_metadata if isinstance(loading_metadata, dict) else {}
    source_row_count = prepared.original_source_row_count
    if source_row_count is None:
        source_row_count = int(loading_metadata.get("original_row_count", len(frame)))
    missing_values = sum(int(frame[column].isna().sum()) for column in feature_columns)
    selected_names = _bounded_feature_names(prepared.resolved_input_columns)
    preprocessing_configuration = normalize_preprocessing_config(configuration.preprocessing)
    fitted_preprocessor = prepared.fitted_pipeline.named_steps.get("preprocessor")
    preprocessing_configuration["effective_numeric_scaling"] = (
        "standard_scaler" if bool(getattr(fitted_preprocessor, "effective_scale_numeric_", False)) else "none"
    )
    preprocessing_configuration["effective_nonnegative_scaling"] = bool(
        getattr(fitted_preprocessor, "effective_nonnegative_numeric_", False)
    )
    feature_schema = {str(column)[:200]: str(frame[column].dtype)[:80] for column in feature_columns[:100]}
    contract = model_manifest.get("anomaly_output_contract")
    contract = contract if isinstance(contract, dict) else {}
    supported_operations = sorted(
        set(model_manifest.get("training_operations", []))
        | set(model_manifest.get("new_row_operations", []))
        | set(model_manifest.get("fitted_dataset_outputs", []))
    )[:10]
    common_metadata = {
        "run_id": str(run.id),
        "artifact_kind": None,
        "operation_kind": "targetless",
        "task_type": "anomaly_detection",
        "estimator_id": estimator_spec.id,
        "feature_schema": feature_schema,
        "feature_schema_truncated": len(feature_columns) > len(feature_schema),
        "model_manifest": model_manifest,
        "supported_operations": supported_operations,
        "output_semantics": dict(list(model_manifest.get("output_semantics", {}).items())[:10]),
        "output_scope": "fitted_rows" if anomaly_summary.get("fitted_row_outputs_available") is True else None,
        "source_row_scope": prepared.source_row_scope,
        "source_row_id_kind": prepared.source_row_id_kind,
        "source_row_count": int(source_row_count),
        "source_row_mapping_sha256": source_mapping_digest,
        "manifest_schema_version": model_manifest.get("manifest_schema_version"),
        "dependency_versions": model_manifest.get("dependency_versions", {}),
        "dependency_compatibility": "verified",
        "anomaly_output_contract": contract,
        "anomaly_summary": dict(anomaly_summary),
        "effective_parameters": dict(configuration.estimator_parameters),
        "threshold": dict(anomaly_summary.get("threshold", {})),
        "raw_score_method": anomaly_summary.get("raw_score_method"),
        "raw_score_direction": anomaly_summary.get("raw_score_direction"),
        "reproducibility": "requires_exact_manifest_dependencies_and_matching_source_row_mapping",
        "feature_selection_tracking": prepared.feature_selection_tracking,
    }
    preprocessing = {
        "method": "Melyron IntelligentPreprocessor",
        "configuration": preprocessing_configuration,
        "representation": prepared.representation,
        "output_feature_count": int(prepared.output_feature_count),
        "feature_selection": (
            configuration.feature_selection.model_dump(mode="json")
            if configuration.feature_selection is not None else None
        ),
        "dropped_features": list(prepared.dropped_features[:30]),
        "dropped_features_total_count": len(prepared.dropped_features),
        "dropped_features_truncated_count": max(
            0, len(prepared.dropped_features) - 30
        ),
        "feature_selection_tracking": prepared.feature_selection_tracking,
    }
    evaluation = anomaly_summary.get("external_evaluation")
    evaluation = evaluation if isinstance(evaluation, dict) else None
    report_payload = {
        "dataset_name": Path(str(session.name or "Dataset").replace("\\", "/")).name,
        "dataset": {
            "input_rows": int(prepared.input_row_count),
            "processed_rows": int(prepared.output_row_count),
            "input_columns": int(frame.shape[1]),
            "selected_features": selected_names,
            "selected_features_truncated": len(prepared.resolved_input_columns) > len(selected_names),
            "selected_feature_count": int(prepared.input_feature_count),
            "missing_values": missing_values,
            "source_row_scope": prepared.source_row_scope,
            "source_row_count": int(source_row_count),
        },
        "estimator": {
            "display_name": estimator_spec.display_name,
            "estimator_id": estimator_spec.id,
            "parameters": dict(configuration.estimator_parameters),
        },
        "preprocessing": preprocessing,
        "anomaly": {
            "processed_rows": anomaly_summary.get("processed_rows"),
            "detected_anomaly_count": anomaly_summary.get("detected_anomaly_count"),
            "inlier_count": anomaly_summary.get("inlier_count"),
            "anomaly_percentage": anomaly_summary.get("anomaly_percentage"),
            "normal_anomalous_distribution": anomaly_summary.get("normal_anomalous_distribution"),
            "raw_score_method": anomaly_summary.get("raw_score_method"),
            "raw_score_direction": anomaly_summary.get("raw_score_direction"),
            "raw_score_summary": anomaly_summary.get("raw_score_summary"),
            "score_quantiles": anomaly_summary.get("anomaly_score_quantiles"),
            "threshold": anomaly_summary.get("threshold"),
            "diagnostics": anomaly_summary.get("diagnostics"),
            "fitted_row_outputs_available": anomaly_summary.get("fitted_row_outputs_available"),
            "novelty": contract.get("novelty"),
            "external_evaluation": evaluation,
            "evaluation_target_column": configuration.evaluation_target_column,
            "evaluation_anomaly_label_value": configuration.evaluation_anomaly_label_value,
        },
        "new_row_operations": list(model_manifest.get("new_row_operations", [])),
        "duration_seconds": round(max(0.0, float(duration_seconds)), 6),
        "resources": dict(list(resource_usage.items())[:40]),
        "warnings": [str(item)[:400] for item in [*prepared.warnings, *anomaly_summary.get("warnings", [])][:20]],
        "limitations": [
            "Normalized anomaly scores are not probabilities and are not directly comparable across estimator families.",
            "Optional evaluation uses fitted-row outputs and is in-sample; it is not independent test-set performance.",
            "Threshold information describes the selected estimator score method and does not calibrate a probability.",
        ],
    }
    warnings: list[str] = []
    report_artifact: Artifact | None = None
    pdf_path: Path | None = None
    html_path: Path | None = None
    try:
        pdf_path, html_path = report_generator.generate_anomaly_report(run_id, report_payload)
        storage_root = Path(settings.STORAGE_DIR).resolve()
        for candidate in (pdf_path, html_path):
            if candidate is not None:
                candidate.resolve().relative_to(storage_root)
        report_artifact = Artifact(
            session_id=str(session.id),
            artifact_type="report",
            file_path=str(pdf_path or html_path),
            meta={
                **common_metadata,
                "artifact_kind": "anomaly_report",
                "report_type": "anomaly_detection",
                "generator": "melyron.targetless.anomaly_detection",
                "generation_status": (
                    "success" if pdf_path is not None else "html_only"
                ),
                "pdf_available": pdf_path is not None,
                "html_path": str(html_path),
                "processed_row_count": int(prepared.output_row_count),
            },
        )
        db.add(report_artifact)
        db.flush()
        if pdf_path is None:
            warnings.append("Anomaly report PDF rendering was unavailable; the HTML report is available.")
    except Exception:
        logger.exception("Could not generate/register anomaly report for run %s", run_id)
        warnings.append("Anomaly report generation failed; review worker logs or rerun the targetless task.")

    notebook_artifact: Artifact | None = None
    try:
        notebook_path = code_generator.generate_anomaly_notebook(
            session_id=str(session.id),
            dataset_name=str(session.name or "dataset"),
            configuration=configuration,
            model_manifest=model_manifest,
            source_row_scope=prepared.source_row_scope,
            source_row_count=int(source_row_count),
            processed_row_count=int(prepared.output_row_count),
            source_row_mapping_sha256=source_mapping_digest,
            output_dir=output_directory,
            feature_selection_tracking=prepared.feature_selection_tracking,
        )
        notebook_path.resolve().relative_to(Path(settings.STORAGE_DIR).resolve())
        notebook_artifact = Artifact(
            session_id=str(session.id),
            artifact_type="notebook",
            file_path=str(notebook_path),
            meta={
                **common_metadata,
                "artifact_kind": "anomaly_reproduction_notebook",
                "generator": "melyron.targetless.anomaly_detection",
                "generation_status": "success",
                "processed_row_count": int(prepared.output_row_count),
            },
        )
        db.add(notebook_artifact)
        db.flush()
    except Exception:
        logger.exception("Could not generate/register anomaly notebook for run %s", run_id)
        warnings.append("Anomaly reproduction notebook generation failed; review worker logs.")
    return {
        "report_artifact_id": str(report_artifact.id) if report_artifact is not None else None,
        "notebook_artifact_id": str(notebook_artifact.id) if notebook_artifact is not None else None,
        "warnings": warnings,
    }



def register_composition_deliverables(
    db: DBSession,
    *,
    run: AnalysisRun,
    session: DatasetSession,
    configuration: Any,
    dr_configuration: TargetlessExecutionConfiguration,
    clustering_parameters: dict[str, Any],
    prepared: TargetlessFeaturePreparationResult,
    dr_outcome: Any,
    clustering_summary: dict[str, Any],
    warnings: list[str],
    output_directory: Path,
    publication: Any | None = None,
) -> dict[str, Any]:
    """Register composite report/notebook artifacts (P6).

    Generation failures degrade to recorded warnings; the fitted stage
    artifacts remain authoritative, matching the single-task deliverables.
    """
    selected_names = _bounded_feature_names(prepared.resolved_input_columns)
    metadata = {
        "run_id": str(run.id),
        "operation_kind": "targetless_composition",
        "task_type": "targetless_composition",
        "estimator_id": configuration.stages[1].estimator_id,
        "dr_estimator_id": configuration.stages[0].estimator_id,
        "source_row_scope": prepared.source_row_scope,
        "source_row_id_kind": prepared.source_row_id_kind,
        "source_row_mapping_sha256": dr_outcome.source_row_mapping_sha256,
        "processed_row_count": int(prepared.output_row_count),
        "feature_selection_tracking": prepared.feature_selection_tracking,
        "feature_selection": (
            configuration.feature_selection.model_dump(mode="json")
            if configuration.feature_selection is not None
            else None
        ),
        "excluded_session_target_column": (
            dr_configuration.excluded_session_target_column
            or configuration.excluded_session_target_column
        ),
    }
    report_payload = {
        "dataset_name": str(session.name or "Dataset"),
        "dataset": {
            "processed_rows": int(prepared.output_row_count),
            "source_row_scope": prepared.source_row_scope,
            "selected_features": selected_names,
            "selected_features_truncated": len(prepared.resolved_input_columns)
            > len(selected_names),
            "input_feature_count": int(prepared.input_feature_count),
            "prepared_feature_count": int(prepared.output_feature_count),
            "component_count": int(dr_outcome.output_component_count),
            "component_names": list(dr_outcome.output_feature_names[:50]),
        },
        "dimensionality_reduction": {
            "estimator_id": configuration.stages[0].estimator_id,
            "parameters": dict(dr_configuration.estimator_parameters),
        },
        "clustering_estimator": {
            "estimator_id": configuration.stages[1].estimator_id,
            "parameters": dict(clustering_parameters),
        },
        "clustering": clustering_summary,
        "feature_selection_tracking": prepared.feature_selection_tracking,
        "warnings": [str(item)[:400] for item in warnings[:20]],
    }
    deliverable_warnings: list[str] = []
    report_id = notebook_id = None
    try:
        pdf_path, html_path = report_generator.generate_composition_report(
            str(run.id), report_payload
        )
        if publication is not None:
            publication.track(
                *[path for path in (pdf_path, html_path) if path is not None]
            )
        with db.begin_nested():
            artifact = Artifact(
                session_id=str(session.id),
                artifact_type="report",
                file_path=str(pdf_path or html_path),
                meta={
                    **metadata,
                    "artifact_kind": "composition_report",
                    "report_type": "targetless_composition",
                    "generator": "melyron.targetless.composition",
                    "generation_status": (
                        "success" if pdf_path is not None else "html_only"
                    ),
                    "pdf_available": pdf_path is not None,
                    "html_path": str(html_path),
                },
            )
            db.add(artifact)
            db.flush()
            report_id = str(artifact.id)
        if pdf_path is None:
            deliverable_warnings.append(
                "Composite report PDF was unavailable; the HTML report is available."
            )
    except Exception:
        logger.exception("Could not generate/register composite report for run %s", run.id)
        deliverable_warnings.append(
            "Composite report generation failed; the fitted result remains available."
        )
    try:
        notebook_path = code_generator.generate_composition_notebook(
            session_id=str(session.id),
            dataset_name=str(session.name or "dataset"),
            configuration=configuration,
            feature_selection_tracking=prepared.feature_selection_tracking,
            source_row_scope=prepared.source_row_scope,
            processed_row_count=int(prepared.output_row_count),
            source_row_mapping_sha256=dr_outcome.source_row_mapping_sha256,
            output_dir=output_directory,
        )
        if publication is not None:
            publication.track(notebook_path)
        with db.begin_nested():
            artifact = Artifact(
                session_id=str(session.id),
                artifact_type="notebook",
                file_path=str(notebook_path),
                meta={
                    **metadata,
                    "artifact_kind": "composition_reproduction_notebook",
                    "generator": "melyron.targetless.composition",
                    "generation_status": "success",
                },
            )
            db.add(artifact)
            db.flush()
            notebook_id = str(artifact.id)
    except Exception:
        logger.exception(
            "Could not generate/register composite notebook for run %s", run.id
        )
        deliverable_warnings.append(
            "Composite reproduction notebook generation failed; the fitted "
            "result remains available."
        )
    return {
        "report_artifact_id": report_id,
        "notebook_artifact_id": notebook_id,
        "warnings": deliverable_warnings,
    }
