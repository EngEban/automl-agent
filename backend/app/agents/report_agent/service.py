"""Synchronous integration point for legacy and LangGraph report generation."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config.settings import settings
from app.db.session import SessionLocal
from app.schemas.reports import ReportMode
from app.services.provider_runtime import (
    RuntimeProvider,
    ProviderRuntimeError,
    resolve_assigned_provider,
)

logger = logging.getLogger(__name__)
_REPORT_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _metadata_path(report_id: str) -> Path:
    return settings.REPORT_DIR / f"{report_id}.report.json"


def _validate_pdf_output(pdf_path: Any) -> Path:
    path = Path(pdf_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("The standard report generator did not produce a PDF file.")
    with path.open("rb") as pdf_file:
        if pdf_file.read(5) != b"%PDF-":
            raise RuntimeError("The standard report generator produced an invalid PDF file.")
    return path


def _save_failure_metadata(
    *, report_id: str, analysis_id: str, report_type: str, language: str,
    code: str, message: str, provider: str, model: str | None,
    report_mode: ReportMode = "ai", run_id: str | None = None,
    storage_id: str | None = None,
) -> str | None:
    generated_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "report_id": report_id,
        "analysis_id": analysis_id,
        "run_id": run_id,
        "report_type": report_type,
        "language": language,
        "report_mode": report_mode,
        "generator": (
            "standard_report_generator" if report_mode == "standard" else "report_agent"
        ),
        "provider": provider,
        "model": model,
        "generation_status": "failed",
        "validation_status": "not_run",
        "html_path": None,
        "pdf_path": None,
        "pdf_status": "not_run",
        "error_code": code,
        "message": message,
        "generated_at": generated_at,
    }
    try:
        path = _metadata_path(storage_id or report_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)
    except OSError as exc:
        logger.warning("Report failure metadata could not be saved (error_type=%s)", type(exc).__name__)
        return None


def _result_from_state(state: dict[str, Any]) -> dict[str, Any]:
    report_id = state.get("report_id", "")
    pdf_path = state.get("pdf_path") or None
    html_path = state.get("html_path") or None
    metadata_path = state.get("metadata_path") or None
    return {
        "status": state.get("status", "failed"),
        "report_id": report_id,
        "analysis_id": state.get("analysis_id"),
        "report_type": state.get("report_type"),
        "language": state.get("language"),
        "report_mode": state.get("report_mode", "ai"),
        "generator": state.get("generator", "report_agent"),
        "run_id": state.get("run_id"),
        "provider": state.get("provider_id") or "unconfigured",
        "model": state.get("model_identifier"),
        "validation_status": state.get("validation_status", "not_run"),
        "validation_errors": state.get("validation_errors", []),
        "revision_count": int(state.get("revision_count", 0)),
        "html_path": html_path,
        "pdf_path": pdf_path,
        "metadata_path": metadata_path,
        "generated_at": state.get("generated_at"),
        "pdf_status": state.get("pdf_status", "not_run"),
        "error_code": state.get("error_code") or None,
        "message": state.get("message") or None,
    }


def _resolve_report_provider(
    *, session_id: str | None, expected_user_id: str | None, run_id: str | None,
) -> RuntimeProvider:
    if not session_id or not expected_user_id:
        raise ProviderRuntimeError(
            "A verified session owner is required to generate an AI report.",
            code="provider_owner_required",
        )
    db = SessionLocal()
    try:
        return resolve_assigned_provider(
            db,
            session_id=session_id,
            expected_user_id=expected_user_id,
            agent_role="report_agent",
            run_id=run_id,
        )
    finally:
        db.close()


def _compact_analysis_inputs(
    *, data: Any, eda: Any, operations: Any, training: Any,
    task_type: str, target_column: str, chart_paths: dict[str, str],
    experiment: Any, model_registry: Any,
) -> dict[str, Any]:
    """Keep graph state to aggregate facts, IDs, and staged file paths."""
    data = data if isinstance(data, dict) else {}
    training = training if isinstance(training, dict) else {}
    eda = eda if isinstance(eda, dict) else {}
    loading = data.get("loading_metadata")
    loading = loading if isinstance(loading, dict) else {}
    profile = data.get("profile")
    if not isinstance(profile, dict):
        profile = {}
    warnings = profile.get("warnings", [])
    if not isinstance(warnings, (list, tuple)):
        warnings = []
    summary = eda.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    eda_findings = summary.get("important_findings", [])
    if not isinstance(eda_findings, (list, tuple)):
        eda_findings = []
    compact_data = {
        key: data.get(key)
        for key in ("n_rows", "n_columns", "missing_total", "duplicate_rows")
    }
    compact_data["loading_metadata"] = {
        key: loading.get(key)
        for key in (
            "original_row_count", "loaded_row_count", "sampling_applied",
            "sampling_method", "sampling_seed", "chunk_size",
        )
    }
    compact_data["profile"] = {"warnings": list(warnings[:20])}
    compact_training = {
        key: training.get(key)
        for key in (
            "best_model_name", "best_score", "selection_metric", "cv_selection_score",
            "metric", "metric_names", "results", "evaluation", "final_test_metrics",
            "preprocessing_operations", "tuning_params",
            "feature_selection",
        )
    }
    compact_operations = []
    if isinstance(operations, (list, tuple)):
        for operation in operations[:50]:
            if isinstance(operation, dict):
                details = operation.get("details")
                details = details if isinstance(details, dict) else {}
                compact_operations.append({
                    "type": operation.get("type"),
                    "details": {
                        key: details.get(key)
                        for key in ("strategy", "method", "action")
                        if details.get(key) is not None
                    },
                })
    return {
        "data": compact_data,
        "eda": {"summary": {"important_findings": list(eda_findings[:20])}},
        "operations": compact_operations,
        "training": compact_training,
        "task_type": task_type,
        "target_column": target_column,
        "figures": {name: True for name in chart_paths},
        "experiment": experiment if isinstance(experiment, dict) else {},
        "model_registry": model_registry if isinstance(model_registry, dict) else {},
    }


def generate_report(
    *,
    report_mode: ReportMode = "standard",
    report_id: str | None = None,
    storage_id: str | None = None,
    task_id: str | None = None,
    analysis_id: str | None = None,
    report_type: str = "machine_learning_analysis",
    language: str = "English",
    data: dict[str, Any],
    eda: dict[str, Any],
    operations: list[dict[str, Any]],
    training: dict[str, Any],
    task_type: str,
    target_column: str,
    figures: dict[str, Any] | None = None,
    experiment: dict[str, Any] | None = None,
    model_registry: dict[str, Any] | None = None,
    session_id: str | None = None,
    expected_user_id: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Generate a report without allowing report failures to escape into ML status."""
    identifier = report_id or task_id or ""
    analysis_identifier = analysis_id or identifier
    storage_identifier = storage_id or identifier
    if (
        not _REPORT_ID.fullmatch(identifier)
        or not _REPORT_ID.fullmatch(analysis_identifier)
        or not _REPORT_ID.fullmatch(storage_identifier)
    ):
        return {
            "status": "failed", "error_code": "invalid_report_id",
            "message": "Report and analysis identifiers are invalid.",
            "html_path": None, "pdf_path": None,
        }
    language = str(language or "English")[:48]

    if report_mode not in {"standard", "ai"}:
        return {
            "status": "failed",
            "report_id": identifier,
            "analysis_id": analysis_identifier,
            "report_mode": "standard",
            "error_code": "invalid_report_mode",
            "message": "Choose Standard Report or AI-Enhanced Report.",
            "html_path": None,
            "pdf_path": None,
        }

    if report_mode == "standard":
        generated_at = datetime.now(timezone.utc).isoformat()
        try:
            from app.core.report_generator import generate_report as generate_legacy_report

            pdf_path = _validate_pdf_output(
                generate_legacy_report(
                    task_id=storage_identifier,
                    data=data,
                    eda=eda,
                    operations=operations,
                    training=training,
                    task_type=task_type,
                    target_column=target_column,
                )
            )
            metadata = {
                "report_id": identifier,
                "analysis_id": analysis_identifier,
                "run_id": run_id,
                "report_type": report_type,
                "language": language,
                "report_mode": report_mode,
                "generator": "standard_report_generator",
                "provider": None,
                "model": None,
                "generation_status": "success",
                "validation_status": "not_applicable",
                "html_path": None,
                "pdf_path": str(pdf_path),
                "pdf_status": "success",
                "generated_at": generated_at,
            }
            metadata_file = _metadata_path(storage_identifier)
            metadata_file.parent.mkdir(parents=True, exist_ok=True)
            metadata_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            return {
                "status": "success", "report_id": identifier,
                "analysis_id": analysis_identifier, "report_type": report_type,
                "language": language, "report_mode": report_mode,
                "generator": "standard_report_generator",
                "provider": None, "model": None,
                "validation_status": "not_applicable", "pdf_status": "success",
                "pdf_path": str(pdf_path), "html_path": None,
                "metadata_path": str(metadata_file), "error_code": None,
                "generated_at": generated_at,
                "message": "Standard report generated.",
            }
        except Exception as exc:
            logger.warning("Standard report generation failed (error_type=%s)", type(exc).__name__)
            message = "The standard report could not be generated. The analysis results remain available."
            metadata_file = _save_failure_metadata(
                report_id=identifier,
                analysis_id=analysis_identifier,
                report_type=report_type,
                language=language,
                code="standard_report_failed",
                message=message,
                provider="",
                model=None,
                report_mode=report_mode,
                run_id=run_id,
                storage_id=storage_identifier,
            )
            return {
                "status": "failed", "report_id": identifier,
                "analysis_id": analysis_identifier, "report_type": report_type,
                "language": language, "report_mode": report_mode,
                "generator": "standard_report_generator",
                "provider": None, "model": None,
                "validation_status": "not_applicable", "pdf_status": "failed",
                "html_path": None, "pdf_path": None,
                "metadata_path": metadata_file, "error_code": "standard_report_failed",
                "generated_at": generated_at, "message": message,
            }

    if not settings.REPORT_AGENT_ENABLED:
        message = (
            "AI-Enhanced Reports are disabled by the system. "
            "Choose Standard Report to generate a report without AI."
        )
        metadata_file = _save_failure_metadata(
            report_id=identifier,
            analysis_id=analysis_identifier,
            report_type=report_type,
            language=language,
            code="report_agent_disabled",
            message=message,
            provider="unconfigured",
            model=None,
            report_mode="ai",
            run_id=run_id,
            storage_id=storage_identifier,
        )
        return {
            "status": "failed", "report_id": identifier,
            "analysis_id": analysis_identifier, "report_type": report_type,
            "language": language, "report_mode": "ai",
            "generator": "report_agent",
            "provider": "unconfigured", "model": None,
            "validation_status": "not_run", "pdf_status": "not_run",
            "html_path": None, "pdf_path": None, "metadata_path": metadata_file,
            "error_code": "report_agent_disabled", "message": message,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    runtime_provider = None
    try:
        runtime_provider = _resolve_report_provider(
            session_id=session_id,
            expected_user_id=expected_user_id,
            run_id=run_id,
        )
    except ProviderRuntimeError as exc:
        metadata_file = _save_failure_metadata(
            report_id=identifier,
            analysis_id=analysis_identifier,
            report_type=report_type,
            language=language,
            code=f"report_{exc.code}",
            message=str(exc),
            provider="unconfigured",
            model=None,
            report_mode="ai",
            run_id=run_id,
            storage_id=storage_identifier,
        )
        return {
            "status": "failed", "report_id": identifier,
            "analysis_id": analysis_identifier, "report_type": report_type,
            "language": language, "report_mode": "ai", "generator": "report_agent",
            "provider": "unconfigured", "model": None,
            "validation_status": "not_run", "pdf_status": "not_run",
            "html_path": None, "pdf_path": None, "metadata_path": metadata_file,
            "error_code": f"report_{exc.code}", "message": str(exc),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    try:
        from app.agents.report_agent.graph import build_report_graph
        from app.agents.report_agent.html_renderer import stage_figures

        eda = eda if isinstance(eda, dict) else {}
        graph_figures = figures if figures is not None else eda.get("figures", {})
        chart_paths = stage_figures(storage_identifier, graph_figures)
        initial_state = {
            "report_id": identifier,
            "storage_id": storage_identifier,
            "analysis_id": analysis_identifier,
            "report_type": report_type,
            "language": language,
            "provider_id": runtime_provider.provider_id,
            "model_identifier": runtime_provider.model_identifier,
            "report_mode": "ai",
            "run_id": run_id,
            "input_facts": _compact_analysis_inputs(
                data=data,
                eda=eda,
                operations=operations,
                training=training,
                task_type=task_type,
                target_column=target_column,
                chart_paths=chart_paths,
                experiment=experiment,
                model_registry=model_registry,
            ),
            "chart_paths": chart_paths,
            "revision_count": 0,
            "status": "pending",
        }
        graph = build_report_graph(runtime_provider)
        try:
            state = graph.invoke(initial_state, {"recursion_limit": 20})
        finally:
            del graph
        result = _result_from_state(state)
        if not result.get("metadata_path"):
            result["metadata_path"] = _save_failure_metadata(
                report_id=identifier,
                analysis_id=analysis_identifier,
                report_type=report_type,
                language=language,
                code=result.get("error_code") or "report_metadata_missing",
                message=result.get("message") or "Report metadata could not be saved.",
                provider=runtime_provider.provider_id,
                model=result.get("model"),
                report_mode="ai",
                run_id=run_id,
                storage_id=storage_identifier,
            )
        return result
    except Exception as exc:
        logger.warning("Report Agent failed (error_type=%s)", type(exc).__name__)
        message = "Report Agent generation failed. The completed analysis results remain available."
        model = runtime_provider.model_identifier
        metadata_file = _save_failure_metadata(
            report_id=identifier,
            analysis_id=analysis_identifier,
            report_type=report_type,
            language=language,
            code="report_agent_failed",
            message=message,
            provider=runtime_provider.provider_id,
            model=model,
            report_mode="ai",
            run_id=run_id,
            storage_id=storage_identifier,
        )
        return {
            "status": "failed", "report_id": identifier,
            "analysis_id": analysis_identifier, "report_type": report_type,
            "language": language, "report_mode": "ai", "generator": "report_agent",
            "provider": runtime_provider.provider_id,
            "model": model, "validation_status": "not_run", "pdf_status": "not_run",
            "html_path": None, "pdf_path": None, "metadata_path": metadata_file,
            "error_code": "report_agent_failed", "message": message,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }


def generate_report_safely(**kwargs) -> dict[str, Any]:
    """Keep unexpected reporting failures separate from completed ML analysis."""
    try:
        return generate_report(**kwargs)
    except Exception as exc:
        logger.warning("Report service failed (error_type=%s)", type(exc).__name__)
        return {
            "status": "failed",
            "report_id": kwargs.get("report_id") or kwargs.get("task_id"),
            "analysis_id": kwargs.get("analysis_id"),
            "error_code": "report_service_failed",
            "message": "The analysis completed, but report generation failed.",
            "html_path": None,
            "pdf_path": None,
        }
