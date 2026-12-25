"""Adapter for the platform's standard, file-backed PDF report generator."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config.settings import settings
from app.core.report_generator import generate_report
from app.schemas.reports import ReportMode

logger = logging.getLogger(__name__)


def generate_report_safely(
    *,
    report_id: str | None = None,
    storage_id: str | None = None,
    analysis_id: str | None = None,
    report_mode: ReportMode = "standard",
    report_type: str = "machine_learning_analysis",
    language: str = "English",
    data: dict[str, Any],
    eda: dict[str, Any],
    operations: list[dict[str, Any]],
    training: dict[str, Any],
    task_type: str,
    target_column: str,
    session_id: str | None = None,
    expected_user_id: str | None = None,
    run_id: str | None = None,
    experiment: dict[str, Any] | None = None,
    model_registry: dict[str, Any] | None = None,
    scope_notes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate and validate one uniquely stored standard PDF.

    The extra keyword arguments retain the integration contract used by the
    former report service. The standard generator consumes only the recorded
    dataset, EDA, preprocessing, and training facts and does not create HTML.
    """
    if report_mode != "standard":
        raise ValueError("Only standard report generation is supported.")

    del expected_user_id, experiment, model_registry, language
    generated_at = datetime.now(timezone.utc).isoformat()
    resolved_storage_id = storage_id or uuid.uuid4().hex
    result: dict[str, Any] = {
        "report_id": report_id,
        "analysis_id": analysis_id or run_id or report_id,
        "session_id": session_id,
        "run_id": run_id,
        "storage_id": resolved_storage_id,
        "report_type": report_type,
        "report_mode": "standard",
        "generator": "standard_report_generator",
        "status": "failed",
        "pdf_path": None,
        "html_path": None,
        "metadata_path": None,
        "generated_at": generated_at,
    }

    try:
        output = Path(
            generate_report(
                task_id=resolved_storage_id,
                data=data,
                eda=eda,
                operations=operations,
                training=training,
                task_type=task_type,
                target_column=target_column,
                scope_notes=scope_notes,
            )
        ).resolve()
        report_root = Path(settings.REPORT_DIR).resolve()
        output.relative_to(report_root)
        if not output.is_file():
            raise RuntimeError("The report generator did not produce a PDF file.")
        with output.open("rb") as pdf_file:
            if pdf_file.read(5) != b"%PDF-":
                raise RuntimeError("The generated report has an invalid PDF signature.")
    except Exception:
        logger.exception("Standard PDF report generation failed")
        return {
            **result,
            "error_code": "report_generation_failed",
            "message": "The standard PDF report could not be generated.",
        }

    return {**result, "status": "success", "pdf_path": str(output)}
