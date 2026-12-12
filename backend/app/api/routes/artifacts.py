"""Authenticated endpoints for listing and downloading session artifacts."""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.db import crud
from app.db.models import AnalysisRun
from app.schemas.reports import (
    ReportGenerationRequest,
    ReportGenerationResponse,
    ReportMode,
)
from app.utils.artifact_paths import resolve_artifact_path
from app.utils.filenames import dataset_artifact_filename

logger = logging.getLogger(__name__)
router = APIRouter()
_DATASET_MEDIA_TYPES = {
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
}


def _owned_session(session_id: str, db: DB, current_user: CurrentUser):
    """Return a session only when it belongs to the authenticated user."""
    session = crud.get_session(db, session_id)
    if session is None or session.user_id != current_user.id:
        # Do not disclose whether another user's session exists.
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def _owned_run(session_id: str, session, run_id: str, db: DB, artifact_label: str):
    """Return a run only when it belongs to this session and its owner."""
    run = crud.get_run(db, run_id)
    if (
        run is None
        or str(run.session_id) != str(session_id)
        or str(run.requested_by) != str(session.user_id)
    ):
        raise HTTPException(status_code=404, detail=f"{artifact_label} not found")
    return run


def _stored_file_path(raw_path: str, artifact_label: str) -> Path:
    """Validate that a stored artifact is a regular file under storage."""
    try:
        return resolve_artifact_path(
            raw_path,
            artifact_label=artifact_label,
            permitted_root=settings.STORAGE_DIR,
        )
    except HTTPException:
        logger.warning("Rejected unavailable %s artifact", artifact_label)
        raise


def _latest_artifact_path(
    session_id: str,
    db: DB,
    artifact_type: str,
    artifact_label: str,
    run_id: str | None = None,
) -> Path:
    """Find and validate the newest artifact of a given type."""
    rows = [
        artifact
        for artifact in crud.list_artifacts(db, session_id)
        if artifact.artifact_type == artifact_type
    ]
    if run_id is not None:
        rows = [
            artifact
            for artifact in rows
            if isinstance(artifact.meta, dict) and artifact.meta.get("run_id") == run_id
        ]
    if not rows:
        raise HTTPException(
            status_code=404,
            detail=f"{artifact_label} has not been generated for this session",
        )
    return _stored_file_path(rows[-1].file_path, artifact_label)


def _report_format_path(artifact, report_format: Literal["pdf", "html"]) -> Path | None:
    """Resolve a registered report format without exposing its stored path."""
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    if report_format == "pdf":
        if meta.get("pdf_available") is False:
            return None
        candidates = [artifact.file_path]
        suffix = ".pdf"
        label = "PDF report"
    else:
        candidates = [meta.get("html_path"), artifact.file_path]
        suffix = ".html"
        label = "HTML report"

    for candidate in candidates:
        if not isinstance(candidate, str) or Path(candidate).suffix.casefold() != suffix:
            continue
        try:
            return _stored_file_path(candidate, label)
        except HTTPException:
            continue
    return None


def _latest_report_path(
    session_id: str,
    db: DB,
    report_format: Literal["pdf", "html"],
    run_id: str | None = None,
) -> Path:
    rows = [
        artifact
        for artifact in crud.list_artifacts(db, session_id)
        if artifact.artifact_type == "report"
        and (
            run_id is None
            or (isinstance(artifact.meta, dict) and artifact.meta.get("run_id") == run_id)
        )
    ]
    if not rows:
        scope = "run" if run_id is not None else "session"
        raise HTTPException(status_code=404, detail=f"No report has been registered for this {scope}")
    path = _report_format_path(rows[-1], report_format)
    if path is None:
        raise HTTPException(
            status_code=404,
            detail=f"The {report_format.upper()} report is unavailable for this session",
        )
    return path


def _download_filename(raw_name: object, fallback: str) -> str:
    """Return a safe basename for the Content-Disposition filename."""
    name = str(raw_name or "").replace("\\", "/")
    name = re.sub(r"[\x00-\x1f\x7f]", "", Path(name).name)
    return name if name not in {"", ".", ".."} else fallback


class ArtifactOut(BaseModel):
    id: str
    session_id: str
    artifact_type: str
    formats: list[Literal["pdf", "html"]] = []
    created_at: datetime | None = None
    report_mode: ReportMode | None = None
    report_type: str | None = None
    generator: str | None = None
    generation_status: str | None = None
    run_id: str | None = None
    download_filenames: dict[str, str] = Field(default_factory=dict)

    model_config = {"from_attributes": True}


@router.get("/{session_id}", response_model=list[ArtifactOut])
def list_artifacts(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
) -> list[ArtifactOut]:
    session = _owned_session(session_id, db, current_user)
    rows = crud.list_artifacts(db, session_id)
    artifact_run_ids: dict[str, str] = {}
    for artifact in rows:
        meta = artifact.meta if isinstance(artifact.meta, dict) else {}
        raw_run_id = meta.get("run_id")
        if not isinstance(raw_run_id, str) or not raw_run_id.strip():
            continue
        try:
            artifact_run_ids[str(artifact.id)] = str(UUID(raw_run_id))
        except (TypeError, ValueError, AttributeError):
            continue

    valid_run_ids: set[str] = set()
    if artifact_run_ids:
        valid_run_ids = {
            str(run_id)
            for run_id in db.scalars(
                select(AnalysisRun.id).where(
                    AnalysisRun.id.in_(set(artifact_run_ids.values())),
                    AnalysisRun.session_id == str(session.id),
                    AnalysisRun.requested_by == str(session.user_id),
                )
            )
        }

    result = []
    for artifact in rows:
        meta = artifact.meta if isinstance(artifact.meta, dict) else {}
        if artifact.artifact_type == "notebook":
            try:
                _stored_file_path(artifact.file_path, "Notebook")
            except HTTPException:
                continue
        if artifact.artifact_type == "cleaned_data":
            try:
                _stored_file_path(artifact.file_path, "Cleaned dataset")
            except HTTPException:
                continue
        if artifact.artifact_type == "model":
            try:
                _stored_file_path(artifact.file_path, "Model")
            except HTTPException:
                continue
        formats = (
            [
                report_format
                for report_format in ("pdf", "html")
                if _report_format_path(artifact, report_format) is not None
            ]
            if artifact.artifact_type == "report"
            else []
        )
        if artifact.artifact_type == "report":
            download_filenames = {
                report_format: dataset_artifact_filename(
                    session.name,
                    "report",
                    report_format,
                )
                for report_format in formats
            }
        elif artifact.artifact_type == "notebook":
            download_filenames = {
                "notebook": dataset_artifact_filename(session.name, "notebook")
            }
        elif artifact.artifact_type == "cleaned_data":
            download_filenames = {"cleaned_data": "cleaned_data.csv"}
        elif artifact.artifact_type == "model":
            download_filenames = {"model": "model.pkl"}
        else:
            download_filenames = {}
        candidate_run_id = artifact_run_ids.get(str(artifact.id))
        result.append(ArtifactOut(
            id=artifact.id,
            session_id=artifact.session_id,
            artifact_type=artifact.artifact_type,
            created_at=artifact.created_at,
            report_mode=(
                meta.get("report_mode")
                if meta.get("report_mode") in {"standard", "ai"}
                else None
            ),
            report_type=meta.get("report_type") if isinstance(meta.get("report_type"), str) else None,
            generator=meta.get("generator") if isinstance(meta.get("generator"), str) else None,
            generation_status=(
                meta.get("generation_status")
                if isinstance(meta.get("generation_status"), str)
                else None
            ),
            run_id=candidate_run_id if candidate_run_id in valid_run_ids else None,
            formats=formats,
            download_filenames=download_filenames,
        ))
    return result


@router.get("/{session_id}/artifact/{artifact_id}/download")
def download_artifact_by_id(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
    format: Literal["pdf", "html"] | None = None,
) -> FileResponse:
    """Download one explicitly selected artifact after owner and path checks."""
    session = _owned_session(session_id, db, current_user)
    artifact = next(
        (item for item in crud.list_artifacts(db, str(session.id)) if str(item.id) == artifact_id),
        None,
    )
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found")

    if artifact.artifact_type == "report":
        report_format = format or "pdf"
        path = _report_format_path(artifact, report_format)
        if path is None:
            raise HTTPException(status_code=404, detail="The requested report file is unavailable")
        return FileResponse(
            path,
            media_type="application/pdf" if report_format == "pdf" else "text/html; charset=utf-8",
            filename=dataset_artifact_filename(session.name, "report", report_format),
        )

    if format is not None:
        raise HTTPException(status_code=404, detail="The requested artifact format is unavailable")
    if artifact.artifact_type == "notebook":
        path = _stored_file_path(artifact.file_path, "Notebook")
        filename = dataset_artifact_filename(session.name, "notebook")
        media_type = "application/x-ipynb+json"
    elif artifact.artifact_type == "cleaned_data":
        path = _stored_file_path(artifact.file_path, "Cleaned dataset")
        filename = "cleaned_data.csv"
        media_type = "text/csv"
    elif artifact.artifact_type == "model":
        path = _stored_file_path(artifact.file_path, "Model")
        filename = "model.pkl"
        media_type = "application/octet-stream"
    else:
        raise HTTPException(status_code=404, detail="Artifact not found")

    return FileResponse(path, media_type=media_type, filename=filename)


@router.post(
    "/{session_id}/report",
    response_model=ReportGenerationResponse,
    responses={502: {"model": ReportGenerationResponse}},
)
def create_report(
    session_id: str,
    payload: ReportGenerationRequest,
    db: DB,
    current_user: CurrentUser,
    response: Response,
) -> ReportGenerationResponse:
    """Create a report from an owned session's saved pipeline results."""
    session = _owned_session(session_id, db, current_user)
    report_run_id = payload.run_id
    if payload.run_id:
        run = crud.get_run(db, payload.run_id)
        if (
            run is None
            or str(run.session_id) != session_id
            or str(run.requested_by) != str(session.user_id)
        ):
            raise HTTPException(status_code=404, detail="Analysis run not found")
        if run.status not in {"succeeded", "partially_completed"}:
            raise HTTPException(
                status_code=409,
                detail="Analysis is not complete yet. Wait for the run to finish before generating a report.",
            )
    else:
        latest_run = crud.get_latest_run_for_session(db, session_id)
        if latest_run is not None and latest_run.status in ACTIVE_RUN_STATUSES:
            raise HTTPException(
                status_code=409,
                detail="Analysis is still running. Wait for it to finish before generating a report.",
            )
        if latest_run is not None and latest_run.status in {"succeeded", "partially_completed"}:
            report_run_id = str(latest_run.id)
        elif payload.report_mode == "ai":
            raise HTTPException(
                status_code=409,
                detail="AI-Enhanced Reports require completed model training results.",
            )

    from app.agents.pipeline_agent.executor import (
        ReportPrerequisiteError,
        _tool_generate_report,
    )

    try:
        result = _tool_generate_report(
            session_id,
            {"report_mode": payload.report_mode},
            db,
            run_id=report_run_id,
            user_id=str(current_user.id),
            allow_eda_only=report_run_id is None,
        )
    except PermissionError:
        raise HTTPException(status_code=404, detail="Session or analysis run not found") from None
    except ReportPrerequisiteError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None

    status_value = result.get("status")
    if status_value not in {"success", "html_only", "failed"}:
        raise RuntimeError("Report generation returned an invalid status.")
    if payload.report_mode == "standard" and status_value == "failed":
        response.status_code = 502
    formats = []
    if result.get("artifact_registered"):
        if result.get("pdf_path"):
            formats.append("pdf")
        if result.get("html_path"):
            formats.append("html")

    response_run_id = report_run_id
    analysis_id = result.get("analysis_id")
    if response_run_id is None and isinstance(analysis_id, str) and analysis_id != session_id:
        response_run_id = analysis_id

    download_filenames = {
        report_format: dataset_artifact_filename(
            session.name,
            "report",
            report_format,
        )
        for report_format in formats
    }
    notebook_path = result.get("notebook_path")
    if isinstance(notebook_path, str) and Path(notebook_path).is_file():
        download_filenames["notebook"] = dataset_artifact_filename(
            session.name,
            "notebook",
        )

    return ReportGenerationResponse(
        report_id=session_id,
        run_id=response_run_id,
        artifact_id=result.get("artifact_id"),
        report_mode=result.get("report_mode", payload.report_mode),
        status=status_value,
        formats=formats,
        download_filenames=download_filenames,
        generated_at=result.get("generated_at"),
        error_code=result.get("error_code"),
        message=result.get("message"),
    )


@router.get("/{session_id}/report")
def download_report(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: str | None = None,
) -> FileResponse:
    """Download the PDF report of a session."""
    session = _owned_session(session_id, db, current_user)
    if run_id is not None:
        _owned_run(session_id, session, run_id, db, "PDF report")
    path = _latest_report_path(session_id, db, "pdf", run_id)
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=dataset_artifact_filename(session.name, "report"),
    )


@router.get("/{session_id}/report-html")
def download_report_html(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: str | None = None,
) -> FileResponse:
    """Download the registered HTML report for an owned session."""
    session = _owned_session(session_id, db, current_user)
    if run_id is not None:
        _owned_run(session_id, session, run_id, db, "HTML report")
    path = _latest_report_path(session_id, db, "html", run_id)
    return FileResponse(
        path,
        media_type="text/html; charset=utf-8",
        filename=dataset_artifact_filename(session.name, "report", "html"),
    )


@router.get("/{session_id}/notebook")
def download_notebook(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: str | None = None,
) -> FileResponse:
    """Download the generated Jupyter notebook of a session."""
    session = _owned_session(session_id, db, current_user)
    if run_id is not None:
        _owned_run(session_id, session, run_id, db, "Notebook")
    path = _latest_artifact_path(
        session_id,
        db,
        artifact_type="notebook",
        artifact_label="Notebook",
        run_id=run_id,
    )
    return FileResponse(
        path,
        media_type="application/x-ipynb+json",
        filename=dataset_artifact_filename(session.name, "notebook"),
    )


@router.get("/{session_id}/dataset")
def download_dataset(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FileResponse:
    """Download the original uploaded dataset for a session."""
    session = _owned_session(session_id, db, current_user)
    if session.source_type != "upload":
        raise HTTPException(
            status_code=404,
            detail="Original uploaded dataset is not available for this session",
        )

    path = _stored_file_path(session.source_path, "Dataset")
    metadata = session.dataset_meta if isinstance(session.dataset_meta, dict) else {}
    original_filename = metadata.get("original_filename") or metadata.get("filename")
    filename = _download_filename(
        original_filename,
        fallback=path.name or f"dataset_{session_id}.csv",
    )
    extension = Path(filename).suffix.lower()
    media_type = _DATASET_MEDIA_TYPES.get(extension, "application/octet-stream")
    return FileResponse(path, media_type=media_type, filename=filename)


@router.get("/{session_id}/cleaned-dataset")
def download_cleaned_dataset(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: str | None = None,
) -> FileResponse:
    """Download the cleaned, unscaled dataset for an owned session."""
    session = _owned_session(session_id, db, current_user)
    if run_id is not None:
        _owned_run(session_id, session, run_id, db, "Cleaned dataset")
    path = _latest_artifact_path(
        session_id,
        db,
        artifact_type="cleaned_data",
        artifact_label="Cleaned dataset",
        run_id=run_id,
    )
    return FileResponse(
        path,
        media_type="text/csv",
        filename="cleaned_data.csv",
    )
