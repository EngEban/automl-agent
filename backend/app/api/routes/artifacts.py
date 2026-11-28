"""Authenticated endpoints for listing and downloading session artifacts."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.db import crud
from app.utils.artifact_paths import resolve_artifact_path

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
) -> Path:
    """Find and validate the newest artifact of a given type."""
    rows = [
        artifact
        for artifact in crud.list_artifacts(db, session_id)
        if artifact.artifact_type == artifact_type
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
) -> Path:
    rows = [
        artifact
        for artifact in crud.list_artifacts(db, session_id)
        if artifact.artifact_type == "report"
    ]
    if not rows:
        raise HTTPException(status_code=404, detail="No report has been registered for this session")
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

    model_config = {"from_attributes": True}


@router.get("/{session_id}", response_model=list[ArtifactOut])
def list_artifacts(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
) -> list[ArtifactOut]:
    _owned_session(session_id, db, current_user)
    rows = crud.list_artifacts(db, session_id)
    return [
        ArtifactOut(
            id=artifact.id,
            session_id=artifact.session_id,
            artifact_type=artifact.artifact_type,
            formats=(
                [
                    report_format
                    for report_format in ("pdf", "html")
                    if _report_format_path(artifact, report_format) is not None
                ]
                if artifact.artifact_type == "report"
                else []
            ),
        )
        for artifact in rows
    ]


@router.get("/{session_id}/report")
def download_report(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FileResponse:
    """Download the PDF report of a session."""
    _owned_session(session_id, db, current_user)
    path = _latest_report_path(session_id, db, "pdf")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"report_{session_id}.pdf",
    )


@router.get("/{session_id}/report-html")
def download_report_html(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FileResponse:
    """Download the registered HTML report for an owned session."""
    _owned_session(session_id, db, current_user)
    path = _latest_report_path(session_id, db, "html")
    return FileResponse(
        path,
        media_type="text/html; charset=utf-8",
        filename=f"report_{session_id}.html",
    )


@router.get("/{session_id}/notebook")
def download_notebook(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
) -> FileResponse:
    """Download the generated Jupyter notebook of a session."""
    _owned_session(session_id, db, current_user)
    path = _latest_artifact_path(
        session_id,
        db,
        artifact_type="notebook",
        artifact_label="Notebook",
    )
    return FileResponse(
        path,
        media_type="application/x-ipynb+json",
        filename="analysis_pipeline.ipynb",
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
) -> FileResponse:
    """Download the imputed, unscaled dataset for an owned session."""
    _owned_session(session_id, db, current_user)
    path = _latest_artifact_path(
        session_id,
        db,
        artifact_type="cleaned_data",
        artifact_label="Cleaned dataset",
    )
    return FileResponse(
        path,
        media_type="text/csv",
        filename="cleaned_data.csv",
    )
