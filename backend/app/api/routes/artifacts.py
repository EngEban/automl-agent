"""Authenticated endpoints for listing and downloading session artifacts."""
from __future__ import annotations

import logging
import threading
import json
import re
import csv
import io
import math
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

import pandas as pd
import numpy as np
from scipy import sparse
from fastapi import APIRouter, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import select

from app.api.deps import CurrentUser, DB
from app.config.settings import settings
from app.utils.csv_safety import safe_cell
from app.core import model_catalog
from app.core.run_lifecycle import ACTIVE_RUN_STATUSES
from app.db import crud
from app.db.models import AnalysisRun
from app.schemas.reports import (
    ReportGenerationRequest,
    ReportGenerationResponse,
    ReportGenerationStatus,
    StoredReportMode,
)
from app.schemas.anomaly_detection import (
    AnomalyResultRowRead,
    AnomalyResultsPageRead,
    AnomalyScoreRequest,
    AnomalyScoreResponse,
    AnomalyScoredRowRead,
)
from app.schemas.dimensionality_reduction import (
    DimensionalityReductionInverseRequest,
    DimensionalityReductionInverseResponse,
    DimensionalityReductionManifestRead,
    DimensionalityReductionResultsPageRead,
    DimensionalityReductionRowRead,
    DimensionalityReductionSummaryRead,
    DimensionalityReductionTransformRequest,
    DimensionalityReductionTransformResponse,
)
from app.schemas.targetless_composite_inference import (
    CompositeInferenceRequest,
    CompositeInferenceResponse,
    CompositeModelRead,
)
from app.services.targetless_composite_inference import (
    CompositeInferenceError,
    load_composition,
    predict_composition,
)
from app.services.anomaly_evaluation import (
    build_threshold_metadata,
    orient_anomaly_scores,
)
from app.services.targetless_artifacts import (
    TARGETLESS_ARTIFACT_TYPES,
    TargetlessArtifactError,
    _verify_digest,
    load_targetless_model_artifact,
    load_targetless_result_artifact,
    load_dimensionality_reduction_result_artifact,
    project_targetless_metadata,
    validate_targetless_manifest,
)
from app.utils.artifact_paths import resolve_artifact_path
from app.utils.filenames import dataset_artifact_filename

logger = logging.getLogger(__name__)
router = APIRouter()

# Per-(session, run, mode) report generation locks (CR2-07): a second
# concurrent generation for the same target is rejected instead of
# duplicating Chromium/LLM work and artifacts. In-process only; the
# expensive rate limit bounds cross-process duplication.
_report_locks_guard = threading.Lock()
# BE-29: refcounted registry — an entry exists only while a holder
# or a contender references it, so the dict cannot grow by one lock
# per (session, run, mode) forever in a long-lived API process.
_report_locks: dict[tuple[str, str, str], list] = {}


def _acquire_report_lock(key: tuple[str, str, str]) -> threading.Lock | None:
    with _report_locks_guard:
        entry = _report_locks.setdefault(key, [threading.Lock(), 0])
        entry[1] += 1
        lock = entry[0]
    if lock.acquire(blocking=False):
        return lock
    _release_report_lock(key, lock, acquired=False)
    return None


def _release_report_lock(
    key: tuple[str, str, str],
    lock: threading.Lock,
    *,
    acquired: bool = True,
) -> None:
    if acquired:
        lock.release()
    with _report_locks_guard:
        entry = _report_locks.get(key)
        if entry is not None and entry[0] is lock:
            entry[1] -= 1
            if entry[1] <= 0:
                del _report_locks[key]


@router.get("/{session_id}/composite/{run_id}", response_model=CompositeModelRead)
def get_composite_model(session_id: str, run_id: str, db: DB, current_user: CurrentUser):
    _owned_session(session_id, db, current_user)
    try:
        return load_composition(db, session_id=session_id, run_id=run_id, user_id=str(current_user.id)).description
    except CompositeInferenceError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": str(exc)}) from None


@router.post("/{session_id}/composite/{run_id}/predict", response_model=CompositeInferenceResponse)
def predict_composite_model(
    session_id: str, run_id: str, payload: CompositeInferenceRequest, db: DB, current_user: CurrentUser
):
    _owned_session(session_id, db, current_user)
    try:
        model = load_composition(db, session_id=session_id, run_id=run_id, user_id=str(current_user.id))
        return predict_composition(model, payload.records)
    except CompositeInferenceError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": str(exc)}) from None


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


_UUID_TOKEN_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def _owned_artifact_location(
    resolved: Path, session_id: str | None, meta: dict
) -> bool:
    """BE-18: is ``resolved`` in a location owned by this session/run?

    Containment used to be all of STORAGE_DIR, so a row whose
    file_path pointed at another session's file downloaded it. Now:
    the owning session directory, the session's upload file, flat
    files in the shared report/model/figure roots whose recorded
    storage_id/run identity matches (legacy flat files without a
    recorded identity remain downloadable), and run-scoped image
    subdirectories matching the recorded run. Everything else —
    another session's directory, another run's image directory,
    preview/staging areas, storage-root files — is rejected.
    """
    storage = Path(settings.STORAGE_DIR).resolve(strict=False)
    sid = str(session_id) if session_id else None
    run_id = meta.get("run_id") if isinstance(meta.get("run_id"), str) else None
    try:
        parts = resolved.relative_to(storage).parts
    except ValueError:
        # BE-M9: configured roots may live outside STORAGE_DIR
        # (BE-25 external roots); fall through to the configured-root
        # ownership checks below instead of rejecting outright.
        parts = ()
    if parts and parts[0] == "sessions":
        return sid is not None and len(parts) >= 3 and parts[1] == sid
    # Configured roots may be renamed via settings; compare resolved.
    for root_setting in (
        settings.UPLOAD_DIR, settings.REPORT_DIR,
        settings.MODEL_DIR, settings.FIGURE_DIR,
    ):
        root = Path(root_setting).resolve(strict=False)
        try:
            root_relative = resolved.relative_to(root)
        except ValueError:
            continue
        root_parts = root_relative.parts
        if root == Path(settings.UPLOAD_DIR).resolve(strict=False):
            # Uploaded originals are named by session id; a flat
            # legacy name is allowed, another session's id is not.
            if len(root_parts) != 1:
                return False
            stem = Path(root_parts[0]).stem
            try:
                return str(UUID(stem)) == sid
            except (TypeError, ValueError, AttributeError):
                return True
        if len(root_parts) == 1:
            storage_id = meta.get("storage_id")
            if isinstance(storage_id, str) and storage_id:
                return Path(root_parts[0]).stem.startswith(storage_id)
            if run_id:
                tokens = _UUID_TOKEN_RE.findall(root_parts[0])
                if tokens and run_id not in tokens:
                    return False
            return True
        if (
            len(root_parts) >= 3
            and root_parts[0] == "image"
            and run_id is not None
        ):
            return root_parts[1] == run_id
        return False
    return False


def _stored_file_path(
    raw_path: str,
    artifact_label: str,
    *,
    session_id: str | None = None,
    artifact=None,
) -> Path:
    """Validate a stored artifact against its owning session (BE-18)."""
    try:
        resolved = resolve_artifact_path(
            raw_path,
            artifact_label=artifact_label,
            permitted_root=settings.STORAGE_DIR,
        )
    except HTTPException:
        logger.warning("Rejected unavailable %s artifact", artifact_label)
        raise
    meta = {}
    if artifact is not None:
        if session_id is None:
            session_id = str(getattr(artifact, "session_id", "") or "") or None
        if isinstance(getattr(artifact, "meta", None), dict):
            meta = artifact.meta
    if session_id is not None and not _owned_artifact_location(
        resolved, session_id, meta
    ):
        logger.warning(
            "Rejected %s artifact outside its owning session/run location",
            artifact_label,
        )
        raise HTTPException(
            status_code=404,
            detail=f"{artifact_label} file is not available",
        )
    return resolved


def _latest_artifact_path(
    session_id: str,
    db: DB,
    artifact_type: str,
    artifact_label: str,
    run_id: str | None = None,
) -> Path:
    """Find and validate the newest artifact of a given type."""
    artifact = crud.latest_artifact(db, session_id, artifact_type, run_id=run_id)
    if artifact is None:
        raise HTTPException(
            status_code=404,
            detail=f"{artifact_label} has not been generated for this session",
        )
    return _stored_file_path(
        artifact.file_path, artifact_label,
        session_id=session_id, artifact=artifact,
    )


def _report_format_path(
    artifact,
    report_format: Literal["pdf", "html"],
    session_id: str | None = None,
) -> Path | None:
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
            return _stored_file_path(
                candidate, label,
                session_id=session_id, artifact=artifact,
            )
        except HTTPException:
            continue
    return None


def _latest_report_path(
    session_id: str,
    db: DB,
    report_format: Literal["pdf", "html"],
    run_id: str | None = None,
) -> Path:
    artifact = crud.latest_artifact(db, session_id, "report", run_id=run_id)
    if artifact is None:
        scope = "run" if run_id is not None else "session"
        raise HTTPException(status_code=404, detail=f"No report has been registered for this {scope}")
    path = _report_format_path(artifact, report_format, session_id)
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
    report_mode: StoredReportMode | None = None
    report_type: str | None = None
    generator: str | None = None
    generation_status: ReportGenerationStatus | None = None
    run_id: str | None = None
    download_filenames: dict[str, str] = Field(default_factory=dict)
    artifact_kind: str | None = None
    task_type: str | None = None
    operation_kind: str | None = None
    estimator_id: str | None = None
    composition_stage: Literal["dimensionality_reduction", "clustering"] | None = None
    feature_schema: dict[str, str] = Field(default_factory=dict)
    feature_schema_truncated: bool = False
    owner_id: str | None = None
    prepared_feature_names: list[str] = Field(default_factory=list)
    prepared_feature_count: int | None = None
    output_feature_names: list[str] = Field(default_factory=list)
    output_feature_count: int | None = None
    capabilities: dict[str, bool] = Field(default_factory=dict)
    supported_operations: list[str] = Field(default_factory=list)
    new_row_operations: list[str] = Field(default_factory=list)
    training_operations: list[str] = Field(default_factory=list)
    output_semantics: dict[str, str] = Field(default_factory=dict)
    output_scope: str | None = None
    source_row_scope: str | None = None
    source_row_id_kind: str | None = None
    source_row_count: int | None = None
    source_row_mapping_sha256: str | None = None
    artifact_format_version: int | None = None
    manifest_schema_version: int | None = None
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    dependency_compatibility: str | None = None
    compatibility_message: str | None = None
    related_artifact_id: str | None = None
    anomaly_output_contract: dict[str, Any] | None = None
    anomaly_summary: dict[str, Any] | None = None
    dimensionality_reduction_summary: dict[str, Any] | None = None
    inverse_transform_available: bool = False
    effective_parameters: dict[str, Any] = Field(default_factory=dict)

    model_config = {"from_attributes": True}


class TargetlessClusterAssignmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class TargetlessClusterAssignmentRead(BaseModel):
    operation: Literal["cluster_assignment"] = "cluster_assignment"
    estimator_id: str
    records: list[dict[str, int]]


class TargetlessFittedRowRead(BaseModel):
    row_index: int
    source_row_id: Any
    cluster_id: int


class TargetlessFittedRowsPageRead(BaseModel):
    operation: Literal["fitted_dataset_results"] = "fitted_dataset_results"
    output_scope: Literal["fitted_rows"]
    source_row_scope: str
    offset: int
    limit: int
    total: int
    items: list[TargetlessFittedRowRead]


def _targetless_compatibility_http_error(exc: TargetlessArtifactError) -> HTTPException:
    detail: dict[str, Any] = {"code": exc.code, "message": str(exc)}
    if exc.diagnostics is not None:
        detail["diagnostics"] = exc.diagnostics
    return HTTPException(status_code=409, detail=detail)


class LatestReportItem(BaseModel):
    session_id: str
    report: ArtifactOut | None = None


class LatestReportsResponse(BaseModel):
    items: list[LatestReportItem]


@router.get("/reports/latest", response_model=LatestReportsResponse)
def latest_reports(
    db: DB,
    current_user: CurrentUser,
    session_ids: Annotated[
        list[
            Annotated[
                str, StringConstraints(min_length=1, max_length=128)
            ]
        ],
        Query(max_length=20, default_factory=list),
    ],
) -> LatestReportsResponse:
    """CR4-15: latest report per session in one request.

    Replaces the frontend's per-session artifacts fan-out (20 sessions
    -> 20 requests). Reuses list_artifacts so ownership, targetless
    filtering and format projection stay identical; sessions the user
    does not own are reported as having no report.

    Gate 5: pages are read from the newest end of the creation-ordered
    list. Reading only the first page and taking its last row returned
    a stale "latest" report for sessions with more reports than the
    page size, disagreeing with the download route, which resolves the
    true newest artifact.
    """
    items: list[LatestReportItem] = []
    seen: set[str] = set()
    for session_id in session_ids[:20]:
        if session_id in seen:
            continue
        seen.add(session_id)
        try:
            _owned_session(session_id, db, current_user)
        except HTTPException:
            items.append(LatestReportItem(session_id=session_id, report=None))
            continue
        total = crud.count_artifacts(
            db, session_id, artifact_type="report"
        )
        report = None
        # Walk newest-first in bounded pages until a report survives
        # list_artifacts' projection (targetless reports without a
        # verified owned run are omitted there).
        remaining = total
        while remaining > 0 and report is None:
            page_size = min(50, remaining)
            offset = remaining - page_size
            rows = list_artifacts(
                session_id, db, current_user,
                limit=page_size, offset=offset, artifact_type="report",
            )
            reports = [
                row for row in rows if row.artifact_type == "report"
            ]
            if reports:
                report = reports[-1]
            remaining = offset
        items.append(LatestReportItem(session_id=session_id, report=report))
    return LatestReportsResponse(items=items)


@router.get("/{session_id}", response_model=list[ArtifactOut])
def list_artifacts(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    response: Response = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 500,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    artifact_type: Annotated[str | None, Query(max_length=50)] = None,
) -> list[ArtifactOut]:
    # Bounded page + type filter (CR2-11); X-Total-Count lets clients
    # page instead of silently truncating.
    session = _owned_session(session_id, db, current_user)
    rows = crud.list_artifacts(
        db, session_id, limit=limit, offset=offset,
        artifact_type=artifact_type,
    )
    if response is not None:
        response.headers["X-Total-Count"] = str(
            crud.count_artifacts(db, session_id, artifact_type=artifact_type)
        )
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
        targetless = project_targetless_metadata(artifact)
        targetless_deliverable = (
            artifact.artifact_type in {"report", "notebook"}
            and meta.get("operation_kind") == "targetless"
            and meta.get("artifact_kind") in {
                "clustering_report", "clustering_reproduction_notebook",
                "anomaly_report", "anomaly_reproduction_notebook",
                "dimensionality_reduction_report", "dimensionality_reduction_reproduction_notebook",
            }
        )
        candidate_run_id = artifact_run_ids.get(str(artifact.id))
        if (targetless is not None or targetless_deliverable) and candidate_run_id not in valid_run_ids:
            # A targetless artifact is visible only with a verified owned run.
            continue
        # Availability checks are bounded by the page size now
        # (CR2-11): previously every artifact in the session was
        # stat'ed on every list/download.
        if artifact.artifact_type == "notebook":
            try:
                _stored_file_path(artifact.file_path, "Notebook", session_id=session_id, artifact=artifact)
            except HTTPException:
                continue
        if artifact.artifact_type == "cleaned_data":
            try:
                _stored_file_path(artifact.file_path, "Cleaned dataset", session_id=session_id, artifact=artifact)
            except HTTPException:
                continue
        if artifact.artifact_type == "model" or artifact.artifact_type in TARGETLESS_ARTIFACT_TYPES:
            try:
                label = "Targetless artifact" if targetless is not None else "Model"
                _stored_file_path(artifact.file_path, label, session_id=session_id, artifact=artifact)
            except HTTPException:
                continue
        formats = (
            [
                report_format
                for report_format in ("pdf", "html")
                if _report_format_path(artifact, report_format, session_id) is not None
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
            download_filenames = (
                {"model": "targetless_legacy.joblib"}
                if targetless is not None
                else {"model": "model.pkl"}
            )
        elif artifact.artifact_type == "targetless_model":
            download_filenames = {"targetless_model": "targetless_model.joblib"}
        elif artifact.artifact_type == "targetless_result":
            download_filenames = {
                "targetless_result": (
                    "dimensionality_reduction_values.npy"
                    if targetless is not None and targetless.get("task_type") == "dimensionality_reduction"
                    else "fitted_dataset_results.joblib"
                )
            }
        else:
            download_filenames = {}
        projected_metadata = dict(targetless or {})
        for key in (
            "artifact_kind",
            "task_type",
            "operation_kind",
            "estimator_id",
            "feature_schema",
            "feature_schema_truncated",
            "supported_operations",
            "new_row_operations",
            "training_operations",
            "output_semantics",
            "output_scope",
            "source_row_scope",
            "source_row_id_kind",
            "source_row_count",
            "source_row_mapping_sha256",
            "artifact_format_version",
            "manifest_schema_version",
            "dependency_versions",
            "dependency_compatibility",
            "compatibility_message",
            "anomaly_output_contract",
            "anomaly_summary",
            "dimensionality_reduction_summary",
            "inverse_transform_available",
            "effective_parameters",
        ):
            if key in projected_metadata or key not in meta:
                continue
            value = meta[key]
            if key == "dependency_versions" and isinstance(value, dict):
                projected_metadata[key] = {
                    str(name)[:40]: str(version)[:40]
                    for name, version in list(value.items())[:10]
                }
            elif key == "feature_schema" and isinstance(value, dict):
                projected_metadata[key] = {
                    str(name)[:200]: str(data_type)[:80]
                    for name, data_type in list(value.items())[:100]
                    if isinstance(name, str) and isinstance(data_type, str)
                }
            elif key == "feature_schema_truncated" and isinstance(value, bool):
                projected_metadata[key] = value
            elif key in {"anomaly_output_contract", "anomaly_summary", "dimensionality_reduction_summary"} and isinstance(value, dict):
                projected_metadata[key] = value
            elif key == "inverse_transform_available" and isinstance(value, bool):
                projected_metadata[key] = value
            elif key == "supported_operations" and isinstance(value, list):
                allowed_operations = {
                    "fit", "fit_predict", "predict", "predict_proba", "decision_function",
                    "transform", "score_samples", "fit_transform", "partial_fit", "inverse_transform",
                }
                projected_metadata[key] = [
                    operation for operation in value[:10]
                    if isinstance(operation, str) and operation in allowed_operations
                ]
            elif key in {"new_row_operations", "training_operations"} and isinstance(value, list):
                allowed_operations = {"fit", "fit_predict", "predict", "decision_function", "score_samples", "fit_transform", "partial_fit", "transform", "inverse_transform"}
                projected_metadata[key] = [
                    operation for operation in value[:10]
                    if isinstance(operation, str) and operation in allowed_operations
                ]
            elif key == "effective_parameters" and isinstance(value, dict):
                projected_metadata[key] = {str(name)[:80]: item for name, item in list(value.items())[:32] if isinstance(name, str)}
            elif key == "output_semantics" and isinstance(value, dict):
                projected_metadata[key] = {
                    str(operation)[:80]: semantic[:80]
                    for operation, semantic in list(value.items())[:10]
                    if isinstance(operation, str) and isinstance(semantic, str)
                }
            elif key == "source_row_mapping_sha256" and isinstance(value, str):
                if len(value) == 64 and all(character in "0123456789abcdef" for character in value.casefold()):
                    projected_metadata[key] = value.casefold()
            elif key in {"task_type", "operation_kind", "estimator_id", "artifact_kind", "output_scope", "source_row_scope", "source_row_id_kind", "dependency_compatibility", "compatibility_message"} and isinstance(value, str):
                projected_metadata[key] = value[:200]
            elif key in {"source_row_count", "artifact_format_version", "manifest_schema_version"} and isinstance(value, int) and not isinstance(value, bool):
                projected_metadata[key] = value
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
                if meta.get("generation_status")
                in {"success", "html_only", "failed"}
                else None
            ),
            run_id=candidate_run_id if candidate_run_id in valid_run_ids else None,
            formats=formats,
            download_filenames=download_filenames,
            composition_stage=(
                (meta.get("targetless_metadata") or {}).get("composition", {}).get("stage")
                if isinstance(meta.get("targetless_metadata"), dict)
                and isinstance(meta["targetless_metadata"].get("composition"), dict)
                and (meta["targetless_metadata"]["composition"].get("stage") in {"dimensionality_reduction", "clustering"})
                else None
            ),
            **projected_metadata,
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
    artifact = crud.get_artifact(db, str(session.id), artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found")

    targetless = project_targetless_metadata(artifact)
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    targetless_deliverable = (
        artifact.artifact_type in {"report", "notebook"}
        and meta.get("operation_kind") == "targetless"
        and meta.get("artifact_kind") in {
            "clustering_report", "clustering_reproduction_notebook",
            "anomaly_report", "anomaly_reproduction_notebook",
            "dimensionality_reduction_report", "dimensionality_reduction_reproduction_notebook",
        }
    )
    if targetless is not None or targetless_deliverable:
        raw_run_id = meta.get("run_id")
        if not isinstance(raw_run_id, str):
            raise HTTPException(status_code=404, detail="Artifact not found")
        _owned_run(str(session.id), session, raw_run_id, db, "Artifact")
    if targetless is not None:
        try:
            # Downloads never deserialize. Manifest and checksums still gate
            # newly registered files; manifest-free Phase 4.1-C files remain
            # downloadable as explicitly unverified legacy artifacts.
            validate_targetless_manifest(meta, allow_manifest_free=True)
        except TargetlessArtifactError as exc:
            detail = {"code": exc.code, "message": str(exc)}
            if exc.diagnostics is not None:
                detail["diagnostics"] = exc.diagnostics
            raise HTTPException(
                status_code=409,
                detail=detail,
            ) from None

    if artifact.artifact_type == "report":
        report_format = format or "pdf"
        path = _report_format_path(artifact, report_format, session_id)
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
        path = _stored_file_path(artifact.file_path, "Notebook", session_id=session_id, artifact=artifact)
        filename = dataset_artifact_filename(session.name, "notebook")
        media_type = "application/x-ipynb+json"
    elif artifact.artifact_type == "cleaned_data":
        path = _stored_file_path(artifact.file_path, "Cleaned dataset", session_id=session_id, artifact=artifact)
        filename = "cleaned_data.csv"
        media_type = "text/csv"
    elif artifact.artifact_type == "model":
        path = _stored_file_path(artifact.file_path, "Targetless artifact" if targetless else "Model", session_id=session_id, artifact=artifact)
        filename = "targetless_legacy.joblib" if targetless else "model.pkl"
        media_type = "application/octet-stream"
    elif artifact.artifact_type == "targetless_model":
        path = _stored_file_path(artifact.file_path, "Targetless model", session_id=session_id, artifact=artifact)
        filename = "targetless_model.joblib"
        media_type = "application/octet-stream"
    elif artifact.artifact_type == "targetless_result":
        path = _stored_file_path(artifact.file_path, "Fitted-dataset result", session_id=session_id, artifact=artifact)
        is_dimensionality_reduction = (
            targetless is not None
            and targetless.get("task_type") == "dimensionality_reduction"
        )
        filename = (
            "dimensionality_reduction_values.npy"
            if is_dimensionality_reduction
            else "fitted_dataset_results.joblib"
        )
        media_type = "application/octet-stream"
    else:
        raise HTTPException(status_code=404, detail="Artifact not found")

    if targetless is not None:
        try:
            _verify_digest(path, (artifact.meta or {}).get("artifact_sha256"))
        except TargetlessArtifactError as exc:
            detail = {"code": exc.code, "message": str(exc)}
            if exc.diagnostics is not None:
                detail["diagnostics"] = exc.diagnostics
            raise HTTPException(
                status_code=409,
                detail=detail,
            ) from None

    return FileResponse(path, media_type=media_type, filename=filename)


@router.get(
    "/{session_id}/artifact/{artifact_id}/fitted-rows",
    response_model=TargetlessFittedRowsPageRead,
)
def list_targetless_fitted_rows(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> TargetlessFittedRowsPageRead:
    """Page bounded cluster labels and source-row IDs from an owned result file."""
    session = _owned_session(session_id, db, current_user)
    if offset < 0 or offset > 1_000_000 or limit < 1 or limit > 200:
        raise HTTPException(status_code=422, detail="Use a nonnegative offset and a page size from 1 to 200.")
    try:
        bundle = load_targetless_result_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    outputs = bundle.get("fitted_row_outputs")
    outputs = outputs if isinstance(outputs, dict) else {}
    output_name = next((name for name in ("fit_predict", "predict") if name in outputs), None)
    labels = outputs.get(output_name) if output_name else None
    mapping = bundle.get("source_row_mapping")
    if not isinstance(mapping, list) or labels is None or len(labels) != len(mapping):
        raise HTTPException(status_code=409, detail={"code": "invalid_fitted_outputs", "message": "This artifact does not contain aligned clustering labels and source-row mapping."})

    def safe_scalar(value: Any) -> Any:
        if hasattr(value, "item"):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)

    stop = min(len(mapping), offset + limit)
    items = []
    try:
        for index in range(min(offset, len(mapping)), stop):
            items.append(TargetlessFittedRowRead(
                row_index=index,
                source_row_id=safe_scalar(mapping[index]),
                cluster_id=int(labels[index]),
            ))
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(status_code=409, detail={"code": "invalid_fitted_outputs", "message": "The stored clustering labels are malformed."}) from None
    return TargetlessFittedRowsPageRead(
        output_scope="fitted_rows",
        source_row_scope=str(bundle.get("source_row_scope") or "unknown"),
        offset=offset,
        limit=limit,
        total=len(mapping),
        items=items,
    )


@router.get(
    "/{session_id}/artifact/{artifact_id}/anomaly-results",
    response_model=AnomalyResultsPageRead,
)
def list_targetless_anomaly_results(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    label: Literal["all", "inlier", "anomaly"] = "all",
    order: Literal["source_order", "most_anomalous"] = "source_order",
) -> AnomalyResultsPageRead:
    """Page owned, manifest-verified fitted-row anomaly results."""
    session = _owned_session(session_id, db, current_user)
    if offset < 0 or offset > 1_000_000 or limit < 1 or limit > 200:
        raise HTTPException(status_code=422, detail="Use a nonnegative offset and a page size from 1 to 200.")
    artifact = crud.get_artifact(db, str(session.id), artifact_id)
    artifact_meta = artifact.meta if artifact is not None and isinstance(artifact.meta, dict) else {}
    try:
        manifest = validate_targetless_manifest(artifact_meta)
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    if artifact is None or artifact.artifact_type != "targetless_result" or manifest is None:
        raise HTTPException(status_code=404, detail="Anomaly result not found")
    if manifest.get("task_type") != "anomaly_detection":
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_task", "message": "Anomaly results require an anomaly detection artifact."})
    try:
        bundle = load_targetless_result_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    anomaly = bundle.get("anomaly_outputs")
    mapping = bundle.get("source_row_mapping")
    if (
        bundle.get("output_scope") != "fitted_rows"
        or not isinstance(anomaly, dict)
        or not isinstance(mapping, list)
    ):
        raise HTTPException(
            status_code=409,
            detail={"code": "fitted_anomaly_outputs_unavailable", "message": "This run has no fitted-row anomaly results. LOF novelty mode scores unseen records only."},
        )

    def safe_scalar(value: Any) -> Any:
        if hasattr(value, "item"):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)

    labels = anomaly["model_label"]
    raw_scores = anomaly["raw_score"]
    oriented_scores = anomaly["anomaly_score"]
    selected = np.arange(len(mapping), dtype=np.int64)
    if label == "inlier":
        selected = selected[np.asarray(labels) == 1]
    elif label == "anomaly":
        selected = selected[np.asarray(labels) == -1]
    if order == "most_anomalous":
        selected = selected[np.argsort(-np.asarray(oriented_scores)[selected], kind="stable")]
    total = int(len(selected))
    page_indices = selected[offset : min(total, offset + limit)]
    threshold = anomaly["threshold"] if isinstance(anomaly.get("threshold"), dict) else {}
    raw_threshold = threshold.get("raw_threshold")
    threshold_available = (
        threshold.get("available") is True
        and isinstance(raw_threshold, (int, float))
        and math.isfinite(float(raw_threshold))
    )

    def threshold_classification(index: int) -> str | None:
        if not threshold_available:
            return None
        return "anomaly" if float(raw_scores[index]) < float(raw_threshold) else "inlier"

    items = [
        AnomalyResultRowRead(
            row_index=index,
            source_row_id=safe_scalar(mapping[index]),
            model_label=int(labels[index]),
            normalized_label="inlier" if int(labels[index]) == 1 else "anomaly",
            raw_score=float(raw_scores[index]),
            raw_score_method=anomaly["raw_score_method"],
            raw_score_direction=anomaly["raw_score_direction"],
            anomaly_score=float(oriented_scores[index]),
            threshold_classification=threshold_classification(index),
        )
        for index in page_indices
    ]
    return AnomalyResultsPageRead(
        output_scope="fitted_rows",
        source_row_scope=str(bundle.get("source_row_scope") or "unknown"),
        offset=offset,
        limit=limit,
        total=total,
        label_filter=label,
        order=order,
        raw_score_method=anomaly["raw_score_method"],
        raw_score_direction=anomaly["raw_score_direction"],
        threshold=anomaly["threshold"],
        items=items,
    )


@router.get("/{session_id}/artifact/{artifact_id}/anomaly-results/download")
def download_targetless_anomaly_results(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
) -> StreamingResponse:
    """Stream owner-scoped fitted anomaly rows as CSV without browser buffering."""
    session = _owned_session(session_id, db, current_user)
    artifact = crud.get_artifact(db, str(session.id), artifact_id)
    artifact_meta = artifact.meta if artifact is not None and isinstance(artifact.meta, dict) else {}
    try:
        manifest = validate_targetless_manifest(artifact_meta)
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    if artifact is None or artifact.artifact_type != "targetless_result" or manifest is None:
        raise HTTPException(status_code=404, detail="Anomaly result not found")
    if manifest.get("task_type") != "anomaly_detection":
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_task", "message": "Anomaly result export requires an anomaly detection artifact."})
    try:
        bundle = load_targetless_result_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    anomaly = bundle.get("anomaly_outputs")
    mapping = bundle.get("source_row_mapping")
    if (
        bundle.get("output_scope") != "fitted_rows"
        or not isinstance(anomaly, dict)
        or not isinstance(mapping, list)
        or anomaly.get("model_label") is None
        or anomaly.get("raw_score") is None
        or anomaly.get("anomaly_score") is None
    ):
        raise HTTPException(status_code=409, detail={"code": "fitted_anomaly_outputs_unavailable", "message": "This run has no fitted-row anomaly outputs to export."})

    labels = anomaly["model_label"]
    raw_scores = anomaly["raw_score"]
    anomaly_scores = anomaly["anomaly_score"]
    if not (len(mapping) == len(labels) == len(raw_scores) == len(anomaly_scores)):
        raise HTTPException(status_code=409, detail={"code": "invalid_fitted_outputs", "message": "Stored anomaly outputs do not align with the source-row mapping."})
    threshold = anomaly["threshold"] if isinstance(anomaly.get("threshold"), dict) else {}
    raw_threshold = threshold.get("raw_threshold")
    has_threshold = (
        threshold.get("available") is True
        and isinstance(raw_threshold, (int, float))
        and math.isfinite(float(raw_threshold))
    )

    def csv_cell(value: Any) -> Any:
        if hasattr(value, "item"):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)

    def stream_rows():
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow([
            "source_row_id", "row_position", "model_label", "normalized_label",
            "raw_score", "raw_score_method", "raw_score_direction", "anomaly_score",
            "threshold_classification",
        ])
        yield buffer.getvalue()
        for start in range(0, len(mapping), 500):
            buffer.seek(0)
            buffer.truncate(0)
            writer = csv.writer(buffer)
            for index in range(start, min(start + 500, len(mapping))):
                model_label = int(labels[index])
                threshold_label = (
                    "anomaly" if float(raw_scores[index]) < float(raw_threshold) else "inlier"
                ) if has_threshold else ""
                writer.writerow([
                    csv_cell(mapping[index]),
                    index,
                    model_label,
                    "inlier" if model_label == 1 else "anomaly",
                    float(raw_scores[index]),
                    anomaly["raw_score_method"],
                    anomaly["raw_score_direction"],
                    float(anomaly_scores[index]),
                    threshold_label,
                ])
            yield buffer.getvalue()

    return StreamingResponse(
        stream_rows(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="anomaly_results.csv"'},
    )


@router.post(
    "/{session_id}/artifact/{artifact_id}/anomaly-score",
    response_model=AnomalyScoreResponse,
)
def score_targetless_anomalies(
    session_id: str,
    artifact_id: str,
    payload: AnomalyScoreRequest,
    db: DB,
    current_user: CurrentUser,
) -> AnomalyScoreResponse:
    """Score unseen records through operations declared by an anomaly manifest."""
    session = _owned_session(session_id, db, current_user)
    artifact = crud.get_artifact(db, str(session.id), artifact_id)
    if artifact is None or artifact.artifact_type != "targetless_model":
        raise HTTPException(status_code=404, detail="Fitted anomaly model not found")
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    try:
        manifest = validate_targetless_manifest(meta)
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    if manifest is None:
        raise HTTPException(status_code=409, detail={"code": "unverified_legacy_artifact", "message": "This legacy artifact has no verified scoring capability; retrain it before anomaly scoring."})
    if manifest.get("task_type") != "anomaly_detection":
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_task", "message": "Anomaly scoring requires an anomaly detection artifact."})
    contract = manifest["anomaly_output_contract"]
    if (
        "predict" not in manifest["new_row_operations"]
        or payload.score_method not in manifest["new_row_operations"]
        or payload.score_method not in contract["raw_score_directions"]
        or payload.score_method not in meta.get("supported_operations", [])
    ):
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "The selected anomaly scoring operation is not declared for this estimator mode."})
    try:
        bundle = load_targetless_model_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    columns = bundle.get("input_columns")
    if not isinstance(columns, list) or not columns or any(not isinstance(column, str) for column in columns):
        raise HTTPException(status_code=409, detail={"code": "invalid_artifact_schema", "message": "The fitted model does not contain a supported feature schema."})
    expected = set(columns)
    for index, record in enumerate(payload.records):
        actual = set(record)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise HTTPException(status_code=422, detail={"code": "invalid_feature_schema", "message": f"Record {index + 1} must include exactly the fitted features. Missing: {missing[:20]}; unexpected: {extra[:20]}."})
    try:
        request_size = len(json.dumps(payload.model_dump(mode="json"), allow_nan=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail={"code": "invalid_scoring_input", "message": "Scoring records must contain finite JSON values."}) from None
    if request_size > 64 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Anomaly scoring input exceeds the 64 MiB request limit.")

    pipeline = bundle.get("pipeline")
    estimator = bundle.get("estimator")
    transform = getattr(pipeline, "transform", None)
    predict = getattr(estimator, "predict", None)
    score = getattr(estimator, payload.score_method, None)
    if not callable(transform) or not callable(predict) or not callable(score):
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "The fitted anomaly pipeline cannot safely transform and score new records."})
    frame = pd.DataFrame(payload.records, columns=columns)
    try:
        matrix = transform(frame)
        if hasattr(matrix, "tocsr"):
            matrix = matrix.tocsr(copy=False)
            matrix_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
        else:
            matrix_bytes = int(getattr(matrix, "nbytes", 0))
        if matrix_bytes > 64 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Transformed anomaly scoring input exceeds the 64 MiB request limit.")
        labels = np.asarray(predict(matrix)).reshape(-1)
        raw_scores = np.asarray(score(matrix), dtype=np.float64).reshape(-1)
        if (
            len(labels) != len(payload.records)
            or len(raw_scores) != len(payload.records)
            or not set(np.unique(labels)).issubset({-1, 1})
            or not np.isfinite(raw_scores).all()
        ):
            raise ValueError("Estimator returned invalid or misaligned anomaly outputs.")
        direction = contract["raw_score_directions"][payload.score_method]
        oriented_scores = orient_anomaly_scores(raw_scores, direction)
        spec = model_catalog.get_estimator_spec(manifest["estimator_id"], task_type="anomaly_detection")
        threshold = build_threshold_metadata(
            estimator,
            spec,
            contract["estimator_parameters"],
            raw_score_method=payload.score_method,
        )
        records = [
            AnomalyScoredRowRead(
                row_index=index,
                model_label=int(labels[index]),
                normalized_label="inlier" if int(labels[index]) == 1 else "anomaly",
                raw_score=float(raw_scores[index]),
                raw_score_method=payload.score_method,
                raw_score_direction=direction,
                anomaly_score=float(oriented_scores[index]),
            )
            for index in range(len(payload.records))
        ]
    except HTTPException:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_scoring_input", "message": str(exc)[:300]}) from None
    except Exception as exc:
        logger.warning("Anomaly scoring failed (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail={"code": "anomaly_scoring_failed", "message": "The saved anomaly model could not score these records in its verified environment."}) from None
    return AnomalyScoreResponse(
        estimator_id=str(manifest["estimator_id"]),
        threshold=threshold,
        records=records,
    )


@router.post(
    "/{session_id}/artifact/{artifact_id}/cluster-assignment",
    response_model=TargetlessClusterAssignmentRead,
)
def assign_targetless_clusters(
    session_id: str,
    artifact_id: str,
    payload: TargetlessClusterAssignmentRequest,
    db: DB,
    current_user: CurrentUser,
) -> TargetlessClusterAssignmentRead:
    """Assign new rows only when the owned clustering manifest declares predict."""
    session = _owned_session(session_id, db, current_user)
    artifact = crud.get_artifact(db, str(session.id), artifact_id)
    if artifact is None or artifact.artifact_type != "targetless_model":
        raise HTTPException(status_code=404, detail="Fitted clustering model not found")
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    try:
        manifest = validate_targetless_manifest(meta)
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    if manifest is None:
        raise HTTPException(status_code=409, detail={"code": "unverified_legacy_artifact", "message": "This legacy artifact has no verified capability manifest; retrain it before assigning new records."})
    if manifest.get("task_type") != "clustering":
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_task", "message": "Cluster assignment requires a clustering artifact."})
    if "predict" not in manifest.get("new_row_operations", []) or manifest.get("output_semantics", {}).get("predict") != "cluster_assignment":
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "This estimator only provides fitted-dataset clusters. DBSCAN and Agglomerative Clustering cannot assign new records."})
    if "predict" not in meta.get("supported_operations", []):
        raise HTTPException(status_code=409, detail={"code": "artifact_capability_mismatch", "message": "The registered artifact metadata does not declare new-row cluster assignment."})
    try:
        bundle = load_targetless_model_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    columns = bundle.get("input_columns")
    if not isinstance(columns, list) or not columns or any(not isinstance(column, str) for column in columns):
        raise HTTPException(status_code=409, detail={"code": "invalid_artifact_schema", "message": "The fitted model does not contain a supported feature schema."})
    expected = set(columns)
    for index, record in enumerate(payload.records):
        actual = set(record)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise HTTPException(status_code=422, detail={"code": "invalid_feature_schema", "message": f"Record {index + 1} must include exactly the fitted features. Missing: {missing[:20]}; unexpected: {extra[:20]}."})

    pipeline = bundle.get("pipeline")
    estimator = bundle.get("estimator")
    transform = getattr(pipeline, "transform", None)
    predict = getattr(estimator, "predict", None)
    if not callable(transform) or not callable(predict):
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "The fitted clustering pipeline cannot safely transform and assign new rows."})
    frame = pd.DataFrame(payload.records, columns=columns)
    try:
        matrix = transform(frame)
        if hasattr(matrix, "data") and hasattr(matrix.data, "nbytes"):
            matrix_bytes = int(matrix.data.nbytes)
        else:
            matrix_bytes = int(getattr(matrix, "nbytes", 0))
        if matrix_bytes > 64 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Transformed assignment input exceeds the 64 MiB request limit.")
        assignments = predict(matrix)
        if len(assignments) != len(payload.records):
            raise ValueError("Estimator returned an unexpected assignment count.")
        results = [{"row_index": index, "cluster_id": int(value)} for index, value in enumerate(assignments)]
    except HTTPException:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_assignment_input", "message": str(exc)[:300]}) from None
    except Exception as exc:
        logger.warning("Cluster assignment failed (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail={"code": "cluster_assignment_failed", "message": "The saved clustering model could not assign these records in its verified environment."}) from None
    return TargetlessClusterAssignmentRead(estimator_id=str(manifest["estimator_id"]), records=results)


def _dimensionality_reduction_model_manifest(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
) -> tuple[Any, dict[str, Any]]:
    session = _owned_session(session_id, db, current_user)
    artifact = crud.get_artifact(db, str(session.id), artifact_id)
    if artifact is None or artifact.artifact_type != "targetless_model":
        raise HTTPException(status_code=404, detail="Dimensionality reduction model not found")
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    run_id = meta.get("run_id")
    run = crud.get_run(db, run_id) if isinstance(run_id, str) else None
    if (
        run is None
        or str(run.session_id) != str(session.id)
        or str(run.requested_by) != str(session.user_id)
    ):
        raise HTTPException(status_code=404, detail="Dimensionality reduction model not found")
    try:
        manifest = validate_targetless_manifest(meta)
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    if manifest is None or manifest.get("manifest_schema_version") != 3 or manifest.get("task_type") != "dimensionality_reduction":
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_task", "message": "This operation requires a verified dimensionality reduction Manifest V3 model."})
    identity = manifest["dimensionality_reduction"]
    if (
        identity["run_id"] != str(run.id)
        or identity["session_id"] != str(session.id)
        or identity["owner_id"] != str(session.user_id)
        or meta.get("estimator_id") != manifest["estimator_id"]
    ):
        raise HTTPException(status_code=409, detail={"code": "artifact_identity_mismatch", "message": "The model manifest identity does not match its owner-scoped run."})
    if not isinstance(meta.get("artifact_sha256"), str):
        raise HTTPException(status_code=409, detail={"code": "malformed_artifact_metadata", "message": "The model artifact is missing its required checksum."})
    model_path = _stored_file_path(artifact.file_path, "Dimensionality reduction model", session_id=session_id, artifact=artifact)
    try:
        _verify_digest(model_path, meta.get("artifact_sha256"))
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    return artifact, manifest


def _validate_dr_records(
    records: list[dict[str, Any]],
    expected_columns: list[str],
    *,
    allow_strings: bool,
) -> list[dict[str, Any]]:
    expected = set(expected_columns)
    estimated_text_bytes = 0
    if not records or len(records) > 1_000:
        raise HTTPException(status_code=422, detail="Provide between 1 and 1,000 records.")
    for index, record in enumerate(records):
        if set(record) != expected:
            missing = sorted(expected - set(record))
            extra = sorted(set(record) - expected)
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "invalid_feature_schema",
                    "message": f"Record {index + 1} must contain exactly the manifest features. Missing: {missing[:20]}; unexpected: {extra[:20]}.",
                },
            )
        for name, value in record.items():
            if value is None or isinstance(value, (bool, int, str)):
                if isinstance(value, str):
                    estimated_text_bytes += len(value.encode("utf-8"))
                    if estimated_text_bytes > 64 * 1024 * 1024:
                        raise HTTPException(status_code=413, detail="Transform input exceeds the 64 MiB text budget.")
                if isinstance(value, str) and (not allow_strings or len(value) > 10_000):
                    raise HTTPException(status_code=422, detail={"code": "invalid_transform_input", "message": f"Record {index + 1} contains an unsupported string value for '{name}'."})
                continue
            if isinstance(value, float) and math.isfinite(value):
                continue
            raise HTTPException(status_code=422, detail={"code": "invalid_transform_input", "message": f"Record {index + 1} contains an unsupported or non-finite value for '{name}'."})
    return records


def _matrix_bytes(matrix: Any) -> int:
    if sparse.issparse(matrix):
        normalized = matrix.tocsr(copy=False)
        return int(normalized.data.nbytes + normalized.indices.nbytes + normalized.indptr.nbytes)
    return int(np.asarray(matrix).nbytes)


def _dimensionality_reduction_workspace_estimate(
    contract: dict[str, Any], row_count: int, *, operation: Literal["transform", "inverse_transform"]
) -> tuple[int, int]:
    prepared_features = len(contract["prepared_feature_names"])
    components = len(contract["output_feature_names"])
    fitted_rows = int(contract["input_shape"][0])
    estimator_id = str(contract.get("estimator_id", ""))
    itemsize = 8
    prepared_bytes = row_count * prepared_features * itemsize
    component_bytes = row_count * components * itemsize
    if operation == "inverse_transform":
        output_bytes = row_count * prepared_features * itemsize
        workspace = component_bytes + output_bytes * 3
        if estimator_id.endswith("kernel_pca"):
            workspace += row_count * fitted_rows * itemsize * 4
    else:
        output_bytes = component_bytes
        workspace = prepared_bytes * 2 + output_bytes
        if estimator_id.endswith("fast_ica"):
            workspace += prepared_features * prepared_features * itemsize * 6
        elif estimator_id.endswith("kernel_pca"):
            workspace += row_count * fitted_rows * itemsize * 4
        elif estimator_id.endswith("nmf"):
            workspace += (row_count + prepared_features) * components * itemsize * 3
        elif estimator_id.endswith("incremental_pca"):
            workspace += prepared_features * components * itemsize * 4
        elif estimator_id.endswith("truncated_svd"):
            workspace += max(row_count, prepared_features) * components * itemsize * 2
        elif contract.get("estimator_parameters", {}).get("svd_solver") == "covariance_eigh":
            workspace += prepared_features * prepared_features * itemsize * 4
        else:
            workspace += prepared_features * prepared_features * itemsize * 2
    preprocessing = contract.get("preprocessing", {})
    limits = preprocessing.get("resource_limits", {}) if isinstance(preprocessing, dict) else {}
    configured_mb = limits.get("max_memory_mb") if isinstance(limits, dict) else None
    budget = min(
        128 * 1024 * 1024,
        int(configured_mb) * 1024 * 1024 if isinstance(configured_mb, int) and configured_mb > 0 else 128 * 1024 * 1024,
    )
    return workspace, budget


@router.get(
    "/{session_id}/artifact/{artifact_id}/dimensionality-reduction/manifest",
    response_model=DimensionalityReductionManifestRead,
)
def get_dimensionality_reduction_manifest(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
) -> DimensionalityReductionManifestRead:
    """Return the owner-scoped, validated V3 contract needed by the Playground."""
    _, manifest = _dimensionality_reduction_model_manifest(session_id, artifact_id, db, current_user)
    contract = manifest["dimensionality_reduction"]
    return DimensionalityReductionManifestRead(
        estimator_id=manifest["estimator_id"],
        estimator_parameters=contract["estimator_parameters"],
        input_columns=contract["input_columns"],
        input_feature_schema=contract["input_feature_schema"],
        prepared_feature_names=contract["prepared_feature_names"],
        output_feature_names=contract["output_feature_names"],
        input_shape=contract["input_shape"],
        output_shape=contract["output_shape"],
        preprocessing=contract["preprocessing"],
        capabilities=contract["capabilities"],
        estimator_statistics=contract["estimator_statistics"],
        dependency_versions=manifest["dependency_versions"],
        dependency_compatibility="verified",
    )


@router.get(
    "/{session_id}/artifact/{artifact_id}/dimensionality-reduction",
    response_model=DimensionalityReductionSummaryRead,
)
def get_dimensionality_reduction_summary(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
) -> DimensionalityReductionSummaryRead:
    session = _owned_session(session_id, db, current_user)
    try:
        loaded = load_dimensionality_reduction_result_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    contract = loaded["manifest"]["dimensionality_reduction"]
    targetless = (loaded["artifact"].meta or {}).get("targetless_metadata", {})
    summary = targetless.get("dimensionality_reduction_summary", {}) if isinstance(targetless, dict) else {}
    return DimensionalityReductionSummaryRead(
        estimator_id=loaded["manifest"]["estimator_id"],
        fitted_row_count=int(contract["output_shape"][0]),
        input_shape=contract["input_shape"],
        output_shape=contract["output_shape"],
        input_feature_count=len(contract["input_columns"]),
        prepared_feature_count=len(contract["prepared_feature_names"]),
        component_count=len(contract["output_feature_names"]),
        output_feature_names=contract["output_feature_names"],
        source_row_scope=str(targetless.get("source_row_scope", loaded["source_row_scope"])),
        source_row_id_kind=str(targetless.get("source_row_id_kind", "unknown")),
        estimator_statistics=summary.get("estimator_statistics", contract["estimator_statistics"]),
        resource_estimates=summary.get("resource_estimates", {}),
    )


@router.get(
    "/{session_id}/artifact/{artifact_id}/dimensionality-reduction/preview",
    response_model=DimensionalityReductionResultsPageRead,
)
def get_dimensionality_reduction_preview(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    component_offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    component_limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> DimensionalityReductionResultsPageRead:
    if offset < 0 or offset > 1_000_000 or limit < 1 or limit > 200 or component_offset < 0 or component_offset > 1_000_000 or component_limit < 1 or component_limit > 50:
        raise HTTPException(status_code=422, detail="Use a row page size from 1 to 200 and a component page size from 1 to 50.")
    session = _owned_session(session_id, db, current_user)
    try:
        loaded = load_dimensionality_reduction_result_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    contract = loaded["manifest"]["dimensionality_reduction"]
    matrix = loaded["matrix"]
    mapping = loaded["source_row_mapping"]
    all_component_names = contract["output_feature_names"]
    if component_offset >= len(all_component_names):
        raise HTTPException(status_code=422, detail="The component offset is outside this result matrix.")
    component_names = all_component_names[component_offset : component_offset + component_limit]
    stop = min(len(mapping), offset + limit)
    items = []
    for row_index in range(min(offset, len(mapping)), stop):
        values = np.asarray(matrix[row_index], dtype=np.float64)
        if not np.isfinite(values).all():
            raise HTTPException(status_code=409, detail={"code": "corrupted_artifact", "message": "The stored projection contains non-finite values."})
        selected_values = values[component_offset : component_offset + len(component_names)]
        items.append(DimensionalityReductionRowRead(
            row_index=row_index,
            source_row_id=mapping[row_index],
            values={name: float(selected_values[index]) for index, name in enumerate(component_names)},
        ))
    return DimensionalityReductionResultsPageRead(
        source_row_scope=str(loaded["source_row_scope"]),
        offset=offset,
        limit=limit,
        total=len(mapping),
        component_names=component_names,
        items=items,
    )


@router.get("/{session_id}/artifact/{artifact_id}/dimensionality-reduction/export.csv")
def export_dimensionality_reduction_csv(
    session_id: str,
    artifact_id: str,
    db: DB,
    current_user: CurrentUser,
) -> StreamingResponse:
    session = _owned_session(session_id, db, current_user)
    try:
        loaded = load_dimensionality_reduction_result_artifact(
            db,
            session_id=str(session.id),
            artifact_id=artifact_id,
            user_id=str(current_user.id),
        )
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    contract = loaded["manifest"]["dimensionality_reduction"]
    matrix = loaded["matrix"]
    mapping = loaded["source_row_mapping"]

    def stream_rows():
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["row_index", "source_row_id", *contract["output_feature_names"]])
        yield buffer.getvalue()
        for start in range(0, len(mapping), 256):
            buffer.seek(0)
            buffer.truncate(0)
            writer = csv.writer(buffer)
            for index in range(start, min(start + 256, len(mapping))):
                values = np.asarray(matrix[index], dtype=np.float64)
                writer.writerow([index, safe_cell(mapping[index]), *[float(value) for value in values]])
            yield buffer.getvalue()

    return StreamingResponse(
        stream_rows(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="dimensionality_reduction_results.csv"'},
    )


@router.post(
    "/{session_id}/artifact/{artifact_id}/dimensionality-reduction/transform",
    response_model=DimensionalityReductionTransformResponse,
)
def transform_dimensionality_reduction_records(
    session_id: str,
    artifact_id: str,
    payload: DimensionalityReductionTransformRequest,
    db: DB,
    current_user: CurrentUser,
) -> DimensionalityReductionTransformResponse:
    artifact, manifest = _dimensionality_reduction_model_manifest(session_id, artifact_id, db, current_user)
    contract = manifest["dimensionality_reduction"]
    if "transform" not in manifest["new_row_operations"] or "transform" not in (artifact.meta or {}).get("supported_operations", []):
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "This model does not declare new-row transformation."})
    records = _validate_dr_records(payload.records, contract["input_columns"], allow_strings=True)
    workspace_estimate, workspace_budget = _dimensionality_reduction_workspace_estimate(
        {**contract, "estimator_id": manifest["estimator_id"]}, len(records), operation="transform"
    )
    if workspace_estimate > workspace_budget:
        raise HTTPException(status_code=413, detail="Transform workspace estimate exceeds the configured Playground budget. Reduce the row count or use fewer features/components.")
    try:
        request_bytes = len(json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Transform records must contain finite JSON values.") from None
    if request_bytes > 64 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Transform input exceeds the 64 MiB request limit.")
    try:
        bundle = load_targetless_model_artifact(db, session_id=str(artifact.session_id), artifact_id=artifact_id, user_id=str(current_user.id))
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    pipeline = bundle.get("pipeline")
    estimator = bundle.get("estimator")
    transform_pipeline = getattr(pipeline, "transform", None)
    transform_estimator = getattr(estimator, "transform", None)
    if not callable(transform_pipeline) or not callable(transform_estimator):
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "The saved preprocessing pipeline or estimator cannot transform new records."})
    try:
        matrix = transform_pipeline(pd.DataFrame(records, columns=contract["input_columns"]))
        matrix_shape = tuple(int(value) for value in matrix.shape)
        if matrix_shape != (len(records), len(contract["prepared_feature_names"])):
            raise ValueError("Preprocessing returned an incompatible prepared feature shape.")
        if _matrix_bytes(matrix) > 128 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Prepared transform input exceeds the 128 MiB Playground limit.")
        negative = bool(
            np.any(matrix.data < 0) if sparse.issparse(matrix) and matrix.data.size
            else np.any(np.asarray(matrix) < 0) if not sparse.issparse(matrix)
            else False
        )
        estimator_spec = model_catalog.validate_dimensionality_reduction_input(
            manifest["estimator_id"],
            n_samples=max(
                len(records),
                int(contract["estimator_parameters"].get("n_components", 2)) + 1,
            ),
            n_features=len(contract["prepared_feature_names"]),
            input_format="sparse" if sparse.issparse(matrix) else "dense",
            parameters=contract["estimator_parameters"],
            contains_negative_values=negative,
            required_operation="transform",
        )
        if estimator_spec.id == "dimensionality_reduction.fast_ica" and sparse.issparse(matrix):
            dense_bytes = len(records) * len(contract["prepared_feature_names"]) * 8
            if dense_bytes > 128 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="FastICA dense transform input exceeds the 128 MiB Playground limit.")
            matrix = matrix.toarray()
        output = np.asarray(transform_estimator(matrix))
        if (
            output.ndim != 2
            or output.shape != (len(records), len(contract["output_feature_names"]))
            or not np.issubdtype(output.dtype, np.number)
            or not np.isfinite(output).all()
        ):
            raise ValueError("The estimator returned malformed or non-finite transformed values.")
    except HTTPException:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_transform_input", "message": str(exc)[:300]}) from None
    except Exception as exc:
        logger.warning("Dimensionality reduction transform failed (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail={"code": "dimensionality_reduction_transform_failed", "message": "The saved dimensionality reduction model could not transform these records in its verified environment."}) from None
    return DimensionalityReductionTransformResponse(
        estimator_id=manifest["estimator_id"],
        output_feature_names=contract["output_feature_names"],
        records=[
            {name: float(value) for name, value in zip(contract["output_feature_names"], row, strict=True)}
            for row in output
        ],
    )


@router.post(
    "/{session_id}/artifact/{artifact_id}/dimensionality-reduction/inverse-transform",
    response_model=DimensionalityReductionInverseResponse,
)
def inverse_transform_dimensionality_reduction_records(
    session_id: str,
    artifact_id: str,
    payload: DimensionalityReductionInverseRequest,
    db: DB,
    current_user: CurrentUser,
) -> DimensionalityReductionInverseResponse:
    artifact, manifest = _dimensionality_reduction_model_manifest(session_id, artifact_id, db, current_user)
    contract = manifest["dimensionality_reduction"]
    if not contract["capabilities"]["inverse_transform"] or "inverse_transform" not in manifest["inference_operations"]:
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "This model configuration does not support inverse transformation."})
    component_names = contract["output_feature_names"]
    prepared_names = contract["prepared_feature_names"]
    if len(payload.records) * len(component_names) * 16 > 64 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Inverse transform input exceeds the 64 MiB Playground limit.")
    values = []
    for row_index, record in enumerate(payload.records):
        if list(record) != component_names:
            if set(record) != set(component_names):
                raise HTTPException(status_code=422, detail={"code": "invalid_component_schema", "message": f"Record {row_index + 1} must contain exactly the fitted components."})
        row = []
        for name in component_names:
            value = record[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise HTTPException(status_code=422, detail={"code": "invalid_inverse_input", "message": f"Record {row_index + 1} contains a non-finite component value."})
            row.append(float(value))
        values.append(row)
    workspace_estimate, workspace_budget = _dimensionality_reduction_workspace_estimate(
        {**contract, "estimator_id": manifest["estimator_id"]}, len(values), operation="inverse_transform"
    )
    if workspace_estimate > workspace_budget:
        raise HTTPException(status_code=413, detail="Inverse transform workspace estimate exceeds the configured Playground budget.")
    try:
        bundle = load_targetless_model_artifact(db, session_id=str(artifact.session_id), artifact_id=artifact_id, user_id=str(current_user.id))
    except TargetlessArtifactError as exc:
        raise _targetless_compatibility_http_error(exc) from None
    inverse = getattr(bundle.get("estimator"), "inverse_transform", None)
    if not callable(inverse):
        raise HTTPException(status_code=409, detail={"code": "unsupported_artifact_operation", "message": "The saved estimator does not provide inverse transformation."})
    try:
        output = np.asarray(inverse(np.asarray(values, dtype=np.float64)))
        if (
            output.ndim != 2
            or output.shape != (len(values), len(prepared_names))
            or not np.issubdtype(output.dtype, np.number)
            or not np.isfinite(output).all()
        ):
            raise ValueError("The estimator returned malformed or non-finite reconstructed values.")
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_inverse_input", "message": str(exc)[:300]}) from None
    except Exception as exc:
        logger.warning("Dimensionality reduction inverse transform failed (error_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=409, detail={"code": "dimensionality_reduction_inverse_failed", "message": "The saved dimensionality reduction model could not inverse transform these components."}) from None
    return DimensionalityReductionInverseResponse(
        estimator_id=manifest["estimator_id"],
        output_feature_names=prepared_names,
        records=[
            {name: float(value) for name, value in zip(prepared_names, row, strict=True)}
            for row in output
        ],
    )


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
    idempotency_key: Annotated[
        str | None, Header(alias="Idempotency-Key", max_length=255)
    ] = None,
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
    # Idempotent replay: a previous generation with this key returns
    # its artifact instead of generating a duplicate (CR2-07).
    if idempotency_key is not None and not idempotency_key.strip():
        # Same contract as the chat/run routes: a blank key is a client
        # error, not a silently unkeyed generation.
        raise HTTPException(400, "Idempotency-Key cannot be blank")
    clean_key = idempotency_key.strip() if idempotency_key else None
    if clean_key:
        from app.db.models import Artifact as _Artifact

        existing = db.scalars(
            select(_Artifact).where(
                _Artifact.session_id == session_id,
                _Artifact.artifact_type == "report",
                _Artifact.meta["report_idempotency_key"].as_string() == clean_key,
            )
        ).first()
        if existing is not None:
            meta = existing.meta if isinstance(existing.meta, dict) else {}
            stored_run_id = (
                meta.get("run_id")
                if isinstance(meta.get("run_id"), str)
                else None
            )
            if (
                payload.run_id is not None
                and stored_run_id is not None
                and stored_run_id != payload.run_id
            ):
                # Same convention as the run routes: one key names one
                # request; reusing it for another run is a conflict,
                # not a replay of the other run's report.
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "idempotency_key_reused",
                        "message": (
                            "This idempotency key was already used for "
                            "a different report request."
                        ),
                    },
                )
            # Gate 5: replay must agree with the list/download routes.
            # Formats come from files that still resolve under storage
            # (not from recorded suffixes), and the status is derived
            # from those formats instead of always claiming success.
            formats = [
                report_format
                for report_format in ("pdf", "html")
                if _report_format_path(existing, report_format, session_id) is not None
            ]
            if "pdf" in formats:
                replay_status = "success"
            elif formats == ["html"]:
                replay_status = "html_only"
            else:
                replay_status = "failed"
                response.status_code = 502
            return ReportGenerationResponse(
                report_id=session_id,
                run_id=stored_run_id or report_run_id,
                artifact_id=str(existing.id),
                report_mode=payload.report_mode,
                status=replay_status,
                formats=formats,
                download_filenames={
                    fmt: dataset_artifact_filename(session.name, "report", fmt)
                    for fmt in formats
                },
                generated_at=existing.created_at,
                error_code=(
                    "report_artifact_missing"
                    if replay_status == "failed"
                    else None
                ),
                message=(
                    "The previously generated report file is no longer "
                    "available."
                    if replay_status == "failed"
                    else None
                ),
            )

    report_lock_key = (session_id, report_run_id or "", payload.report_mode)
    lock = _acquire_report_lock(report_lock_key)
    if lock is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "report_generation_in_progress",
                "message": "A report is already being generated for this session.",
            },
        )
    try:
        # Storage quota is checked before writing new artifacts.
        from app.services.session_service import user_storage_usage_bytes

        if user_storage_usage_bytes(db, str(current_user.id)) >= (
            settings.MAX_STORAGE_BYTES_PER_USER
        ):
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "storage_quota_reached",
                    "message": "Storage quota reached. Delete an existing dataset before generating another report.",
                },
            )
        result = _generate_report(
            session_id=session_id,
            session=session,
            report_run_id=report_run_id,
            payload=payload,
            db=db,
            current_user=current_user,
            response=response,
        )
        if clean_key and result.artifact_id:
            artifact = crud.get_artifact(db, session_id, result.artifact_id)
            if artifact is not None:
                meta = dict(artifact.meta) if isinstance(artifact.meta, dict) else {}
                meta["report_idempotency_key"] = clean_key
                artifact.meta = meta
                db.commit()
        return result
    finally:
        _release_report_lock(report_lock_key, lock)


def _generate_report(
    *,
    session_id: str,
    session,
    report_run_id: str | None,
    payload: ReportGenerationRequest,
    db: DB,
    current_user: CurrentUser,
    response: Response,
) -> ReportGenerationResponse:
    if getattr(session, "modality", "tabular") == "image":
        # Image reports come from the recorded image run facts, inside
        # the same report artifact/download structure as tabular reports.
        if report_run_id is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Train an image model first; the image report is "
                    "generated from a completed training run."
                ),
            )
        from app.services.image_report_service import (
            ImageReportError,
            generate_image_report,
        )

        run = crud.get_run(db, report_run_id)
        try:
            result = generate_image_report(
                db, session=session, run=run, user_id=str(current_user.id)
            )
        except ImageReportError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=str(exc)
            ) from exc
    else:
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
    formats = []
    if result.get("artifact_registered"):
        if result.get("pdf_path"):
            formats.append("pdf")
        if result.get("html_path"):
            formats.append("html")

    # Gate 5: normalize the internal generator result into the public
    # contract. Status is derived from the registered formats so the
    # response can never claim success with nothing downloadable (or
    # html_only while advertising a PDF); a generator outcome without
    # a registered artifact is a 502 failure with a stable code.
    error_code = result.get("error_code")
    message = result.get("message")
    if status_value == "failed" or not formats:
        status_value = "failed"
        formats = []
        response.status_code = 502
        if not isinstance(error_code, str) or not error_code:
            error_code = "report_generation_failed"
        if not isinstance(message, str) or not message:
            message = "The report could not be generated."
    else:
        status_value = "success" if "pdf" in formats else "html_only"
        error_code = None
        if not isinstance(message, str):
            message = None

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

    artifact_id = result.get("artifact_id")
    generated_at = result.get("generated_at")
    if isinstance(generated_at, str):
        try:
            generated_at = datetime.fromisoformat(
                generated_at.replace("Z", "+00:00")
            )
        except ValueError:
            generated_at = None
    elif not isinstance(generated_at, datetime):
        generated_at = None

    return ReportGenerationResponse(
        report_id=session_id,
        run_id=response_run_id,
        artifact_id=str(artifact_id) if artifact_id is not None else None,
        report_mode=payload.report_mode,
        status=status_value,
        formats=formats,
        download_filenames=download_filenames,
        generated_at=generated_at,
        error_code=error_code,
        message=message,
    )


@router.get("/{session_id}/report")
def download_report(
    session_id: str,
    db: DB,
    current_user: CurrentUser,
    run_id: Annotated[
        str | None, Query(min_length=1, max_length=128)
    ] = None,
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
    run_id: Annotated[
        str | None, Query(min_length=1, max_length=128)
    ] = None,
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


@router.get("/{session_id}/runs/{run_id}/notebook/export")
def export_portable_notebook(
    session_id: str,
    run_id: str,
    db: DB,
    current_user: CurrentUser,
    environment: Literal["download", "colab", "kaggle"] = "download",
) -> Response:
    """Export a self-contained Colab/Kaggle/local notebook for an owned run.

    The notebook is generated from the configuration recorded with the run
    only. It contains no dataset rows or credentials; transferring the
    dataset to an external provider remains the user's explicit decision.
    """
    session = _owned_session(session_id, db, current_user)
    run = _owned_run(session_id, session, run_id, db, "Notebook")
    if run.status not in {"succeeded", "partially_completed"}:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "run_not_completed",
                "message": "Wait for the run to finish before exporting its notebook.",
            },
        )
    from app.core.portable_notebook import PortableNotebookError
    from app.services.notebook_export import export_notebook

    try:
        notebook, filename = export_notebook(session, run, environment)
    except PortableNotebookError as exc:
        # Canonical safe messages per code: the dynamic exception text
        # is replaced by the generic handler otherwise, leaving the
        # user with an unactionable validation_error.
        safe_messages = {
            "missing_reproducibility_metadata": (
                "This run is missing the recorded configuration needed to "
                "reproduce it in a notebook."
            ),
            "unsupported_split_strategy": (
                "This run's split strategy cannot be reproduced in a "
                "portable notebook."
            ),
            "unsupported_run_configuration": (
                "This run's recorded configuration cannot be reproduced "
                "in a portable notebook."
            ),
        }
        raise HTTPException(
            status_code=422,
            detail={
                "code": exc.code,
                "message": safe_messages.get(
                    exc.code, safe_messages["unsupported_run_configuration"]
                ),
            },
        ) from None
    return Response(
        content=json.dumps(notebook, ensure_ascii=False, indent=2) + "\n",
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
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

    path = _stored_file_path(session.source_path, "Dataset", session_id=session_id)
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
