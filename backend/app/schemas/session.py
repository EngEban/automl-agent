"""
Pydantic schemas for sessions.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class SessionCreateURL(BaseModel):
    """Create a session from a URL."""
    name: str = Field(..., min_length=1, max_length=255)
    url: str = Field(..., min_length=1, max_length=2048, description="Direct URL to CSV/TSV/JSON/Excel or a ZIP archive")
    target_column: Optional[str] = Field(None, max_length=255)
    notes: Optional[str] = Field(None, max_length=5000)
    delimiter: Literal["auto", ",", "\t", ";", "|"] = "auto"
    has_header: bool = True
    archive_member: Optional[str] = Field(None, max_length=1024)
    expected_sha256: Optional[str] = Field(None, pattern=r"^[a-f0-9]{64}$")
    preview_id: Optional[str] = Field(None, min_length=32, max_length=32, pattern=r"^[a-f0-9]{32}$")


class SessionURLPreviewRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)
    delimiter: Literal["auto", ",", "\t", ";", "|"] = "auto"
    has_header: bool = True
    archive_member: Optional[str] = Field(None, max_length=1024)


class SessionURLPreviewRead(BaseModel):
    archive_members: list[str] = Field(default_factory=list)
    requires_archive_member: bool = False
    row_count: Optional[int] = None
    columns: list[str] = Field(default_factory=list)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    source_sha256: str
    preview_id: Optional[str] = None


class UCIImportPreviewRequest(BaseModel):
    reference: str = Field(..., min_length=1, max_length=2048)


class UCIImportColumn(BaseModel):
    name: str
    role: Literal["Feature", "Target"]
    data_type: str
    description: Optional[str] = None
    units: Optional[str] = None
    missing_count: int


class UCIImportPreviewRead(BaseModel):
    import_supported: bool = True
    fallback_required: bool = False
    message: Optional[str] = None
    preview_id: Optional[str] = None
    uci_id: Optional[int] = None
    name: Optional[str] = None
    description: Optional[str] = None
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    columns: list[UCIImportColumn] = Field(default_factory=list)
    target_columns: list[str] = Field(default_factory=list)
    suggested_target: Optional[str] = None
    id_columns: list[str] = Field(default_factory=list)
    missing_total: int = 0
    missing_per_column: dict[str, int] = Field(default_factory=dict)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    variables: list[dict[str, Any]] = Field(default_factory=list)


class UCIImportCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    preview_id: str = Field(..., min_length=32, max_length=32, pattern=r"^[a-f0-9]{32}$")
    target_column: Optional[str] = Field(None, max_length=255)
    notes: Optional[str] = Field(None, max_length=5000)


class ImageImportURLRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    url: str = Field(..., min_length=1, max_length=2048)
    notes: Optional[str] = Field(None, max_length=5000)


class ImageImportKaggleRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    kaggle_ref: str = Field(..., min_length=1, max_length=2048)
    notes: Optional[str] = Field(None, max_length=5000)


class ImageImportUCIRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    reference: str = Field(..., min_length=1, max_length=2048)
    notes: Optional[str] = Field(None, max_length=5000)


class ImageSampleRequest(BaseModel):
    name: str = Field(default="Sample shapes", min_length=1, max_length=255)
    notes: Optional[str] = Field(None, max_length=5000)


class ImageArchivePreviewRead(BaseModel):
    total_images: int
    classes: list[dict[str, Any]] = Field(default_factory=list)
    source_splits: dict[str, int] = Field(default_factory=dict)
    min_images_per_class: int
    classes_below_minimum: dict[str, int] = Field(default_factory=dict)
    importable: bool


class SessionQuotaRead(BaseModel):
    datasets_used: int
    datasets_limit: int
    storage_bytes_used: int
    storage_bytes_limit: int
    image_datasets: int = 0
    tabular_datasets: int = 0


class SessionRead(BaseModel):
    """Full session view."""
    id: str
    name: str
    modality: Literal["tabular", "image"] = "tabular"
    source_type: str
    target_column: Optional[str] = None
    task_type: Optional[str] = None
    status: str
    dataset_meta: dict[str, Any] = Field(default_factory=dict)
    source: Optional[dict[str, Any]] = None
    notes: Optional[str] = None
    archived_at: Optional[datetime] = None
    current_dataset_version_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}

    @model_validator(mode="after")
    def _derive_source(self) -> "SessionRead":
        if self.source is None and isinstance(self.dataset_meta, dict):
            source = self.dataset_meta.get("source")
            if isinstance(source, dict):
                self.source = source
            elif self.dataset_meta.get("original_filename"):
                self.source = {
                    "type": self.source_type,
                    "original_filename": self.dataset_meta["original_filename"],
                }
        return self


class SessionListItem(BaseModel):
    """Lightweight session view for list endpoints.

    CR4-15: carries updated_at and slim dataset counts so list
    consumers (dashboard) do not fan out one detail request per
    session just to render row/column/image counts.
    """
    id: str
    name: str
    modality: Literal["tabular", "image"] = "tabular"
    source_type: str
    status: str
    target_column: Optional[str] = None
    task_type: Optional[str] = None
    archived_at: Optional[datetime] = None
    created_at: datetime
    updated_at: Optional[datetime] = None
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    total_images: Optional[int] = None
    class_count: Optional[int] = None

    model_config = {"from_attributes": True}

    @model_validator(mode="before")
    @classmethod
    def _derive_counts(cls, data: Any) -> Any:
        meta = None
        if isinstance(data, dict):
            meta = data.get("dataset_meta")
            if not isinstance(meta, dict):
                return data
            data = dict(data)
        else:
            meta = getattr(data, "dataset_meta", None)
            if not isinstance(meta, dict):
                return data
            data = {
                field: getattr(data, field, None)
                for field in (
                    "id", "name", "modality", "source_type", "status",
                    "target_column", "task_type", "archived_at",
                    "created_at", "updated_at",
                )
            }

        def _count(*keys: str) -> Optional[int]:
            for key in keys:
                value = meta.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    return value
            return None

        loading = meta.get("loading_metadata")
        original_rows = (
            loading.get("original_row_count")
            if isinstance(loading, dict)
            else None
        )
        data.setdefault("row_count", _count("n_rows") or (
            original_rows
            if isinstance(original_rows, int) and original_rows >= 0
            else None
        ))
        data.setdefault("column_count", _count("n_columns"))
        data.setdefault("total_images", _count("total_images"))
        classes = meta.get("classes")
        data.setdefault(
            "class_count", len(classes) if isinstance(classes, list) else None
        )
        return data

class SessionCreateKaggle(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    kaggle_ref: str = Field(..., min_length=1, max_length=2048, description="Kaggle dataset ID or dataset URL")
    target_column: Optional[str] = Field(None, max_length=255)
    notes: Optional[str] = Field(None, max_length=5000)


class SessionRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    notes: Optional[str] = Field(None, max_length=5000)


class SessionDeleteResult(BaseModel):
    deleted: bool
    cleanup_pending: bool = False
    preserved_prediction_history_count: int = 0


class SessionDeleteRequest(BaseModel):
    confirmation_phrase: str = Field(min_length=1, max_length=64)
    dependency_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")


class SessionDeletePreviewSession(BaseModel):
    id: str
    name: str
    source_type: str
    status: str
    archived_at: Optional[datetime] = None


class SessionDeletePreviewRun(BaseModel):
    id: str
    status: str
    current_step: Optional[str] = None
    created_at: datetime


class SessionDeletePreviewExperiment(BaseModel):
    id: str
    name: str
    run_id: str
    created_at: datetime


class SessionDeletePreviewModelVersion(BaseModel):
    id: str
    model_name: str
    version: int
    artifact_available: bool


class SessionDeletePreviewArtifact(BaseModel):
    id: str
    artifact_type: str
    name: str
    run_id: Optional[str] = None
    size_bytes: Optional[int] = None
    shared_with_other_sessions: bool = False


class SessionDeletePreviewStorageFile(BaseModel):
    name: str
    size_bytes: int
    shared_with_other_sessions: bool = False


class SessionDeletePreviewRecordCounts(BaseModel):
    dataset_sources: int = 0
    recent_usage_entries: int = 0
    messages: int = 0
    operations: int = 0
    run_events: int = 0
    analysis_plans: int = 0


class SessionDeletePreview(BaseModel):
    session: SessionDeletePreviewSession
    runs: list[SessionDeletePreviewRun] = Field(default_factory=list)
    blocking_runs: list[SessionDeletePreviewRun] = Field(default_factory=list)
    experiments: list[SessionDeletePreviewExperiment] = Field(default_factory=list)
    model_versions: list[SessionDeletePreviewModelVersion] = Field(default_factory=list)
    artifacts: list[SessionDeletePreviewArtifact] = Field(default_factory=list)
    storage_files: list[SessionDeletePreviewStorageFile] = Field(default_factory=list)
    record_counts: SessionDeletePreviewRecordCounts = Field(
        default_factory=SessionDeletePreviewRecordCounts
    )
    preserved_prediction_history_count: int = 0
    unsafe_storage_paths: list[str] = Field(default_factory=list)
    active_session_status: Optional[str] = None
    safe_to_delete: bool = True
    can_delete: bool = True
    dependency_fingerprint: str
    confirmation_phrase: str


class SessionRecentDismissalResult(BaseModel):
    dismissed: bool
