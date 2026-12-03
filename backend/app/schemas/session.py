"""
Pydantic schemas for sessions.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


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


class SessionRead(BaseModel):
    """Full session view."""
    id: str
    name: str
    source_type: str
    target_column: Optional[str] = None
    task_type: Optional[str] = None
    status: str
    dataset_meta: dict[str, Any] = Field(default_factory=dict)
    notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class SessionListItem(BaseModel):
    """Lightweight session view for list endpoints."""
    id: str
    name: str
    source_type: str
    status: str
    target_column: Optional[str] = None
    task_type: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}

class SessionCreateKaggle(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    kaggle_ref: str = Field(..., min_length=1, max_length=2048, description="Kaggle dataset ID or dataset URL")
    target_column: Optional[str] = Field(None, max_length=255)
    notes: Optional[str] = Field(None, max_length=5000)


class SessionRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)


class SessionDeleteResult(BaseModel):
    deleted: bool
    cleanup_pending: bool = False
