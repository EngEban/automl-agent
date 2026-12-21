"""Validated report-generation API contracts."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

ReportMode = Literal["standard"]
StoredReportMode = Literal["standard", "ai"]
ReportFormat = Literal["pdf", "html"]


class ReportGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_mode: ReportMode = "standard"
    run_id: StrictStr | None = Field(default=None, min_length=1, max_length=128)


class ReportGenerationResponse(BaseModel):
    report_id: StrictStr
    run_id: StrictStr | None = None
    artifact_id: StrictStr | None = None
    report_mode: ReportMode
    status: Literal["success", "html_only", "failed"]
    formats: list[ReportFormat] = Field(default_factory=list)
    download_filenames: dict[str, str] = Field(default_factory=dict)
    generated_at: datetime | None = None
    error_code: StrictStr | None = None
    message: StrictStr | None = None
