"""Validated report-generation API contracts."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)

ReportMode = Literal["standard"]
StoredReportMode = Literal["standard", "ai"]
ReportFormat = Literal["pdf", "html"]
# Vocabulary persisted in report artifact metadata and projected by the
# artifact list/latest endpoints; the frontend narrows to the same union.
ReportGenerationStatus = Literal["success", "html_only", "failed"]
# Download filenames are keyed by report format, plus the reproduction
# notebook generated alongside a tabular report when one was produced.
ReportDownloadFilenameKey = Literal["pdf", "html", "notebook"]


class ReportGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_mode: ReportMode = "standard"
    run_id: StrictStr | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("run_id", mode="after")
    @classmethod
    def _run_id_must_not_be_blank(cls, value: str | None) -> str | None:
        # A whitespace-only run_id is a validation error, not a
        # not-found run; surrounding whitespace is not significant.
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("run_id must not be blank")
        return stripped


class ReportGenerationResponse(BaseModel):
    report_id: StrictStr
    run_id: StrictStr | None = None
    artifact_id: StrictStr | None = None
    report_mode: ReportMode
    status: ReportGenerationStatus
    formats: list[ReportFormat] = Field(default_factory=list)
    download_filenames: dict[ReportDownloadFilenameKey, str] = Field(
        default_factory=dict
    )
    generated_at: datetime | None = None
    error_code: StrictStr | None = None
    message: StrictStr | None = None

    @model_validator(mode="after")
    def _status_and_formats_must_agree(self) -> ReportGenerationResponse:
        # Gate 5 contract: status and formats describe the same outcome
        # on every path (fresh generation and idempotent replay), so a
        # client never sees "success" with nothing to download or a
        # "failed" result advertising report files.
        if len(set(self.formats)) != len(self.formats):
            raise ValueError("formats must not contain duplicates")
        if self.status == "success" and "pdf" not in self.formats:
            raise ValueError("a successful report must include the pdf format")
        if self.status == "html_only" and self.formats != ["html"]:
            raise ValueError("an html_only report must include only the html format")
        if self.status == "failed" and self.formats:
            raise ValueError("a failed report must not advertise report formats")
        if self.status == "failed" and not self.error_code:
            raise ValueError("a failed report must carry an error_code")
        missing_filenames = [
            report_format
            for report_format in self.formats
            if report_format not in self.download_filenames
        ]
        if missing_filenames:
            raise ValueError("every report format must carry a download filename")
        return self
