"""
Pydantic schemas for chat.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)

from app.schemas.execution_configuration import ExecutionOptions
from app.schemas.reports import ReportMode


class AnalysisOptions(ExecutionOptions):
    """Validated, structured controls for an Advanced Mode analysis."""

    # Durable recommendation the owner explicitly approved in Advanced Mode.
    # The server reserves it for the run and executes only the stored
    # configuration plus its approved fallback plan; it cannot be combined
    # with a manual selector or an opt-out, which would contradict it.
    feature_selection_recommendation_id: StrictStr | None = Field(
        default=None,
        pattern=(
            r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
        ),
    )

    @model_validator(mode="after")
    def recommendation_is_exclusive(self):
        if self.feature_selection_recommendation_id is not None and (
            self.feature_selection is not None
            or self.feature_selection_opt_out is not None
        ):
            raise ValueError(
                "feature_selection_recommendation_id cannot be combined with "
                "a manual feature_selection configuration or "
                "feature_selection_opt_out."
            )
        return self


class ChatRequest(BaseModel):
    """User sends a message to the agent."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=20_000)
    mode: Literal["simple", "advanced"] = "simple"
    analysis_options: AnalysisOptions | None = None
    report_mode: ReportMode | None = None

    @field_validator("message")
    @classmethod
    def message_must_contain_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank.")
        return value.strip()

    @field_validator("analysis_options")
    @classmethod
    def options_require_advanced_mode(cls, value, info):
        if value is not None and info.data.get("mode", "simple") != "advanced":
            # Simple mode accepts exactly one option: opting out of the
            # automatic feature selector. Anything else stays Advanced-only.
            provided = value.model_dump(exclude_none=True)
            if set(provided) != {"feature_selection_opt_out"}:
                raise ValueError("analysis_options are available only in advanced mode.")
        return value


class ToolCallRecord(BaseModel):
    """One tool invocation performed during an agent turn."""
    name: str
    arguments: dict[str, Any] = {}
    result: Optional[dict[str, Any]] = None


class ChatResponse(BaseModel):
    """Agent's reply for one turn."""
    session_id: str
    content: str
    iterations: int
    tool_calls: list[ToolCallRecord] = []


class MessageRead(BaseModel):
    """One persisted chat message."""
    id: str
    role: str
    content: str
    created_at: datetime

    model_config = {"from_attributes": True}
