"""Request/response schemas for direct Colab/Kaggle notebook handoff.

Provider secrets are write-only: the Kaggle token is accepted once and
never echoed back in any response schema.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GoogleDriveHandoffStatus(BaseModel):
    configured: bool
    connected: bool
    account_hint: str | None = None


class KaggleHandoffStatus(BaseModel):
    configured: bool
    connected: bool
    username: str | None = None


class NotebookHandoffStatus(BaseModel):
    google_drive: GoogleDriveHandoffStatus
    kaggle: KaggleHandoffStatus


class GoogleConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Relative frontend path (e.g. /results?session_id=..&run_id=..) to
    # return to after OAuth; validated server-side, never an absolute URL.
    return_to: str | None = Field(default=None, max_length=512)


class GoogleConnectResponse(BaseModel):
    authorization_url: str


class KaggleConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    token: str = Field(min_length=1, max_length=512)

    @field_validator("username", "token")
    @classmethod
    def strip_value(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("value must not be blank")
        return stripped

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        if any(char.isspace() or char in "/\\" for char in value):
            raise ValueError("username is invalid")
        return value


class NotebookOpenResponse(BaseModel):
    url: str
    provider: str
    reused: bool
    copied_due_to_user_edits: bool = False
    internet_enabled: bool | None = None
    internet_note: str | None = None
    warning: str | None = None
