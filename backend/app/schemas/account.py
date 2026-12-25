from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, field_validator


class AccountProfileRead(BaseModel):
    id: str
    email: EmailStr
    pending_email: EmailStr | None = None
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class AccountProfileUpdate(BaseModel):
    email: EmailStr
    current_password: str = Field(min_length=1, max_length=1024)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=8, max_length=1024)

    @field_validator("new_password")
    @classmethod
    def bcrypt_length(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes")
        return value


class DeactivateAccountRequest(BaseModel):
    # Optional: Google-only accounts have no password; the authenticated
    # session plus the DEACTIVATE confirmation is their re-authentication.
    current_password: str = Field(default="", max_length=1024)
    confirmation: str = Field(min_length=1, max_length=32)


class AccountSessionRead(BaseModel):
    id: str
    created_at: datetime
    last_activity_at: datetime
    expires_at: datetime
    is_current: bool
