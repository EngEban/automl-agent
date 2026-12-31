from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, EmailStr, Field, field_validator

from app.utils.emails import normalize_email as _normalize_email

class UserBase(BaseModel):
    email: EmailStr

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        return _normalize_email(value) if isinstance(value, str) else value

class UserCreate(UserBase):
    password: str = Field(..., min_length=8)
    # PUX-08: Beta terms/privacy consent and optional invite code.
    terms_accepted: bool = False
    invite_code: str | None = Field(default=None, max_length=128)

    @field_validator("password")
    @classmethod
    def bcrypt_length(cls, value: str) -> str:
        # bcrypt silently ignores input past 72 bytes; reject instead of
        # storing a password whose suffix has no effect.
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes")
        return value

class UserLogin(UserBase):
    # BE-38: bound before bcrypt. A >72-byte password can never match
    # a stored hash (registration rejects them), so reject at schema
    # level instead of spending bcrypt time / surfacing a generic
    # credential error for an unbounded input.
    password: str = Field(min_length=1, max_length=72)

    @field_validator("password")
    @classmethod
    def bcrypt_length(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes")
        return value

class UserRead(UserBase):
    id: str
    display_name: str | None = None
    is_active: bool
    # push_subscription is stored server-side only; echoing it in every
    # login/me response served no client need (CR2-17).
    created_at: datetime

    model_config = {"from_attributes": True}

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserRead

class GoogleAuthRequest(BaseModel):
    code: str
    redirect_uri: str = "postmessage"

class EmailRequest(UserBase):
    pass


class PasswordResetRequest(BaseModel):
    token: str = Field(min_length=10, max_length=4096)
    password: str = Field(min_length=8, max_length=72)

    @field_validator("password")
    @classmethod
    def bcrypt_length(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes")
        return value


class PushSubscriptionKeys(BaseModel):
    p256dh: str = Field(min_length=1, max_length=512)
    auth: str = Field(min_length=1, max_length=512)


# Known Web Push service hosts. Anything else is rejected so a stored
# endpoint can never become an SSRF target for a future sender.
_PUSH_ENDPOINT_HOSTS = frozenset({
    "fcm.googleapis.com",
    "updates.push.services.mozilla.com",
    "web.push.apple.com",
})
_PUSH_ENDPOINT_SUFFIXES = (".notify.windows.com", ".push.apple.com")


class PushSubscription(BaseModel):
    """Bounded Web Push subscription from a known push service."""

    endpoint: str = Field(min_length=1, max_length=2048)
    expirationTime: Optional[int] = None
    keys: PushSubscriptionKeys

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        from urllib.parse import urlsplit

        parsed = urlsplit(value.strip())
        host = (parsed.hostname or "").lower()
        if (
            parsed.scheme != "https"
            or not host
            or parsed.username
            or parsed.password
            or parsed.port not in (None, 443)
            or not (
                host in _PUSH_ENDPOINT_HOSTS
                or host.endswith(_PUSH_ENDPOINT_SUFFIXES)
            )
        ):
            raise ValueError("Push endpoint must be an https URL of a known push service.")
        return value.strip()


class DisplayNameUpdate(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)

    @field_validator("display_name", mode="before")
    @classmethod
    def clean_display_name(cls, value):
        if not isinstance(value, str):
            return value
        cleaned = " ".join(value.split())
        if not cleaned or any(ord(ch) < 32 for ch in cleaned):
            raise ValueError("Display name must be non-empty printable text")
        return cleaned
