from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, EmailStr, Field, field_validator

class UserBase(BaseModel):
    email: EmailStr

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        return value.strip().casefold() if isinstance(value, str) else value

class UserCreate(UserBase):
    password: str = Field(..., min_length=8)

    @field_validator("password")
    @classmethod
    def bcrypt_length(cls, value: str) -> str:
        # bcrypt silently ignores input past 72 bytes; reject instead of
        # storing a password whose suffix has no effect.
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes")
        return value

class UserLogin(UserBase):
    password: str

class UserRead(UserBase):
    id: str
    is_active: bool
    push_subscription: Optional[dict] = None # <--- تم التعديل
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


class PushSubscription(BaseModel):
    """Bounded Web Push subscription; stored verbatim on the user row."""

    endpoint: str = Field(min_length=1, max_length=2048)
    expirationTime: Optional[int] = None
    keys: PushSubscriptionKeys
