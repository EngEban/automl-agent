from __future__ import annotations
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import httpx
from jose import JWTError, jwt
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.crud import get_user_by_email, create_user
from app.db.models import User

logger = logging.getLogger(__name__)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8"),
        )
    except (ValueError, TypeError):
        return False

def get_password_hash(password: str) -> str:
    return bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt(rounds=12),
    ).decode("utf-8")

def create_access_token(data: dict) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt

def decode_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except JWTError:
        return None

async def exchange_google_code(code: str, redirect_uri: str = "postmessage") -> dict:
    """Exchange Google Auth code for user info."""
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
        # Exchange code for token
        token_res = await client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": settings.GOOGLE_CLIENT_ID,
                "client_secret": settings.GOOGLE_CLIENT_SECRET,
                "redirect_uri": redirect_uri, # <--- تم التعديل هنا
                "grant_type": "authorization_code",
            }
        )
        token_res.raise_for_status()
        token_data = token_res.json()
        
        # Get user info
        user_res = await client.get(
            "https://openidconnect.googleapis.com/v1/userinfo",
            headers={"Authorization": f"Bearer {token_data['access_token']}"}
        )
        user_res.raise_for_status()
        return user_res.json()

def get_or_create_google_user(db: DBSession, google_data: dict) -> User:
    # Refuse unverified Google accounts - prevents email takeover.
    if not google_data.get("verified_email", False) and not google_data.get("email_verified", False):
        raise ValueError("Google account email is not verified.")

    email = google_data.get("email")
    google_id = google_data.get("id")
    if not isinstance(email, str) or not email.strip():
        raise ValueError("Google account did not provide an email.")
    if not isinstance(google_id, str) or not google_id:
        raise ValueError("Google account did not provide an account ID.")

    user = get_user_by_email(db, email)
    if user:
        if not user.google_id:
            user.google_id = google_id
            try:
                db.commit()
            except Exception:
                db.rollback()
                raise
        elif str(user.google_id) != str(google_id):
            # Different Google account with same email - reject, do not silently switch.
            raise ValueError("This email is already linked to a different Google account.")
        return user

    return create_user(
        db,
        email=email,
        google_id=google_id,
        hashed_password=None,
        is_active=True
    )