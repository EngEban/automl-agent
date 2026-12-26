"""Regressions from the E2E stabilization audit (auth surface)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.user import UserCreate


def test_register_password_over_72_bytes_is_rejected():
    # bcrypt silently truncates past 72 bytes; registration must reject
    # instead of storing a password whose suffix has no effect.
    with pytest.raises(ValidationError):
        UserCreate(email="a@example.com", password="A" * 72 + "suffix")
    # Multibyte characters count by UTF-8 bytes, not characters.
    with pytest.raises(ValidationError):
        UserCreate(email="a@example.com", password="é" * 37)
    assert UserCreate(email="a@example.com", password="A" * 72)


def test_login_unknown_email_still_verifies_a_password(monkeypatch):
    # Timing side channel: unknown emails must spend bcrypt time too.
    from app.api.routes import auth

    calls = []
    monkeypatch.setattr(auth, "get_user_by_email", lambda db, email: None)
    monkeypatch.setattr(
        auth.auth_service,
        "verify_password",
        lambda plain, hashed: calls.append(hashed) or False,
    )
    from app.schemas.user import UserLogin
    from fastapi import HTTPException, Response

    with pytest.raises(HTTPException) as exc:
        auth.login(
            UserLogin(email="ghost@example.com", password="whatever-123"),
            Response(),
            db=None,
        )
    assert exc.value.status_code == 401
    assert calls == [auth.auth_service.DUMMY_PASSWORD_HASH]


def test_push_subscription_is_bounded():
    from app.schemas.user import PushSubscription

    ok = PushSubscription(
        endpoint="https://fcm.googleapis.com/fcm/send/abc",
        keys={"p256dh": "k" * 88, "auth": "a" * 22},
    )
    assert ok.endpoint.startswith("https://")
    with pytest.raises(ValidationError):
        PushSubscription(
            endpoint="https://fcm.googleapis.com/" + "x" * 3000,
            keys={"p256dh": "k", "auth": "a"},
        )
    with pytest.raises(ValidationError):
        PushSubscription(endpoint="https://fcm.googleapis.com/x", keys={"p256dh": "k" * 600, "auth": "a"})
