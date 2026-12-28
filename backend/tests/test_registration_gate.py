"""PUX-08: Beta registration gate (open/invite/closed) and consent."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.api.routes import auth
from app.config.settings import settings
from app.schemas.user import UserCreate


def _payload(**overrides) -> UserCreate:
    values = {
        "email": "beta@example.com",
        "password": "correct horse battery",
        "terms_accepted": True,
    }
    values.update(overrides)
    return UserCreate(**values)


def test_registration_status_reports_mode(monkeypatch):
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "invite")
    assert auth.registration_status() == {"mode": "invite", "terms_required": True}
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "nonsense")
    assert auth.registration_status()["mode"] == "closed"


def test_closed_registration_rejects_before_any_db_work(monkeypatch):
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "closed")
    with pytest.raises(HTTPException) as exc:
        auth.register(_payload(), db=None)
    assert exc.value.status_code == 403


def test_invite_mode_requires_a_valid_code(monkeypatch):
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "invite")
    monkeypatch.setattr(settings, "REGISTRATION_INVITE_CODES", ["let-me-in"])
    for payload in (_payload(), _payload(invite_code="wrong")):
        with pytest.raises(HTTPException) as exc:
            auth.register(payload, db=None)
        assert exc.value.status_code == 403


def test_terms_consent_is_required(monkeypatch):
    monkeypatch.setattr(settings, "REGISTRATION_MODE", "open")
    with pytest.raises(HTTPException) as exc:
        auth.register(_payload(terms_accepted=False), db=None)
    assert exc.value.status_code == 400


def test_default_registration_mode_is_closed():
    from app.config.settings import Settings
    assert Settings.model_fields["REGISTRATION_MODE"].default == "closed"
