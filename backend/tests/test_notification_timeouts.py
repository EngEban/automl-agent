from __future__ import annotations

import requests

from app.config.settings import settings
from app.services import notification_service


def test_resend_email_request_uses_finite_connect_and_read_timeouts(monkeypatch):
    calls = []

    class FakeResponse:
        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr(settings, "RESEND_API_KEY", "re_test_key")
    monkeypatch.setattr(notification_service.resend, "api_url", "https://mail.example.test/")
    monkeypatch.setattr(
        notification_service.requests,
        "post",
        lambda *args, **kwargs: calls.append((args, kwargs)) or FakeResponse(),
    )

    assert notification_service.send_verification_email("user@example.test", "token")

    args, kwargs = calls[0]
    assert args[0] == "https://mail.example.test/emails"
    assert kwargs["timeout"] == (3.0, 15.0)
    assert kwargs["headers"]["Authorization"] == "Bearer re_test_key"


def test_resend_timeout_is_handled_without_logging_exception_text(monkeypatch, caplog):
    monkeypatch.setattr(settings, "RESEND_API_KEY", "re_test_key")

    def timeout(*_args, **_kwargs):
        raise requests.ReadTimeout("authorization=private-value")

    monkeypatch.setattr(notification_service.requests, "post", timeout)

    assert not notification_service.send_completion_email(
        "user@example.test", "session-1", "model"
    )
    assert "private-value" not in caplog.text
    assert "error_type=ReadTimeout" in caplog.text
