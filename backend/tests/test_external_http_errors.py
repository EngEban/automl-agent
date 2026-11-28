from __future__ import annotations

import httpx
import pytest

from app.config.settings import settings
from app.services import auth_service


def run_immediate(coroutine):
    """Drive no-I/O async fakes without opening Windows' stalled loop socketpair."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    coroutine.close()
    raise AssertionError("mocked provider request unexpectedly suspended")


@pytest.mark.parametrize(
    "failure, expected_status",
    [("timeout", 504), ("network", 502), ("upstream", 502)],
)
def test_google_oauth_network_failures_are_bounded_and_safely_classified(
    monkeypatch, failure, expected_status,
):
    observed_timeouts = []

    class FakeAsyncClient:
        def __init__(self, *, timeout, follow_redirects=False):
            observed_timeouts.append(timeout)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, *_args, **_kwargs):
            if failure == "timeout":
                raise httpx.ReadTimeout("client_secret=private-value")
            if failure == "network":
                raise httpx.ConnectError("client_secret=private-value")
            request = httpx.Request("POST", "https://oauth2.googleapis.com/token")
            response = httpx.Response(503, request=request)
            return response

    monkeypatch.setattr(auth_service.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "client-id.apps.googleusercontent.com")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "server-secret")
    monkeypatch.setattr(settings, "GOOGLE_REDIRECT_URI", "http://localhost:8100/api/auth/google/callback")
    monkeypatch.setattr(settings, "FRONTEND_URL", "http://localhost:3000")
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")

    with pytest.raises(auth_service.GoogleAuthServiceError) as captured:
        run_immediate(auth_service.exchange_google_code(
            code="authorization-code",
            code_verifier="v" * 64,
            nonce="nonce-value",
        ))

    assert captured.value.status_code == expected_status
    assert "private-value" not in captured.value.message
    assert observed_timeouts[0].connect == 3.0
    assert observed_timeouts[0].read == 10.0
