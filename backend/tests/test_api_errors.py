from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, field_validator

from app.api.errors import install_error_handlers


def _test_app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)

    class Payload(BaseModel):
        count: int

    class SensitivePayload(BaseModel):
        secret: str

        @field_validator("secret")
        @classmethod
        def reject_secret(cls, value: str) -> str:
            raise ValueError(f"credential={value}; api_key=validation-secret")

    @app.get("/missing")
    def missing():
        raise HTTPException(status_code=404, detail="Session not found.")

    @app.get("/conflict")
    def conflict():
        raise HTTPException(status_code=409, detail="Existing run")

    @app.get("/unsafe-4xx")
    def unsafe_4xx():
        raise HTTPException(
            status_code=400,
            detail={
                "code": "validation_failed",
                "message": "token=super-secret api_key=key-value at C:\\internal\\private.sql",
            },
        )

    @app.get("/safe-provider-conflict")
    def safe_provider_conflict():
        raise HTTPException(
            status_code=409,
            detail={
                "code": "provider_profile_assigned",
                "message": "Clear Agent assignments before removing this provider profile.",
            },
        )

    @app.get("/unsafe-provider-conflict")
    def unsafe_provider_conflict():
        raise HTTPException(
            status_code=409,
            detail={
                "code": "provider_profile_assigned",
                "message": "token=secret credential=private-value",
            },
        )

    @app.get("/validate")
    def validate(count: int):
        return {"count": count}

    @app.post("/payload")
    def payload(body: Payload):
        return body

    @app.post("/sensitive-payload")
    def sensitive_payload(body: SensitivePayload):
        return body

    @app.get("/internal")
    def internal():
        raise RuntimeError("credential=must-not-leak")

    @app.get("/upstream")
    def upstream():
        raise HTTPException(
            status_code=503,
            detail={"code": "upstream_failed", "message": "secret response"},
        )

    return app


def test_http_errors_keep_status_and_legacy_detail_with_normalized_envelope():
    client = TestClient(_test_app(), raise_server_exceptions=False)

    response = client.get("/missing")

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Session not found.",
        "error": {
            "code": "not_found",
            "message": "The requested item could not be found.",
        },
    }


def test_validation_details_omit_submitted_values_and_use_common_envelope():
    client = TestClient(_test_app(), raise_server_exceptions=False)

    response = client.get("/validate?count=private-value")
    payload_response = client.post("/payload", json={"count": "credential-value"})
    custom_validation = client.post(
        "/sensitive-payload", json={"secret": "user-supplied-secret"}
    )

    assert response.status_code == 422
    assert payload_response.status_code == 422
    for result in (response, payload_response, custom_validation):
        body = result.json()
        assert body["error"]["code"] == "validation_error"
        assert body["error"]["message"] == "Some request details are invalid."
        assert all("input" not in issue for issue in body["detail"])
        assert "private-value" not in result.text
        assert "credential-value" not in result.text
    assert "user-supplied-secret" not in custom_validation.text
    assert "api_key=validation-secret" not in custom_validation.text
    assert "credential=" not in custom_validation.text


def test_unsafe_http_4xx_detail_is_replaced_without_changing_status_or_envelope():
    client = TestClient(_test_app(), raise_server_exceptions=False)

    response = client.get("/unsafe-4xx")

    assert response.status_code == 400
    # CR2-18: the safe machine code reaches the client; the unsafe
    # free-text message is replaced by the fixed server message.
    assert response.json() == {
        "detail": {
            "code": "validation_failed",
            "message": "The request could not be processed.",
        },
        "error": {
            "code": "bad_request",
            "message": "The request could not be processed.",
        },
    }
    assert "super-secret" not in response.text
    assert "key-value" not in response.text
    assert "internal" not in response.text
    assert "private.sql" not in response.text


def test_only_exact_allowlisted_provider_details_are_preserved():
    client = TestClient(_test_app(), raise_server_exceptions=False)

    safe = client.get("/safe-provider-conflict")
    unsafe = client.get("/unsafe-provider-conflict")

    assert safe.status_code == 409
    assert safe.json()["detail"] == {
        "code": "provider_profile_assigned",
        "message": "Clear Agent assignments before removing this provider profile.",
    }
    assert unsafe.status_code == 409
    assert unsafe.json()["detail"] == "The request conflicts with the current state."
    assert "secret" not in unsafe.text
    assert "private-value" not in unsafe.text


def test_unexpected_and_upstream_http_errors_do_not_echo_server_payloads():
    client = TestClient(_test_app(), raise_server_exceptions=False)

    internal = client.get("/internal")
    upstream = client.get("/upstream")

    assert internal.status_code == 500
    assert "must-not-leak" not in internal.text
    assert internal.json()["error"]["code"] == "internal_error"
    assert upstream.status_code == 503
    assert "secret response" not in upstream.text
    assert upstream.json()["detail"]["code"] == "upstream_failed"
    assert upstream.json()["error"]["code"] == "service_unavailable"


def test_dataset_delete_conflict_codes_reach_the_frontend():
    # Regression: the frontend branches on these codes, but the error
    # handler replaced them with a generic conflict message.
    from app.api.errors import _SAFE_DATASET_DELETE_DETAILS, _safe_http_detail

    for code, message in _SAFE_DATASET_DELETE_DETAILS.items():
        detail = _safe_http_detail(409, {"code": code, "message": message, "runs": [1]})
        assert detail == {"code": code, "message": message}
    # Mismatched message for a known code stays generic.
    detail = _safe_http_detail(409, {"code": "active_runs", "message": "leak"})
    assert detail == "The request conflicts with the current state."


def test_local_endpoint_disabled_detail_is_preserved():
    from app.api.errors import _safe_http_detail

    detail = _safe_http_detail(
        422,
        {
            "code": "local_endpoint_disabled",
            "message": "Local provider endpoints are disabled in hosted deployments.",
        },
    )
    assert detail["code"] == "local_endpoint_disabled"


def test_legacy_auth_details_carry_stable_error_codes():
    """CR4-26: clients branch on error.code, not server message text."""
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/duplicate")
    def duplicate():
        raise HTTPException(status_code=400, detail="Email already registered")

    @app.get("/deactivated")
    def deactivated():
        raise HTTPException(
            status_code=403, detail="This account has been deactivated"
        )

    @app.get("/unverified")
    def unverified():
        raise HTTPException(
            status_code=403, detail="Please verify your email first"
        )

    client = TestClient(app, raise_server_exceptions=False)
    duplicate_response = client.get("/duplicate")
    assert duplicate_response.json()["detail"] == "Email already registered"
    assert duplicate_response.json()["error"]["code"] == "email_already_registered"
    assert client.get("/deactivated").json()["error"]["code"] == "account_deactivated"
    assert (
        client.get("/unverified").json()["error"]["code"]
        == "email_verification_required"
    )
