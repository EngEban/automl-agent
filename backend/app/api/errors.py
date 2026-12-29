"""Consistent, safe error responses for the HTTP API."""
from __future__ import annotations

import logging
import re
from typing import Any
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

_ERRORS_BY_STATUS: dict[int, tuple[str, str]] = {
    400: ("bad_request", "The request could not be processed."),
    401: ("authentication_required", "Sign in and try again."),
    403: ("permission_denied", "You do not have permission to complete this request."),
    404: ("not_found", "The requested item could not be found."),
    409: ("conflict", "The request conflicts with the current state."),
    413: ("payload_too_large", "The uploaded content exceeds the allowed size."),
    422: ("validation_error", "Some request details are invalid."),
    429: ("rate_limited", "Too many requests. Please wait and try again."),
    502: ("upstream_error", "An external service could not complete the request."),
    503: ("service_unavailable", "The service is temporarily unavailable."),
    504: ("upstream_timeout", "An external service did not respond in time."),
}
_SAFE_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_PROVIDER_ERROR_CODES = frozenset({
    "assignment_conflict",
    "connection_test_required",
    "credential_required",
    "endpoint_dns_failed",
    "endpoint_dns_timeout",
    "endpoint_not_allowed",
    "endpoint_query_not_allowed",
    "endpoint_required",
    "https_required",
    "incompatible_capabilities",
    "invalid_agent_role",
    "invalid_configuration",
    "invalid_display_name",
    "invalid_endpoint",
    "local_endpoint_disabled",
    "local_endpoint_host_not_allowed",
    "invalid_model_identifier",
    "invalid_profile_update",
    "private_destination",
    "provider_credential_remove_failed",
    "provider_credential_update_failed",
    "provider_profile_conflict",
    "provider_profile_assigned",
    "provider_profile_changed_during_test",
    "provider_profile_delete_failed",
    "provider_profile_not_found",
    "sensitive_configuration_rejected",
    "unsupported_configuration_option",
    "unsupported_endpoint_scheme",
    "unsupported_provider",
    "unsafe_endpoint",
    "user_not_found",
})
_SAFE_PROVIDER_DETAILS: dict[str, tuple[int, frozenset[str]]] = {
    "assignment_conflict": (409, frozenset({
        "The provider assignment changed concurrently. Retry the operation.",
    })),
    "connection_test_required": (409, frozenset({
        "Test this provider profile's connection before assigning it.",
    })),
    "credential_required": (409, frozenset({
        "Configure a provider credential before assigning this profile.",
    })),
    "endpoint_dns_failed": (422, frozenset({
        "The endpoint hostname has no usable IP address.",
        "The endpoint hostname could not be resolved.",
    })),
    "endpoint_dns_timeout": (422, frozenset({
        "Endpoint DNS resolution exceeded its timeout.",
    })),
    "endpoint_not_allowed": (422, frozenset({
        "This provider uses its managed endpoint; custom URLs are not accepted.",
    })),
    "endpoint_query_not_allowed": (422, frozenset({
        "Endpoint URLs must not contain query parameters or fragments.",
    })),
    "endpoint_required": (422, frozenset({
        "This provider requires an endpoint URL.",
    })),
    "https_required": (422, frozenset({
        "Remote custom endpoints must use HTTPS.",
        "Remote Ollama endpoints must use HTTPS.",
    })),
    "incompatible_capabilities": (409, frozenset({
        "The tested model does not support the capabilities required by this Agent role.",
    })),
    "invalid_agent_role": (422, frozenset({
        "Agent role must be pipeline_agent or report_agent.",
    })),
    "invalid_configuration": (422, frozenset({
        "Provider configuration must be a JSON object.",
        "Provider configuration contains too many options.",
        "Provider configuration contains an invalid option.",
        "Provider configuration must contain JSON values.",
        "Provider configuration is too large.",
        "temperature must be a number between 0 and 2.",
        "top_p must be a number greater than 0 and at most 1.",
        "max_tokens must be an integer between 1 and 131072.",
        "ngrok_skip_browser_warning must be a boolean.",
        "frequency_penalty must be a number between -2 and 2.",
        "presence_penalty must be a number between -2 and 2.",
    })),
    "invalid_display_name": (422, frozenset({
        "Display name must be non-empty printable text.",
    })),
    "invalid_endpoint": (422, frozenset({
        "The endpoint URL is invalid.",
        "Endpoint URLs must not contain user or password information.",
        "The endpoint port is invalid.",
    })),
    "invalid_model_identifier": (422, frozenset({
        "Model identifier must be non-empty printable text.",
    })),
    "invalid_profile_update": (422, frozenset({
        "The provider profile update contains unsupported fields.",
    })),
    "local_endpoint_disabled": (422, frozenset({
        "Local provider endpoints are disabled in hosted deployments. "
        "They are available only in an isolated single-tenant "
        "deployment running with DEPLOYMENT_MODE=local.",
        "Local provider endpoints are disabled in hosted deployments.",
    })),
    "local_endpoint_host_not_allowed": (422, frozenset({
        "Local provider endpoints must use localhost or a loopback IP address.",
    })),
    "private_destination": (422, frozenset({
        "The endpoint resolves to a private, reserved, or metadata destination.",
        "Local provider endpoints must use a loopback address.",
        "Private, reserved, and metadata destinations are not allowed.",
    })),
    "provider_credential_remove_failed": (409, frozenset({
        "The provider credential could not be removed.",
    })),
    "provider_credential_update_failed": (409, frozenset({
        "The provider credential could not be updated.",
    })),
    "provider_profile_assigned": (409, frozenset({
        "Clear Agent assignments before removing this provider profile.",
    })),
    "provider_profile_changed_during_test": (409, frozenset({
        "The provider profile changed during its connection test. Test it again.",
    })),
    "provider_profile_conflict": (409, frozenset({
        "The provider profile could not be saved.",
        "The provider profile could not be updated.",
    })),
    "provider_profile_delete_failed": (409, frozenset({
        "The provider profile could not be deleted.",
    })),
    "provider_profile_not_found": (404, frozenset({
        "Provider profile not found.",
    })),
    "sensitive_configuration_rejected": (422, frozenset({
        "Credentials must be supplied through the encrypted credential field.",
    })),
    "unsupported_configuration_option": (422, frozenset({
        "Provider configuration contains an unsupported option.",
    })),
    "unsupported_endpoint_scheme": (422, frozenset({
        "Endpoint URLs must use HTTP or HTTPS.",
    })),
    "unsupported_provider": (422, frozenset({
        "Select a provider from the supported catalog.",
        "The provider profile uses an unsupported provider.",
    })),
    "unsafe_endpoint": (422, frozenset({
        "The endpoint resolves to a reserved internal destination.",
        "Cloud metadata destinations are not allowed.",
    })),
    "user_not_found": (404, frozenset({
        "Authenticated user was not found.",
    })),
}
_SAFE_LEGACY_DETAILS: dict[int, frozenset[str]] = {
    400: frozenset({
        "A valid dataset filename is required",
        "Dataset text must use UTF-8 encoding",
        "Email already registered",
        "File contents do not match the dataset type",
        "Idempotency-Key cannot be blank",
        "Invalid dataset filename",
        "Invalid event cursor",
        "Invalid or expired verification token",
        "Invalid upload destination",
        "The uploaded dataset could not be accepted",
        "The uploaded dataset is empty",
        "Unsupported dataset file type",
    }),
    401: frozenset({
        "Could not validate credentials",
        "The current password is incorrect.",
        "Google authentication rejected",
        "Invalid credentials",
        "No valid access session",
    }),
    403: frozenset({
        "Inactive user",
        "This account has been deactivated",
        "This account is not active.",
        "Invalid CSRF token",
        "Invalid request origin",
        "Please verify your email first",
        "Request origin is required",
    }),
    404: frozenset({
        "Analysis task not found",
        "Authenticated user was not found.",
        "Model version not found.",
        "Original uploaded dataset is not available for this session",
        "Plan not found for this run",
        "Provider profile not found.",
        "Run not found",
        "Session not found",
        "Session not found.",
        "User not found",
    }),
    409: frozenset({
        "Duplicate run request",
        "Email changes are unavailable for accounts linked to Google.",
        "That email address is already in use.",
        "Plan is not pending approval",
        "Run is not waiting for approval",
        "The saved dataset is unavailable for feature analysis.",
    }),
    422: frozenset({
        "Choose a password different from the current password.",
        'Type "DEACTIVATE" to confirm this action.',
        "Feature analysis request is invalid for this dataset.",
        "Prediction records are invalid.",
    }),
}
# Notebook-handoff (Colab/Kaggle) outcomes the frontend branches on by
# code; messages are fixed strings from the service, never user input or
# provider response text.
_SAFE_NOTEBOOK_HANDOFF_DETAILS: dict[str, tuple[int, frozenset[str]]] = {
    "not_configured": (503, frozenset({
        "Google Drive notebook handoff is not configured on this server.",
        "Kaggle notebook handoff is not configured on this server.",
    })),
    "not_connected": (409, frozenset({
        "Connect your Google Drive account before opening this notebook in Colab.",
        "Connect your Kaggle account before opening this notebook in Kaggle.",
    })),
    "provider_auth_expired": (409, frozenset({
        "Your Google Drive connection has expired or was revoked. "
        "Reconnect it and try again.",
        "Your Kaggle token was rejected. Reconnect Kaggle with a valid "
        "token and try again.",
    })),
    "provider_unavailable": (502, frozenset({
        "The notebook provider could not be reached. Try again later.",
    })),
    "run_not_completed": (409, frozenset({
        "Wait for the run to finish before opening its notebook.",
        "Wait for the run to finish before exporting its notebook.",
    })),
    "missing_reproducibility_metadata": (422, frozenset({
        "This run is missing the recorded configuration needed to "
        "reproduce it in a notebook.",
    })),
    "unsupported_run_configuration": (422, frozenset({
        "This run's recorded configuration cannot be reproduced in a "
        "portable notebook.",
    })),
    "unsupported_split_strategy": (422, frozenset({
        "This run's split strategy cannot be reproduced in a "
        "portable notebook.",
    })),
    "invalid_kaggle_token": (422, frozenset({
        "Kaggle rejected this username and token. Check them and try again.",
    })),
}
# Dataset-deletion conflicts the frontend branches on by code; messages are
# fixed strings from the route, never user input.
_SAFE_DATASET_DELETE_DETAILS: dict[str, str] = {
    "active_runs": "Dataset deletion is blocked while a Run is active. Use the existing safe cancellation flow and retry after it reaches a terminal state.",
    "active_session": "Dataset deletion is blocked while the session is still processing.",
    "stale_preview": "The dataset dependencies changed after the preview. Review a refreshed preview before deleting.",
    "confirmation": "The permanent deletion confirmation phrase does not match the reviewed dataset.",
}
_VALIDATION_MESSAGES = {
    "bool_parsing": "Enter true or false.",
    "extra_forbidden": "An unsupported field was included.",
    "float_parsing": "Enter a number.",
    "int_parsing": "Enter a whole number.",
    "literal_error": "Choose one of the supported options.",
    "missing": "A required field is missing.",
    "string_too_long": "The value is too long.",
    "string_too_short": "The value is too short.",
    "string_type": "Enter text.",
    "uuid_parsing": "Enter a valid identifier.",
    "value_error": "The value is invalid.",
}


def _error_for_status(status_code: int) -> tuple[str, str]:
    if status_code in _ERRORS_BY_STATUS:
        return _ERRORS_BY_STATUS[status_code]
    if status_code >= 500:
        return "internal_error", "The request could not be completed. Please try again."
    return "http_error", "The request could not be processed."


def _safe_http_detail(status_code: int, detail: Any) -> Any:
    """Preserve only explicitly recognized legacy details."""
    code, message = _error_for_status(status_code)
    if isinstance(detail, dict):
        detail_code = detail.get("code")
        detail_message = detail.get("message")
        if (
            isinstance(detail_code, str)
            and detail_code in _SAFE_NOTEBOOK_HANDOFF_DETAILS
            and isinstance(detail_message, str)
            and _SAFE_NOTEBOOK_HANDOFF_DETAILS[detail_code][0] == status_code
            and detail_message in _SAFE_NOTEBOOK_HANDOFF_DETAILS[detail_code][1]
        ):
            return {"code": detail_code, "message": detail_message}
    if status_code >= 500:
        if isinstance(detail, dict):
            detail_code = detail.get("code")
            if isinstance(detail_code, str) and _SAFE_CODE.fullmatch(detail_code):
                return {"code": detail_code, "message": message}
        return message

    if isinstance(detail, str) and detail in _SAFE_LEGACY_DETAILS.get(status_code, ()):
        return detail

    if status_code == 422 and isinstance(detail, list):
        return _validation_detail([item for item in detail if isinstance(item, dict)])

    if isinstance(detail, dict):
        detail_code = detail.get("code")
        detail_message = detail.get("message")
        if (
            isinstance(detail_code, str)
            and detail_code in _SAFE_PROVIDER_ERROR_CODES
            and isinstance(detail_message, str)
            and detail_code in _SAFE_PROVIDER_DETAILS
            and _SAFE_PROVIDER_DETAILS[detail_code][0] == status_code
            and detail_message in _SAFE_PROVIDER_DETAILS[detail_code][1]
        ):
            return {"code": detail_code, "message": detail_message}

        if (
            status_code == 409
            and isinstance(detail_code, str)
            and _SAFE_DATASET_DELETE_DETAILS.get(detail_code) == detail_message
        ):
            return {"code": detail_code, "message": detail_message}

        if (
            status_code == 409
            and detail_message == "An analysis is already active for this session."
        ):
            run_id = detail.get("run_id")
            try:
                canonical_run_id = str(UUID(str(run_id)))
            except (ValueError, TypeError, AttributeError):
                canonical_run_id = ""
            expected_status_url = f"/api/runs/{canonical_run_id}"
            if canonical_run_id and detail.get("status_url") == expected_status_url:
                return {
                    "message": detail_message,
                    "run_id": canonical_run_id,
                    "status_url": expected_status_url,
                }

        # A well-formed machine code from a route is safe to pass even
        # when its free-text message is not allowlisted: the client
        # gets the code it can branch on plus the fixed server message,
        # instead of the detail being silently swallowed (CR2-18).
        known_code = (
            detail_code in _SAFE_PROVIDER_ERROR_CODES
            or detail_code in _SAFE_NOTEBOOK_HANDOFF_DETAILS
            or detail_code in _SAFE_DATASET_DELETE_DETAILS
        )
        if (
            isinstance(detail_code, str)
            and _SAFE_CODE.fullmatch(detail_code)
            and not known_code
        ):
            return {"code": detail_code, "message": message}

    if detail is not None and not isinstance(detail, list):
        # Developer visibility: a detail was replaced by the generic
        # message. Log its shape (never its text) so new routes notice.
        logger.warning(
            "HTTP detail replaced by generic message (status=%s detail_type=%s)",
            status_code, type(detail).__name__,
        )
    return message


def _validation_detail(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe_errors: list[dict[str, Any]] = []
    for error in errors:
        location = error.get("loc", ())
        # BE-44: retain camelCase field names (e.g. expirationTime);
        # the charset/length bound still keeps attacker-controlled
        # extra-field keys from echoing arbitrary text.
        safe_location = [
            part
            for part in location
            if part in {"body", "query", "path", "header", "cookie"}
            or (
                isinstance(part, str)
                and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", part)
            )
            or (isinstance(part, int) and not isinstance(part, bool) and 0 <= part <= 10_000)
        ]
        error_type = error.get("type")
        message = (
            "Only standard report generation is supported."
            if location and location[-1] == "report_mode"
            else _VALIDATION_MESSAGES.get(error_type, "Invalid value.")
        )
        safe_errors.append({
            "loc": safe_location,
            "msg": message,
            "type": error_type if error_type in _VALIDATION_MESSAGES else "value_error",
        })
    return safe_errors


# CR4-26: stable machine codes for legacy auth details, so clients
# branch on error.code instead of matching server message text. The
# detail string itself is unchanged (additive contract).
_LEGACY_DETAIL_CODES: dict[str, str] = {
    "Email already registered": "email_already_registered",
    "This account has been deactivated": "account_deactivated",
    "Please verify your email first": "email_verification_required",
    "Invalid credentials": "invalid_credentials",
    "Inactive user": "account_inactive",
    "This account is not active.": "account_inactive",
}


def install_error_handlers(app: FastAPI) -> None:
    """Register API error handlers without exposing exception text or inputs.

    BE-44 remainder: routes still raise HTTPException with free-text
    details that this module allowlists; a typed domain-error
    hierarchy (one exception type per failure, mapped here) is the
    documented follow-up, not done in this bounded batch.
    """

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException,
    ) -> JSONResponse:
        code, message = _error_for_status(exc.status_code)
        detail = _safe_http_detail(exc.status_code, exc.detail)
        if isinstance(detail, str) and detail in _LEGACY_DETAIL_CODES:
            code = _LEGACY_DETAIL_CODES[detail]
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": detail, "error": {"code": code, "message": message}},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError,
    ) -> JSONResponse:
        detail = _validation_detail(exc.errors())
        code, message = _error_for_status(422)
        return JSONResponse(
            status_code=422,
            content={"detail": detail, "error": {"code": code, "message": message}},
        )

    from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

    @app.exception_handler(SQLAlchemyError)
    async def handle_database_error(request: Request, exc: Exception) -> JSONResponse:
        # BE-44 mapping: integrity conflicts are the client's 409, a
        # database outage is 503 (CR2-09), anything else is a plain
        # 500. Exception text/SQL never reaches the client.
        if isinstance(exc, IntegrityError):
            status_code = 409
        elif isinstance(exc, OperationalError):
            status_code = 503
        else:
            status_code = 500
        route = request.scope.get("route")
        logger.error(
            "Database error (method=%s route=%s error_type=%s status=%s)",
            request.method,
            getattr(route, "path", "unknown"),
            type(exc).__name__,
            status_code,
        )
        code, message = _error_for_status(status_code)
        headers = {"Retry-After": "5"} if status_code == 503 else None
        return JSONResponse(
            status_code=status_code,
            content={"detail": message, "error": {"code": code, "message": message}},
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unknown")
        logger.error(
            "Unhandled API error (method=%s route=%s error_type=%s)",
            request.method,
            route_path,
            type(exc).__name__,
        )
        code, message = _error_for_status(500)
        return JSONResponse(
            status_code=500,
            content={"detail": message, "error": {"code": code, "message": message}},
        )
