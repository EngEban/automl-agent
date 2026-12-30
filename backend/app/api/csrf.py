"""CSRF protections for requests authenticated by browser cookies."""
from __future__ import annotations

import secrets
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

from app.config.settings import settings

ACCESS_COOKIE = "automl_access"
CSRF_COOKIE = "automl_csrf"
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _normalized_origin(value: str) -> tuple[str, str, int] | None:
    if not isinstance(value, str) or not value or value.strip().lower() == "null":
        return None
    try:
        parsed = urlsplit(value.strip())
        # tauri://localhost is the Linux desktop webview origin. It
        # only becomes trusted when explicitly configured (desktop
        # profile CORS_ORIGINS); web deployments never list it.
        if parsed.scheme.lower() not in {"http", "https", "tauri"}:
            return None
        if parsed.scheme.lower() == "tauri" and (
            (parsed.hostname or "").lower() != "localhost"
        ):
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        if parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            return None
        hostname = parsed.hostname
        if not hostname:
            return None
        port = parsed.port
    except (TypeError, ValueError):
        return None

    if port is None:
        port = 443 if parsed.scheme.lower() == "https" else 80
    return parsed.scheme.lower(), hostname.rstrip(".").lower(), port


def _normalized_referer_origin(value: str) -> tuple[str, str, int] | None:
    if not isinstance(value, str) or not value or value.strip().lower() == "null":
        return None
    try:
        parsed = urlsplit(value.strip())
        if parsed.scheme.lower() not in {"http", "https"}:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        hostname = parsed.hostname
        if not hostname:
            return None
        port = parsed.port
    except (TypeError, ValueError):
        return None

    if port is None:
        port = 443 if parsed.scheme.lower() == "https" else 80
    return parsed.scheme.lower(), hostname.rstrip(".").lower(), port


def _trusted_origins() -> set[tuple[str, str, int]]:
    origins = set()
    for value in [settings.FRONTEND_URL, *settings.CORS_ORIGINS]:
        normalized = _normalized_origin(value)
        if normalized:
            origins.add(normalized)
    return origins


def validate_csrf(request: Request) -> None:
    """Require a matching double-submit token and an explicitly trusted origin."""
    cookie = request.cookies.get(CSRF_COOKIE)
    header = request.headers.get("x-csrf-token")
    try:
        token_matches = bool(cookie and header and secrets.compare_digest(cookie, header))
    except (TypeError, ValueError):
        token_matches = False
    if not token_matches:
        raise HTTPException(status_code=403, detail="Invalid CSRF token")

    origin = request.headers.get("origin")
    if origin is not None:
        if _normalized_origin(origin) in _trusted_origins():
            return
        raise HTTPException(status_code=403, detail="Invalid request origin")

    referer = request.headers.get("referer")
    if referer is not None and _normalized_referer_origin(referer) in _trusted_origins():
        return
    raise HTTPException(status_code=403, detail="A trusted request origin is required")
