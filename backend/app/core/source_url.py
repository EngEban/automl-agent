"""Sanitisation helpers for dataset source URLs.

A source URL may carry credentials (``user:pass@host``) or a signed
query string.  Neither may ever be persisted in plaintext: stored
provenance keeps only scheme/host/port/path, and anything secret is
either encrypted at rest by the caller or dropped.
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_SENSITIVE_KEY = re.compile(
    r"(token|password|passwd|secret|api[_-]?key|authorization|credential|"
    r"signature|private[_-]?key|access[_-]?key|session[_-]?key|cookie)",
    re.IGNORECASE,
)


def _host_port(parsed) -> str:
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):  # IPv6 literal
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    return f"{host}:{port}" if port else host


def safe_source_url(url: str) -> str:
    """Scheme/host/port/path only — drop userinfo, query and fragment."""
    parsed = urlsplit(str(url))
    if not parsed.scheme or not parsed.netloc:
        return str(url)
    return urlunsplit((parsed.scheme, _host_port(parsed), parsed.path, "", ""))


def url_has_secret(url: str) -> bool:
    """True when the URL embeds userinfo, a query string or a fragment."""
    try:
        parsed = urlsplit(str(url))
    except ValueError:
        return True
    return bool(
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    )


def sanitize_source_path(value: Any) -> Any:
    """Sanitise ``value`` when it is an http(s) URL; pass paths through."""
    if isinstance(value, str) and value.lower().startswith(("http://", "https://")):
        return safe_source_url(value)
    return value


def scrub_sensitive(value: Any) -> Any:
    """Recursively drop sensitive keys and sanitise embedded URLs.

    Used before persisting metadata snapshots so a signed URL or a
    stray token field can never reach the database in plaintext.
    """
    if isinstance(value, dict):
        return {
            key: scrub_sensitive(item)
            for key, item in value.items()
            if not _SENSITIVE_KEY.search(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [scrub_sensitive(item) for item in value]
    if isinstance(value, str) and "://" in value:
        return safe_source_url(value)
    return value
