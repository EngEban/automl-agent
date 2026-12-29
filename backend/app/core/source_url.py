"""Sanitisation helpers for dataset source URLs.

A source URL may carry credentials (``user:pass@host``) or a signed
query string.  Neither may ever be persisted in plaintext: stored
provenance keeps only scheme/host/port/path, and anything secret is
either encrypted at rest by the caller or dropped.

Scheme-less shapes (``example.com/data.csv?token=...``,
``//example.com/...#token=...``) are treated as URLs too: a missing
scheme must never let a signed URL slip past sanitisation (CR3-01).
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_SENSITIVE_KEY = re.compile(
    r"(token|password|passwd|secret|api[_-]?key|authorization|credential|"
    r"signature|private[_-]?key|access[_-]?key|session[_-]?key|cookie|"
    r"(?:^|[_-])(?:auth|key|bearer)(?:$|[_-]))",
    re.IGNORECASE,
)

# URLs embedded in free text: scheme-ful, protocol-relative, or a
# scheme-less host/path carrying a query or fragment.
_URL_IN_TEXT = re.compile(
    r"(?:https?://|//)[^\s\"'<>]+"
    r"|(?<![\w@./-])(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"
    r"(?::\d+)?(?:/[^\s\"'<>?#]*)?[?#][^\s\"'<>]+"
)

# ``key=value`` pairs in free text whose key looks sensitive.
_SENSITIVE_PAIR = re.compile(
    r"\b([A-Za-z0-9_-]*(?:token|password|passwd|secret|api[_-]?key|"
    r"authorization|credential|signature|auth|bearer|key)[A-Za-z0-9_-]*)"
    r"=([^\s&\"'<>]+)",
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


def _parse_url_like(value: str):
    """Parse ``value`` as a URL, normalising scheme-less shapes.

    Returns ``(parsed, had_scheme)`` or ``None`` when the value does
    not look like a URL at all (a plain local path or filename).
    """
    text = value.strip()
    if not text or any(char.isspace() for char in text):
        return None
    if "://" in text:
        try:
            parsed = urlsplit(text)
        except ValueError:
            return None
        return (parsed, True) if parsed.netloc else None
    if text.startswith("//"):
        try:
            parsed = urlsplit(f"https:{text}")
        except ValueError:
            return None
        return (parsed, False) if parsed.netloc else None
    # Scheme-less: userinfo@host, host.tld/path, or anything carrying a
    # query/fragment is URL-like enough that secrets must not persist.
    head = re.split(r"[/?#]", text, maxsplit=1)[0]
    host_like = bool(
        re.fullmatch(r"(?:[^/@\s]+@)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
                     r"(?::\d+)?", head)
    )
    if host_like or "?" in text or "#" in text:
        try:
            parsed = urlsplit(f"https://{text}")
        except ValueError:
            return None
        if parsed.netloc:
            return parsed, False
    return None


_REDACTED_SEGMENT = "[redacted]"
_SEGMENT_TOKEN_CHARS = re.compile(r"^[A-Za-z0-9_\-\.]+$")


def _looks_like_path_secret(segment: str) -> bool:
    """High-entropy path segment heuristic (BE-39).

    Signed URLs also hide secrets in the *path*
    (``/files/<token>/data.csv``), which host/path provenance kept
    verbatim. A segment is redacted when it is long, token-charset
    only, mixes letters and digits, and has many distinct
    characters — ordinary names (``quarterly-sales-2026``,
    ``my_dataset_v2``) stay readable. A known file extension is
    judged separately so ``<token>.csv`` still redacts.
    """
    core = segment
    if "." in segment:
        stem, _, suffix = segment.rpartition(".")
        if stem and 1 <= len(suffix) <= 5 and suffix.isalnum():
            core = stem
    if len(core) < 24 or not _SEGMENT_TOKEN_CHARS.fullmatch(core):
        return False
    if not (any(c.isdigit() for c in core) and any(c.isalpha() for c in core)):
        return False
    # JWT-shaped or hex/base64-ish blobs have high distinct-char counts;
    # wordy slugs repeat letters and separators.
    if len(set(core)) < 12:
        return False
    separators = sum(core.count(c) for c in "-_.")
    return separators <= len(core) // 6


def _redact_path_secrets(path: str) -> str:
    parts = path.split("/")
    redacted = []
    for part in parts:
        if part and _looks_like_path_secret(part):
            suffix = ""
            if "." in part:
                stem, _, ext = part.rpartition(".")
                if stem and 1 <= len(ext) <= 5 and ext.isalnum():
                    suffix = f".{ext}"
            redacted.append(_REDACTED_SEGMENT + suffix)
        else:
            redacted.append(part)
    return "/".join(redacted)


def safe_source_url(url: str) -> str:
    """Host/port/path only — drop userinfo, query and fragment.

    High-entropy path segments (signed-URL tokens in the path) are
    redacted too (BE-39).

    Scheme-less signed URLs are sanitised exactly like scheme-ful
    ones; the returned provenance keeps no invented scheme.
    """
    text = str(url)
    parsed_like = _parse_url_like(text)
    if parsed_like is None:
        # Not URL-like: still drop any query/fragment tail so a stray
        # ``data.csv?token=...`` cannot persist its secret.
        return re.split(r"[?#]", text, maxsplit=1)[0]
    parsed, had_scheme = parsed_like
    host_port = _host_port(parsed)
    safe_path = _redact_path_secrets(parsed.path)
    if had_scheme:
        return urlunsplit((parsed.scheme, host_port, safe_path, "", ""))
    return f"{host_port}{safe_path}"


def url_has_secret(url: str) -> bool:
    """True when the URL embeds userinfo, a query string or a fragment."""
    parsed_like = _parse_url_like(str(url))
    if parsed_like is None:
        text = str(url)
        return "?" in text or "#" in text
    parsed, _had_scheme = parsed_like
    return bool(
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or _redact_path_secrets(parsed.path) != parsed.path
    )


def sanitize_source_path(value: Any) -> Any:
    """Sanitise ``value`` when it is a URL (any shape); pass paths through."""
    if isinstance(value, str) and _parse_url_like(value) is not None:
        return safe_source_url(value)
    return value


def _scrub_text(text: str) -> str:
    def _replace_url(match: re.Match) -> str:
        raw = match.group(0)
        trailing = ""
        while raw and raw[-1] in ".,;)":
            trailing = raw[-1] + trailing
            raw = raw[:-1]
        return safe_source_url(raw) + trailing

    scrubbed = _URL_IN_TEXT.sub(_replace_url, text)
    return _SENSITIVE_PAIR.sub(
        lambda match: (
            f"{match.group(1)}=[redacted]"
            if _SENSITIVE_KEY.search(match.group(1))
            else match.group(0)
        ),
        scrubbed,
    )


def scrub_sensitive(value: Any) -> Any:
    """Recursively drop sensitive keys and sanitise embedded URLs.

    Used before persisting metadata snapshots so a signed URL or a
    stray token field can never reach the database in plaintext.
    Free text (notes, names) is scrubbed for embedded signed URLs —
    including scheme-less ones — and sensitive ``key=value`` pairs.
    """
    if isinstance(value, dict):
        return {
            key: scrub_sensitive(item)
            for key, item in value.items()
            if not _SENSITIVE_KEY.search(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [scrub_sensitive(item) for item in value]
    if isinstance(value, str):
        return _scrub_text(value)
    return value
