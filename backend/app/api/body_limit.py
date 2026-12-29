"""Request-body size ceiling enforced before parsing (H-02).

Pure ASGI middleware: rejects an over-limit ``Content-Length``
up front and counts streamed bytes, aborting with 413 as soon as
the ceiling is crossed — so Starlette never spools an unbounded
multipart body to disk and JSON predict/chat bodies are bounded
too. Upload routes get the larger upload ceiling; everything
else gets the small JSON ceiling.

This middleware necessarily runs before authentication and rate
limiting, so per-request ceilings alone are not enough (BE-1):
many concurrent unauthenticated bodies could each spool up to the
upload ceiling. Three extra bounds apply per API process:

- a global spool byte budget across all in-flight bodies
  (``MAX_BODY_SPOOL_TOTAL_MB``), held until the downstream app
  finishes with the replayed body;
- a concurrency cap on simultaneous spools
  (``MAX_CONCURRENT_BODY_SPOOLS``);
- a much lower ceiling for requests without a *valid* access
  token (``MAX_UNAUTHENTICATED_BODY_MB``), even on upload routes
  (BE-M6: a forged ``Bearer x`` header used to raise the ceiling
  to the full upload limit). Token validity here is signature +
  expiry + type only; authorization is still decided downstream.
- an idle timeout between body chunks, so a slowloris cannot
  hold spool slots indefinitely (BE-M6). The concurrency slot is
  released once spooling finishes; only the byte budget stays
  held until the downstream app has consumed the replay.

Excess is rejected immediately (429 for budget/concurrency, 413
for a per-request ceiling) rather than queued, so a flood cannot
hold connections open waiting for spool space.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading

from app.config.settings import settings

# Exact multipart upload routes only. Broad substrings such as
# "/predict" previously granted the upload ceiling to ordinary JSON
# prediction, prediction-history and Grad-CAM requests.
_UPLOAD_PATHS = frozenset({
    "/api/analysis/analyze/upload",
    "/api/sessions/upload",
    "/api/sessions/image-upload",
    "/api/sessions/image-preview",
    "/api/sessions/import-jobs/upload",
})
_UPLOAD_PATTERNS = (
    re.compile(r"^/api/predict/image/[^/]+/(?:single|batch)$"),
    re.compile(r"^/api/predict/[^/]+/batch-csv$"),
)

# Access-cookie name issued by the auth routes (app.api.csrf).
_ACCESS_COOKIE = "automl_access"


# BE-M6: max idle gap between body chunks while spooling. Generous
# for slow uplinks (a chunk is whatever the client flushes), fatal
# to a slowloris holding one of the bounded spool slots.
_RECEIVE_IDLE_TIMEOUT_SECONDS = 30.0


def _has_credentials(headers: dict[str, str]) -> bool:
    """True only for a verifiably valid access token (BE-M6)."""
    token = ""
    authorization = headers.get("authorization", "").strip()
    if authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token:
        for part in headers.get("cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == _ACCESS_COOKIE and value.strip():
                token = value.strip()
                break
    if not token:
        return False
    try:
        from app.services.auth_service import decode_token

        payload = decode_token(token)
    except Exception:
        return False
    return bool(
        payload and payload.get("type") == "access" and payload.get("sub")
    )


def body_limit_bytes(
    path: str,
    method: str = "POST",
    content_type: str = "",
    authenticated: bool = True,
) -> int:
    normalized = path
    if normalized.startswith("/api/v1/"):
        normalized = "/api/" + normalized[len("/api/v1/"):]
    is_upload_route = normalized in _UPLOAD_PATHS or any(
        pattern.match(normalized) for pattern in _UPLOAD_PATTERNS
    )
    if (
        is_upload_route
        and method.upper() == "POST"
        and content_type.lower().startswith("multipart/form-data")
    ):
        if not authenticated:
            return settings.MAX_UNAUTHENTICATED_BODY_MB * 1024 * 1024
        return settings.MAX_UPLOAD_REQUEST_BODY_MB * 1024 * 1024
    return settings.MAX_REQUEST_BODY_MB * 1024 * 1024


class _SpoolBudget:
    """Process-wide accounting for in-flight spooled bodies (BE-1).

    Thread-safe because multiple event loops/threads may share the
    process in tests and embedded deployments; limits are read from
    settings on every admission so operators (and tests) can tune
    them without rebuilding the middleware.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self._bytes = 0

    def try_acquire_slot(self) -> bool:
        with self._lock:
            if self._active >= settings.MAX_CONCURRENT_BODY_SPOOLS:
                return False
            self._active += 1
            return True

    def try_reserve(self, amount: int) -> bool:
        budget = settings.MAX_BODY_SPOOL_TOTAL_MB * 1024 * 1024
        with self._lock:
            if self._bytes + amount > budget:
                return False
            self._bytes += amount
            return True

    def release_slot(self) -> None:
        """Free the receive-concurrency slot (BE-M6).

        The slot bounds simultaneous *spooling* (slowloris surface);
        holding it through downstream processing let long requests
        starve new uploads long after their bodies had arrived.
        """
        with self._lock:
            self._active = max(0, self._active - 1)

    def release_bytes(self, amount: int) -> None:
        with self._lock:
            self._bytes = max(0, self._bytes - amount)

    def release(self, amount: int) -> None:
        self.release_slot()
        self.release_bytes(amount)


_SPOOL_BUDGET = _SpoolBudget()


class BodyLimitMiddleware:
    """Buffer (spooling to disk past 8 MB) up to the ceiling, then replay.

    Buffering here is what makes the ceiling real: the application
    (and its multipart parser) only ever sees a body that already
    passed the limit, and an over-limit stream is cut at limit+1
    bytes instead of filling the disk.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") in {"GET", "HEAD", "DELETE"}:
            await self.app(scope, receive, send)
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        limit = body_limit_bytes(
            scope.get("path", ""),
            scope.get("method", ""),
            headers.get("content-type", ""),
            authenticated=_has_credentials(headers),
        )
        declared = headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    await self._reject(send, limit)
                    return
            except ValueError:
                await self._reject(send, limit, status=400)
                return
        if not _SPOOL_BUDGET.try_acquire_slot():
            await self._reject_budget(send)
            return
        import tempfile

        spool = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
        received = 0
        reserved = 0
        slot_held = True
        bytes_released = False

        def release_bytes_once() -> None:
            nonlocal bytes_released
            if not bytes_released:
                bytes_released = True
                _SPOOL_BUDGET.release_bytes(reserved)

        try:
            while True:
                try:
                    # BE-M6: idle timeout — a client that stops
                    # sending mid-body cannot hold a spool slot (and
                    # its reserved bytes) indefinitely.
                    message = await asyncio.wait_for(
                        receive(), timeout=_RECEIVE_IDLE_TIMEOUT_SECONDS
                    )
                except TimeoutError:
                    await self._reject_timeout(send)
                    return
                if message.get("type") == "http.disconnect":
                    return
                if message.get("type") != "http.request":
                    continue
                chunk = message.get("body") or b""
                received += len(chunk)
                if received > limit:
                    await self._reject(send, limit)
                    return
                if chunk and not _SPOOL_BUDGET.try_reserve(len(chunk)):
                    await self._reject_budget(send)
                    return
                reserved += len(chunk)
                spool.write(chunk)
                if not message.get("more_body"):
                    break
            # BE-M6: body fully received — the receive slot frees now,
            # not after downstream processing. The byte budget stays
            # held until the replay is consumed (or the app returns),
            # bounding spool disk/memory actually in use.
            _SPOOL_BUDGET.release_slot()
            slot_held = False
            spool.seek(0)
            remaining = received

            async def replay_receive():
                # Bounded-memory replay: never materialize the whole
                # (potentially 560 MB) body as one bytes object.
                nonlocal remaining
                if remaining <= 0:
                    release_bytes_once()
                    return {"type": "http.request", "body": b"", "more_body": False}
                chunk = spool.read(min(1024 * 1024, remaining))
                remaining -= len(chunk)
                if remaining <= 0:
                    release_bytes_once()
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": remaining > 0,
                }

            await self.app(scope, replay_receive, send)
        finally:
            spool.close()
            if slot_held:
                _SPOOL_BUDGET.release_slot()
            release_bytes_once()

    async def _reject_timeout(self, send) -> None:
        message = "The request body was not received in time."
        await self._send_json(
            send,
            408,
            {
                "detail": message,
                "error": {"code": "request_timeout", "message": message},
            },
        )

    async def _reject(self, send, limit: int, status: int = 413) -> None:
        # BE-44: same {detail, error:{code,message}} shape as the
        # exception handlers, even though middleware bypasses them.
        if status == 413:
            code = "payload_too_large"
            message = "The uploaded content exceeds the allowed size."
            detail = f"Request body exceeds the {limit // (1024 * 1024)} MB limit."
        else:
            code = "bad_request"
            message = "The request could not be processed."
            detail = message
        await self._send_json(
            send,
            status,
            {"detail": detail, "error": {"code": code, "message": message}},
        )

    async def _reject_budget(self, send) -> None:
        message = "Too many requests. Please wait and try again."
        await self._send_json(
            send,
            429,
            {
                "detail": "Too many concurrent uploads. Please retry shortly.",
                "error": {"code": "rate_limited", "message": message},
            },
            extra_headers=[(b"retry-after", b"5")],
        )

    @staticmethod
    async def _send_json(send, status: int, payload: dict, extra_headers=()) -> None:
        body = json.dumps(payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    *extra_headers,
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
