"""Request-body size ceiling enforced before parsing (H-02).

Pure ASGI middleware: rejects an over-limit ``Content-Length``
up front and counts streamed bytes, aborting with 413 as soon as
the ceiling is crossed — so Starlette never spools an unbounded
multipart body to disk and JSON predict/chat bodies are bounded
too. Upload routes get the larger upload ceiling; everything
else gets the small JSON ceiling.
"""
from __future__ import annotations

import json
import re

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


def body_limit_bytes(path: str, method: str = "POST", content_type: str = "") -> int:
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
        return settings.MAX_UPLOAD_REQUEST_BODY_MB * 1024 * 1024
    return settings.MAX_REQUEST_BODY_MB * 1024 * 1024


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
        import tempfile

        spool = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
        received = 0
        try:
            while True:
                message = await receive()
                if message.get("type") == "http.disconnect":
                    spool.close()
                    return
                if message.get("type") != "http.request":
                    continue
                chunk = message.get("body") or b""
                received += len(chunk)
                if received > limit:
                    spool.close()
                    await self._reject(send, limit)
                    return
                spool.write(chunk)
                if not message.get("more_body"):
                    break
            spool.seek(0)
            remaining = received

            async def replay_receive():
                # Bounded-memory replay: never materialize the whole
                # (potentially 560 MB) body as one bytes object.
                nonlocal remaining
                if remaining <= 0:
                    return {"type": "http.request", "body": b"", "more_body": False}
                chunk = spool.read(min(1024 * 1024, remaining))
                remaining -= len(chunk)
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": remaining > 0,
                }

            await self.app(scope, replay_receive, send)
        finally:
            spool.close()

    async def _reject(self, send, limit: int, status: int = 413) -> None:
        body = json.dumps(
            {"detail": f"Request body exceeds the {limit // (1024 * 1024)} MB limit."}
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


