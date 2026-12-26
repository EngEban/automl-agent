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

from app.config.settings import settings

_UPLOAD_MARKERS = (
    "/upload",
    "/image-upload",
    "/image-preview",
    "/import-jobs/upload",
    "/analyze/upload",
    "/predict",  # batch CSV / image predict uploads
    "/gradcam",
)


def body_limit_bytes(path: str) -> int:
    normalized = path
    if normalized.startswith("/api/v1/"):
        normalized = "/api/" + normalized[len("/api/v1/"):]
    if any(marker in normalized for marker in _UPLOAD_MARKERS):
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
        limit = body_limit_bytes(scope.get("path", ""))
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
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
            sent = False

            async def replay_receive():
                nonlocal sent
                if sent:
                    return {"type": "http.request", "body": b"", "more_body": False}
                sent = True
                return {
                    "type": "http.request",
                    "body": spool.read(),
                    "more_body": False,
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


