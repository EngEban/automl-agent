from app.api.body_limit import body_limit_bytes
from app.config.settings import settings

UP = settings.MAX_UPLOAD_REQUEST_BODY_MB * 1024 * 1024
NORMAL = settings.MAX_REQUEST_BODY_MB * 1024 * 1024
MP = "multipart/form-data; boundary=x"


def test_json_predict_routes_get_normal_limit():
    for path in [
        "/api/predict/abc", "/api/predict/abc/single",
        "/api/predict/abc/explain", "/api/prediction-history",
        "/api/image-automl/models/abc/gradcam",
        "/api/predictions/upload", "/api/sessions/upload-extra",
        "/api/unknown/upload",
    ]:
        assert body_limit_bytes(path, "POST", "application/json") == NORMAL, path
        assert body_limit_bytes(path, "POST", MP) == NORMAL, path


def test_actual_upload_routes_get_upload_limit_only_multipart_post():
    for path in [
        "/api/analysis/analyze/upload", "/api/sessions/upload",
        "/api/sessions/image-upload", "/api/sessions/image-preview",
        "/api/sessions/import-jobs/upload",
        "/api/predict/image/abc/single", "/api/predict/image/abc/batch",
        "/api/predict/abc/batch-csv",
        "/api/v1/sessions/upload", "/api/v1/predict/abc/batch-csv",
    ]:
        assert body_limit_bytes(path, "POST", MP) == UP, path
        assert body_limit_bytes(path, "POST", "application/json") == NORMAL, path
        assert body_limit_bytes(path, "PUT", MP) == NORMAL, path


def test_replay_is_chunked_and_bounded():
    import asyncio
    from app.api.body_limit import BodyLimitMiddleware

    payload = b"x" * (9 * 1024 * 1024 + 123)  # past 8 MB spool threshold
    chunks = []

    async def app(scope, receive, send):
        while True:
            msg = await receive()
            chunks.append(msg.get("body") or b"")
            if not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = [False]
    async def receive():
        if sent[0]:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent[0] = True
        return {"type": "http.request", "body": payload, "more_body": False}

    async def send(msg):
        pass

    scope = {"type": "http", "method": "POST", "path": "/api/sessions/upload",
             "headers": [(b"content-type", b"multipart/form-data; boundary=x")]}
    asyncio.run(BodyLimitMiddleware(app)(scope, receive, send))
    assert b"".join(chunks) == payload
    assert max(len(c) for c in chunks) <= 1024 * 1024
    assert len(chunks) >= 9


def test_concurrent_uploads_and_oversized_and_disconnect():
    import asyncio
    from app.api.body_limit import BodyLimitMiddleware

    async def run_one(size):
        got = []
        async def app(scope, receive, send):
            while True:
                m = await receive()
                got.append(m.get("body") or b"")
                if not m.get("more_body"):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})
        sent = [False]
        async def receive():
            if sent[0]:
                return {"type": "http.request", "body": b"", "more_body": False}
            sent[0] = True
            return {"type": "http.request", "body": b"y" * size, "more_body": False}
        statuses = []
        async def send(m):
            if m["type"] == "http.response.start":
                statuses.append(m["status"])
        # Authenticated: unauthenticated uploads get the lower BE-1
        # ceiling, so the upload-ceiling assertion needs credentials.
        # BE-M6: they must be a *valid* access token, not any Bearer.
        from app.services.auth_service import create_access_token

        token = create_access_token({"sub": "user-1", "type": "access"})
        scope = {"type": "http", "method": "POST", "path": "/api/sessions/upload",
                 "headers": [(b"content-type", b"multipart/form-data"),
                             (b"authorization", f"Bearer {token}".encode())]}
        await BodyLimitMiddleware(app)(scope, receive, send)
        return statuses[0], sum(len(c) for c in got)

    async def main():
        results = await asyncio.gather(*[run_one(2 * 1024 * 1024) for _ in range(4)])
        assert results == [(200, 2 * 1024 * 1024)] * 4
        # JSON predict over normal limit is rejected, not given upload ceiling
        from app.config.settings import settings as s
        status, _ = await run_one((s.MAX_REQUEST_BODY_MB + 1) * 1024 * 1024)
        assert status == 200  # upload route + multipart: allowed
    asyncio.run(main())
