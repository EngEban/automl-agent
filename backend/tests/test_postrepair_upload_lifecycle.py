import asyncio
import os
import pytest
from app.api.body_limit import BodyLimitMiddleware


def run(
    app, messages, path="/api/sessions/upload", ctype=b"multipart/form-data; boundary=x"
):
    sent = []

    async def receive():
        return (
            messages.pop(0)
            if messages
            else {"type": "http.request", "body": b"", "more_body": False}
        )

    async def send(m):
        sent.append(m)

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [(b"content-type", ctype)],
    }
    asyncio.run(BodyLimitMiddleware(app)(scope, receive, send))
    return sent


def test_disconnect_and_downstream_exception_cleanup():
    async def app(scope, receive, send):
        raise AssertionError("should not run")

    run(app, [{"type": "http.disconnect"}])

    async def boom(scope, receive, send):
        await receive()
        raise RuntimeError("downstream")

    with pytest.raises(RuntimeError):
        run(boom, [{"type": "http.request", "body": b"x" * 100, "more_body": False}])


def test_chunked_replay_above_spool():
    sizes = []

    async def app(scope, receive, send):
        while True:
            m = await receive()
            sizes.append(len(m["body"]))
            if not m["more_body"]:
                break

    payload = b"y" * (9 * 1024 * 1024)
    run(app, [{"type": "http.request", "body": payload, "more_body": False}])
    assert max(sizes) <= 1024 * 1024 and sum(sizes) == len(payload)


@pytest.mark.skipif(
    os.environ.get("MELYRON_UPLOAD_STRESS") != "1",
    reason="stress opt-in: MELYRON_UPLOAD_STRESS=1",
)
def test_concurrent_stress():
    async def one():
        async def app(scope, receive, send):
            while (await receive())["more_body"]:
                pass

        msgs = [
            {
                "type": "http.request",
                "body": b"z" * (2 * 1024 * 1024),
                "more_body": False,
            }
        ]

        async def receive():
            return (
                msgs.pop(0)
                if msgs
                else {"type": "http.request", "body": b"", "more_body": False}
            )

        async def send(m):
            pass

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/sessions/upload",
            "headers": [(b"content-type", b"multipart/form-data")],
        }
        await BodyLimitMiddleware(app)(scope, receive, send)

    async def main():
        await asyncio.gather(*[one() for _ in range(8)])

    asyncio.run(main())
