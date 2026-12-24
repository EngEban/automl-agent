"""Check that the isolated API, PostgreSQL, Redis, Celery worker, and mock connect."""
from __future__ import annotations

import json
import time
from urllib.request import Request, urlopen

from redis import Redis
from sqlalchemy import text

from app.config.settings import settings
from app.db.session import engine
from app.worker.worker import celery_app


def _check_http(url: str) -> None:
    with urlopen(url, timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP smoke check failed for {url}.")


def _check_mock_completion() -> None:
    payload = {
        "model": "melyron-e2e-mock",
        "messages": [{"role": "user", "content": "E2E infrastructure smoke"}],
        "response_format": {"type": "json_object"},
    }
    request = Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=5) as response:
        completion = json.load(response)
    choices = completion.get("choices")
    if not choices or choices[0].get("message", {}).get("content") != '{"ok":true}':
        raise RuntimeError("The isolated mock provider returned an unexpected completion.")


def main() -> None:
    with engine.connect() as connection:
        database_name = connection.execute(text("SELECT current_database()")).scalar_one()
        if database_name != "melyron_e2e":
            raise RuntimeError("Connected database is not the isolated E2E database.")
        connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()

    Redis.from_url(settings.CELERY_BROKER_URL, socket_timeout=3).ping()
    Redis.from_url(settings.CELERY_RESULT_BACKEND, socket_timeout=3).ping()
    _check_http("http://127.0.0.1:8000/health")
    _check_http("http://127.0.0.1:8080/health")
    _check_mock_completion()

    inspector = celery_app.control.inspect(timeout=2)
    worker_response = None
    for _attempt in range(15):
        worker_response = inspector.ping()
        if worker_response:
            break
        time.sleep(2)
    if not worker_response or not any(
        isinstance(response, dict) and response.get("ok") == "pong"
        for response in worker_response.values()
    ):
        raise RuntimeError("No real Celery worker answered the isolated Redis broker.")

    print("E2E smoke passed: PostgreSQL/migrations, Redis, API, Celery worker, mock provider.")


if __name__ == "__main__":
    main()
