"""Lightweight local load/failure simulation (in-process ASGI only).

Safety bounds: this harness has no URL argument and cannot reach any
external service — it drives the FastAPI app through Starlette's
TestClient in the same process. Requests are capped at 5000 and
concurrency at 50. It measures the cheap, dependency-free surface
(`/health`, `/metrics`, and an unknown route for failure handling);
it does not exercise the database, Redis, Celery, or training, so
results say nothing about end-to-end run capacity.

Usage:
    python scripts/load_simulation.py --requests 200 --concurrency 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MAX_REQUESTS = 5000
MAX_CONCURRENCY = 50
SCENARIOS = ("/health", "/metrics", "/definitely-not-a-route")


def run_load(requests: int = 200, concurrency: int = 10) -> dict:
    if not 1 <= requests <= MAX_REQUESTS:
        raise SystemExit(f"--requests must be between 1 and {MAX_REQUESTS}")
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise SystemExit(f"--concurrency must be between 1 and {MAX_CONCURRENCY}")
    from fastapi.testclient import TestClient

    from app.main import app
    from app.services import metrics

    metrics.reset_metrics()
    client = TestClient(app, raise_server_exceptions=False)

    def one(index: int) -> tuple[str, int, float]:
        path = SCENARIOS[index % len(SCENARIOS)]
        started = time.perf_counter()
        response = client.get(path)
        return path, response.status_code, time.perf_counter() - started

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, range(requests)))
    elapsed = time.perf_counter() - started

    latencies_ms = sorted(seconds * 1000 for _, _, seconds in results)
    by_path: dict[str, dict[str, int]] = {}
    for path, status, _ in results:
        bucket = by_path.setdefault(path, {})
        bucket[str(status)] = bucket.get(str(status), 0) + 1

    def percentile(p: float) -> float:
        index = min(len(latencies_ms) - 1, int(round(p / 100 * len(latencies_ms))) - 1)
        return round(latencies_ms[max(0, index)], 3)

    return {
        "requests": requests,
        "concurrency": concurrency,
        "elapsed_seconds": round(elapsed, 3),
        "requests_per_second": round(requests / elapsed, 1) if elapsed else None,
        "latency_ms": {
            "mean": round(statistics.fmean(latencies_ms), 3),
            "p50": percentile(50),
            "p95": percentile(95),
            "max": round(latencies_ms[-1], 3),
        },
        "status_by_path": by_path,
        "note": "In-process ASGI only; no DB/Redis/Celery/training exercised.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args(argv)
    print(json.dumps(run_load(args.requests, args.concurrency), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
