"""Guard against lockfile pins that cannot run together.

Regression: kombu 5.7's Redis transport requires redis-py >= 6.1 at
runtime, but the lock pinned redis 5.0.8, so the Celery worker crashed
on startup with VersionMismatch whenever a Redis broker was configured.
"""
from __future__ import annotations

import re
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


def _pinned(lock_name: str, package: str) -> tuple[int, ...]:
    text = (BACKEND / lock_name).read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(package)}==([0-9]+(?:\.[0-9]+)*)", text, re.M)
    assert match, f"{package} not pinned in {lock_name}"
    return tuple(int(part) for part in match.group(1).split("."))


def test_redis_pin_satisfies_kombu_redis_transport_minimum():
    for lock in ("requirements.lock.txt", "requirements-dev.lock.txt"):
        kombu = _pinned(lock, "kombu")
        redis = _pinned(lock, "redis")
        if kombu >= (5, 6):
            assert redis >= (6, 1), (
                f"{lock}: kombu {kombu} Redis transport requires "
                f"redis-py >= 6.1, pinned {redis}"
            )
