#!/usr/bin/env python3
"""Celery beat with a real liveness heartbeat (INF-H6).

The old healthcheck grepped /proc/1/cmdline for "celerybeat", which
matches the --schedule argument even if beat itself is dead. This
wrapper runs beat with a scheduler subclass whose tick() — called
by the beat loop itself, only while it is actually scheduling —
touches a heartbeat file. The compose healthcheck asserts the
heartbeat is fresh, so a hung/dead beat reports unhealthy.

Env: BEAT_HEARTBEAT_FILE (default /tmp/celerybeat-heartbeat),
     BEAT_SCHEDULE_FILE (default /tmp/celerybeat-schedule).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def heartbeat_path() -> Path:
    return Path(os.environ.get("BEAT_HEARTBEAT_FILE", "/tmp/celerybeat-heartbeat"))


def touch_heartbeat() -> None:
    path = heartbeat_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(time.time()))


def heartbeat_fresh(max_age_seconds: float = 90) -> bool:
    try:
        return time.time() - heartbeat_path().stat().st_mtime <= max_age_seconds
    except OSError:
        return False


def main() -> int:
    from celery.beat import PersistentScheduler

    from app.worker.worker import celery_app

    class HeartbeatScheduler(PersistentScheduler):
        def tick(self, *args, **kwargs):
            touch_heartbeat()
            return super().tick(*args, **kwargs)

    touch_heartbeat()
    beat = celery_app.Beat(
        scheduler_cls=HeartbeatScheduler,
        schedule_filename=os.environ.get(
            "BEAT_SCHEDULE_FILE", "/tmp/celerybeat-schedule"
        ),
        loglevel="info",
    )
    beat.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
