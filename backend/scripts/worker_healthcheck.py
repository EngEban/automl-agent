"""Celery worker healthcheck that proves the pool, not just the parent.

INF-LOW: ``celery inspect ping`` is answered by the worker's main
process (pidbox), so it reports ``pong`` even when every prefork
pool child is dead or wedged and no task can execute. This check
additionally reads ``inspect stats`` for the pool process PIDs the
worker itself reports and verifies each one is alive and not a
zombie in this container's /proc (the healthcheck runs inside the
worker container, so the PIDs are in the same pid namespace).

Usage: python scripts/worker_healthcheck.py [hostname-prefix]
The destination is ``<prefix>@$HOSTNAME`` (default prefix
``celery``, matching compose workers; the e2e worker is started
with ``--hostname=e2e-worker@%h`` and passes ``e2e-worker``).
Exit 0 = healthy, 1 = unhealthy (reason on stdout for docker logs).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Run as `python scripts/worker_healthcheck.py` (compose healthcheck,
# CI exec): sys.path[0] is scripts/, not the backend root, so `app`
# is unimportable without this bootstrap (same pattern as the other
# container scripts). In the image parents[1] is /app.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pool_pids(stats: dict | None, destination: str) -> list[int]:
    """Pool child PIDs from an inspect-stats reply, [] if absent."""
    if not stats:
        return []
    pool = (stats.get(destination) or {}).get("pool") or {}
    processes = pool.get("processes") or []
    return [int(pid) for pid in processes]


def pid_alive(pid: int, proc_root: Path = Path("/proc")) -> bool:
    """True when /proc/<pid> exists and the process is not a zombie."""
    try:
        stat = (proc_root / str(pid) / "stat").read_text(encoding="utf-8")
    except OSError:
        return False
    # comm (field 2) is parenthesised and may contain spaces/parens;
    # the state field is the first token after the closing paren.
    closing = stat.rfind(")")
    if closing == -1:
        return False
    fields = stat[closing + 1:].split()
    return bool(fields) and fields[0] != "Z"


def check(inspect, destination: str, proc_root: Path = Path("/proc")) -> tuple[bool, str]:
    """Run ping + pool-liveness against a Celery Inspect object."""
    ping = inspect.ping() or {}
    reply = ping.get(destination) or {}
    if reply.get("ok") != "pong":
        return False, f"no pong from {destination}: {ping!r}"
    pids = pool_pids(inspect.stats(), destination)
    if not pids:
        return False, f"{destination} ponged but reports no pool processes"
    dead = [pid for pid in pids if not pid_alive(pid, proc_root)]
    if dead:
        return False, f"{destination} pool processes dead/zombie: {dead}"
    return True, f"{destination} pong, pool alive: {pids}"


def main(argv: list[str]) -> int:
    prefix = argv[1] if len(argv) > 1 else "celery"
    destination = f"{prefix}@{os.environ.get('HOSTNAME', '')}"
    # Imported lazily so the pure helpers above stay unit-testable
    # without settings/broker configuration.
    from app.worker.worker import celery_app

    inspect = celery_app.control.inspect(destination=[destination], timeout=5)
    ok, message = check(inspect, destination)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
