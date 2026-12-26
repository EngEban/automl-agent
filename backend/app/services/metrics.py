"""In-process operational metrics in Prometheus text format.

Deliberately dependency-free and privacy-safe: labels are only the HTTP
method, the matched route *template* (never the raw path, ids, or query
string), and the status code. No user ids, emails, dataset names, or
secrets can appear. Counters reset on process restart; scrape them with
Prometheus (or any compatible collector) for durable history/alerts.
"""

from __future__ import annotations

import threading
import time

_LOCK = threading.Lock()
_STARTED = time.monotonic()
# (method, route_template, status) -> count
_REQUESTS: dict[tuple[str, str, int], int] = {}
# route_template -> [count, total_seconds, {bucket_le: cumulative_count}]
_LATENCY: dict[str, list] = {}
_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


def record_request(method: str, route_template: str, status: int, seconds: float) -> None:
    with _LOCK:
        key = (method.upper(), route_template, int(status))
        _REQUESTS[key] = _REQUESTS.get(key, 0) + 1
        entry = _LATENCY.setdefault(
            route_template, [0, 0.0, {bucket: 0 for bucket in _BUCKETS}]
        )
        entry[0] += 1
        entry[1] += max(0.0, seconds)
        for bucket in _BUCKETS:
            if seconds <= bucket:
                entry[2][bucket] += 1


def reset_metrics() -> None:
    """Test helper; production code never resets counters."""
    with _LOCK:
        _REQUESTS.clear()
        _LATENCY.clear()


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_prometheus() -> str:
    with _LOCK:
        requests = dict(_REQUESTS)
        latency = {
            route: (entry[0], entry[1], dict(entry[2]))
            for route, entry in _LATENCY.items()
        }
    lines = [
        "# HELP melyron_uptime_seconds Seconds since this process started.",
        "# TYPE melyron_uptime_seconds gauge",
        f"melyron_uptime_seconds {time.monotonic() - _STARTED:.3f}",
        "# HELP http_requests_total HTTP requests by method, route template, status.",
        "# TYPE http_requests_total counter",
    ]
    for (method, route, status), count in sorted(requests.items()):
        lines.append(
            f'http_requests_total{{method="{_escape(method)}",'
            f'route="{_escape(route)}",status="{status}"}} {count}'
        )
    lines += [
        "# HELP http_request_duration_seconds HTTP request latency by route template.",
        "# TYPE http_request_duration_seconds histogram",
    ]
    for route, (count, total, buckets) in sorted(latency.items()):
        for bucket in _BUCKETS:
            lines.append(
                f'http_request_duration_seconds_bucket{{route="{_escape(route)}",'
                f'le="{bucket}"}} {buckets[bucket]}'
            )
        lines.append(
            f'http_request_duration_seconds_bucket{{route="{_escape(route)}",'
            f'le="+Inf"}} {count}'
        )
        lines.append(
            f'http_request_duration_seconds_sum{{route="{_escape(route)}"}} {total:.6f}'
        )
        lines.append(
            f'http_request_duration_seconds_count{{route="{_escape(route)}"}} {count}'
        )
    lines += _operational_gauges()
    return "\n".join(lines) + "\n"


def _operational_gauges() -> list[str]:
    """Disk / DB-pool / queue / email gauges (M-06), best-effort.

    No labels carry user data. Each probe is isolated so a broken
    dependency renders as -1 instead of breaking /metrics.
    """
    lines = [
        "# HELP melyron_storage_free_bytes Free bytes on the storage volume.",
        "# TYPE melyron_storage_free_bytes gauge",
    ]
    try:
        import shutil

        from app.config.settings import settings

        usage = shutil.disk_usage(settings.STORAGE_DIR)
        lines.append(f"melyron_storage_free_bytes {usage.free}")
        lines.append(f"melyron_storage_total_bytes {usage.total}")
    except Exception:
        lines.append("melyron_storage_free_bytes -1")
    try:
        from app.db.session import engine

        pool = engine.pool
        lines.append(f"melyron_db_pool_checked_out {pool.checkedout()}")
        lines.append(f"melyron_db_pool_size {pool.size()}")
    except Exception:
        lines.append("melyron_db_pool_checked_out -1")
    try:
        import redis as redis_lib

        from app.config.settings import settings as _settings

        client = redis_lib.Redis.from_url(
            _settings.CELERY_BROKER_URL, socket_timeout=1.0,
            socket_connect_timeout=1.0,
        )
        lines.append(f"melyron_celery_queue_depth {int(client.llen('celery'))}")
    except Exception:
        lines.append("melyron_celery_queue_depth -1")
    try:
        from app.services.notification_service import email_delivery_status

        status = email_delivery_status()
        for key in ("sent", "failed", "not_configured"):
            lines.append(
                f'melyron_email_delivery_total{{outcome="{key}"}} {status[key]}'
            )
    except Exception:
        pass
    return lines
