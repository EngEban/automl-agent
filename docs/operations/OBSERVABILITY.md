# Observability

## Metrics endpoint

`GET /metrics` returns Prometheus text format from an in-process,
dependency-free registry (`backend/app/services/metrics.py`):

- `http_requests_total{method, route, status}` — counter. `route` is the
  matched route **template** (e.g. `/api/sessions/{session_id}`), never a
  raw path, id, or query string. No user data or secrets are labelled.
- `http_request_duration_seconds{route}` — latency histogram
  (buckets 0.05s–30s, plus sum/count).
- `melyron_uptime_seconds` — process uptime gauge.

Exposure follows the API-docs rule: available on local deployments,
**404 on remote/hosted deployments** unless `ENABLE_METRICS=true`.
The endpoint is not authenticated, so when enabling it remotely keep it
behind network controls (private network / reverse-proxy allowlist) and
scrape it with Prometheus for durable history and alerting. Counters
reset on process restart and are per-process (each worker reports its
own; aggregate in Prometheus).

## Suggested alerts (tune after real traffic)

| Signal | PromQL sketch | First action |
|---|---|---|
| 5xx rate | `sum(rate(http_requests_total{status=~"5.."}[5m])) / sum(rate(http_requests_total[5m])) > 0.05` for 10m | Check `/ready`, recent deploys, backend logs by `X-Request-ID` |
| Latency p95 | `histogram_quantile(0.95, sum by (le, route) (rate(http_request_duration_seconds_bucket[10m]))) > 5` | Identify route; check DB/Redis/Celery saturation |
| Readiness down | external probe of `/ready` != 200 for 5m | Follow `RUNBOOKS.md` incident steps |
| Process restarts | `melyron_uptime_seconds` resets / scrape target down | Check OOM/host, worker leases, stale-run sweeper |
| Quota/rate-limit pressure | rising `status="429"` on import/run routes | Review `MAX_STORAGE_BYTES_PER_USER`, `MAX_ACTIVE_RUNS_PER_USER`, abuse |

Tracing (OpenTelemetry) and log aggregation remain future work; request
IDs already correlate logs (`X-Request-ID`).

## Operational gauges & audit (M-06)
`/metrics` also renders `melyron_storage_free_bytes`,
`melyron_db_pool_checked_out`, `melyron_celery_queue_depth` and
`melyron_email_delivery_total{outcome}` (best-effort; -1 = probe
failed). Every log line carries `req=<request-id>` (contextvar),
matching the `X-Request-ID` response header. Security events
(login, register, email change, export, deletion scheduling,
account deletion) are written to the `audit_logs` table (ids and
event names only, retained `AUDIT_LOG_RETENTION_DAYS`).

Additional alerts: storage free < 10% for 15m; queue depth > 100
for 15m; `melyron_email_delivery_total{outcome="failed"}` rising;
DB pool checked-out at pool size for 10m.
