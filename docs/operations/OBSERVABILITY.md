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

## Operational gauges & audit (M-06, INF-M10)
`/metrics` also renders `melyron_storage_free_bytes`,
`melyron_db_pool_checked_out`,
`melyron_celery_queue_depth{queue}` (per real queue:
training/imports/agent/light — the old unlabelled gauge measured
the unused `celery` queue and always read 0),
`melyron_backup_age_seconds` (newest file under `BACKUP_DIR`),
`melyron_beat_heartbeat_age_seconds` (beat scheduler tick file),
`melyron_process_info{pid,role}` (counters are per-process;
aggregate by pid/role or scrape each worker) and
`melyron_email_outbox_rows{status} (outbox table counts; dispatch runs in the light worker)` (best-effort; -1 = probe
failed / not visible to this process). In compose the API mounts
`/backups` and `/beat-state` read-only so the backup/beat gauges
are real there. Celery task-duration histograms are NOT exported
yet (they need worker-side signal wiring); queue depth + run
leases are the current saturation signal. Every log line carries `req=<request-id>` (contextvar),
matching the `X-Request-ID` response header. Security events
(login, register, email change, export, deletion scheduling,
account deletion) are written to the `audit_logs` table (ids and
event names only, retained `AUDIT_LOG_RETENTION_DAYS`).

Additional alerts: storage free < 10% for 15m;
`melyron_celery_queue_depth{queue="training"} > 20` for 30m (light/
imports/agent > 100 for 15m); `melyron_backup_age_seconds > 90000`
(25h) or `== -1` in compose for 1h;
`melyron_beat_heartbeat_age_seconds > 180` or `== -1` in compose
for 10m; `melyron_email_outbox_rows{status="failed"}` rising;
DB pool checked-out at pool size for 10m. There is no bundled
Alertmanager/notification channel: wiring these rules into your
Prometheus/Alertmanager (or an external uptime probe on `/ready`)
is a deployment step, not something the app can do for itself.
