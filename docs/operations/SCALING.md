# Scaling and performance operations

Phase 9 (P-01..P-11) reference: what was fixed in code, how to size
the knobs, and the honest limits that remain.

## Request path

- Sync route handlers run in AnyIO's threadpool, bounded by
  `API_THREADPOOL_TOKENS` (default 32). The remaining async routes
  (provider test, Google callback, SSE) offload sync DB/Redis work
  with `asyncio.to_thread`; the rate-limit middleware checks Redis
  off the event loop and skips the round-trip entirely for
  unlimited paths.
- `API_WORKERS` (compose default 2) runs multiple uvicorn processes
  per API container. In-process state is per worker: inference and
  visualization caches, the SSE stream registry, and the local
  rate-limit fallback. Rate limiting, leases, and run state are in
  Redis/PostgreSQL and are shared. For more API capacity, run more
  API containers behind your TLS reverse proxy.
- GZip compresses large JSON responses; SSE streams bypass it.
  Visualization responses carry a strong `ETag` (dataset file
  identity + query) with `Cache-Control: private, no-cache`, so
  unchanged charts revalidate as 304.

## Queues and workers

| Queue | Work | Compose service | Default concurrency |
| --- | --- | --- | --- |
| `training` | Standard/targetless/image training, FS benchmark, legacy analysis | `autodata-worker` | `TRAINING_WORKER_CONCURRENCY=2`, 4 GiB |
| `imports` | Async dataset imports | `autodata-worker-light` | shared, see below |
| `agent` | Pipeline Agent turns | `autodata-worker-light` | shared |
| `light` | Maintenance, email outbox, backup, PDF rendering | `autodata-worker-light` | `LIGHT_WORKER_CONCURRENCY=2`, 2 GiB |

The default queue is `light`, so a new task type can never silently
queue behind multi-hour training. Tasks are `acks_late` with
reject-on-worker-lost; run/import/agent state of record is
PostgreSQL, so the Redis result backend expires results after one
hour. Exactly one beat process schedules maintenance/outbox/backup.

Estimator parallelism is capped by `ESTIMATOR_MAX_JOBS` (default 2):
catalog `n_jobs=-1` defaults are rewritten at execution time, and
the worker sets `OMP/MKL/OPENBLAS_NUM_THREADS` to the same ceiling
unless the operator overrides them. Keep
`TRAINING_WORKER_CONCURRENCY * ESTIMATOR_MAX_JOBS <= CPU cores`.

## Database pool sizing

Per API worker process: `DB_POOL_SIZE + DB_MAX_OVERFLOW`
connections (defaults 10 + 10), `DB_POOL_TIMEOUT_SECONDS`,
`DB_POOL_RECYCLE_SECONDS`, and a server-side
`DB_STATEMENT_TIMEOUT_MS`. Budget check before raising workers:

```
API_WORKERS * API_containers * (DB_POOL_SIZE + DB_MAX_OVERFLOW)
  + training concurrency + light concurrency + beat + migrate
  < PostgreSQL max_connections (leave headroom for admin/backup)
```

## Caches (per API worker, bounded)

- Inference artifacts: `INFERENCE_MODEL_CACHE_ENTRIES` (4) and
  `INFERENCE_MODEL_CACHE_MAX_MB` (512). Signature verification runs
  on every request; an artifact larger than the byte budget is
  served uncached.
- Visualization frames: `VISUALIZATION_FRAME_CACHE_ENTRIES` (2) and
  `VISUALIZATION_FRAME_CACHE_MAX_MB` (256), keyed by dataset file
  mtime/size; callers get a shallow copy.

## SSE

Idle polling backs off from `SSE_POLL_INITIAL_SECONDS` (0.75) to
`SSE_POLL_MAX_SECONDS` (4) and resets on activity. Per-user stream
count, max duration, and session revalidation bounds are
`SSE_MAX_STREAMS_PER_USER`, `SSE_MAX_DURATION_SECONDS`,
`SSE_REVALIDATE_SECONDS`. Hundreds of simultaneous viewers of one
run would still each poll PostgreSQL/Redis; the next step at that
scale is Redis pub/sub fan-out, deliberately not built yet.

## Storage limit (the horizontal-scaling boundary)

`STORAGE_BACKEND=local` is the only implemented backend
(`app/services/storage_backend.py` is the seam). API and workers
must share one host filesystem (compose bind-mounts
`../backend/storage` into every service, with per-service memory/
CPU/pids limits). This is the binding constraint on multi-host
scaling: before running API/workers on separate hosts, implement
an S3-compatible backend behind that seam and migrate artifacts;
any other `STORAGE_BACKEND` value fails loudly today instead of
silently writing locally. Single-host vertical scaling (more API
workers/containers on the host, more queue workers) works now.

## Measured baselines (2026-12-26, this repo)

- `backend/scripts/load_simulation.py --requests 200 --concurrency 10`
  (in-process ASGI, health/metrics/404 only): 74.9 req/s,
  p50 87 ms, p95 164 ms. Says nothing about DB/training capacity.
- `pytest -m perf tests/test_performance_budgets.py`: 3 budget
  checks pass (candidate-scoped deletion check with 200 unrelated
  sessions, bounded list = 1 query, inference cache hits).
- Deletion previews, list endpoints, and account export are bounded
  by candidate/page/section caps; see P-03/P-06 in the repair
  program tracking file.
