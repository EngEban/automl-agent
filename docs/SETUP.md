# Melyron Local Setup

This guide covers local development and checks. The root [README](../README.md) is the product overview; [Architecture](ARCHITECTURE.md) documents runtime and migrations.

## Requirements

- Python 3.12 (declared as `requires-python = ">=3.12"` in `backend/pyproject.toml`; CI, Docker, Ruff target, and the hash lockfiles all use 3.12).
- Node.js 24 or later and npm 11.12.1, as declared in `frontend/package.json`.
- PostgreSQL and Redis for the full API and Celery worker workflow.
- Optional: Docker Compose for the repository's PostgreSQL 16 and Redis 7 services.
- Optional: an assigned AI provider only for Pipeline Agent runs or AI-assisted planning. Manual Standard AutoML does not require one.

## Configure the environment

The backend and Compose read the repository-root `.env`. Start from `.env.example` only when `.env` does not already exist; preserve an existing configuration. Never copy real credentials into either example file.

~~~powershell
# From the repository root
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

The main settings to configure are:

| Purpose | Variables |
| --- | --- |
| Local API and browser origins | `API_HOST`, `API_PORT`, `APP_BASE_URL`, `FRONTEND_URL`, `CORS_ORIGINS` |
| Host database and Compose database | `DATABASE_URL` (host runs); for Compose, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` (compose constructs the in-stack `DATABASE_URL` from them) |
| Celery/Redis | `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`, `REDIS_STATE_URL` (leases/rate-limit, separate logical DB), `REDIS_PASSWORD` (compose), `TRUSTED_PROXY_IPS` + `TRUSTED_PROXY_HOPS` (X-Forwarded-For parsed from the right), `RATE_LIMIT_*` |
| Authentication and cookies | `SECRET_KEY`, `ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES`, `REFRESH_TOKEN_EXPIRE_MINUTES`; optional `AUTH_COOKIE_SECURE`, `AUTH_COOKIE_SAMESITE`, `AUTH_COOKIE_DOMAIN`, and `REFRESH_RESPONSE_ENCRYPTION_KEY` |
| User-managed provider credentials | Backend-only `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`. Provider credential create/replace requires usable encryption configuration; production startup validates a strong key. |
| Optional Google sign-in | `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`. The redirect URI must match the Google OAuth client configuration. |
| Email verification | `RESEND_API_KEY`, `EMAIL_FROM`, `EMAIL_FROM_NAME`, `EMAIL_VERIFY_SUBJECT`. |
| Data and worker bounds | `MAX_FILE_SIZE_MB`, `MAX_DATASETS_PER_USER` (default 100), `MAX_STORAGE_BYTES_PER_USER` (default 5 GiB, enforced at import with HTTP 429), `UPLOAD_RECONCILIATION_GRACE_SECONDS`, `MAX_ROWS_SAMPLE`, `CSV_CHUNK_SIZE`, `DATASET_MEMORY_WARNING_MB`, `RUN_WORKER_HEARTBEAT_SECONDS`, and `RUN_WORKER_LEASE_SECONDS`. |
| ML defaults and Agent limits | `RANDOM_STATE`, `TEST_SIZE`, `VALIDATION_SIZE`, `MAX_CANDIDATE_MODELS` (automatic shortlist only), `MAX_MANUAL_MODEL_RESOURCE_UNITS`, `MAX_DENSE_CONVERSION_MB`, `PREDICTION_BATCH_SIZE`, `AGENT_MAX_ITERATIONS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_LLM_TIMEOUT_SECONDS`, `AGENT_TOOL_TIMEOUT_SECONDS`, `LLM_TEMPERATURE`, and `LLM_MAX_TOKENS`. |
| Image classification | `IMAGE_MAX_*` import ceilings (archive/uncompressed size, image count, classes, pixels/dimensions), `IMAGE_TRAIN_*` training bounds (epochs, image size, batch, dataloader workers, CPU threads, memory budget, CUDA allowance/fraction, checkpoint size, active runs per user), `IMAGE_PREDICT_*` Playground ceilings. Image classification is a first-class modality; image regression/ViT are outside V1. |
| Performance & scale | `API_WORKERS`, `TRAINING_WORKER_CONCURRENCY`, `LIGHT_WORKER_CONCURRENCY`, `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT_SECONDS`, `DB_POOL_RECYCLE_SECONDS`, `API_THREADPOOL_TOKENS`, `ESTIMATOR_MAX_JOBS`, `INFERENCE_MODEL_CACHE_*`, `VISUALIZATION_FRAME_CACHE_*`, `SSE_POLL_*`, `REPORT_RENDER_MODE` (`local`/`worker`), `STORAGE_BACKEND` (only `local` today), Celery child recycling `CELERY_TRAINING_WORKER_MAX_*` / `CELERY_LIGHT_WORKER_MAX_*` (compose sets `CELERY_WORKER_PROFILE` per worker). See [operations/SCALING.md](operations/SCALING.md). |
| Deployment posture and registration | `DEPLOYMENT_MODE` (`auto`/`local`/`remote`; `local` also needs `DEPLOYMENT_LOCAL_ACKNOWLEDGED=true`), `REGISTRATION_MODE` (`open`/`invite`/`closed`), `REGISTRATION_INVITE_CODES`, `REGISTRATION_INVITE_MAX_USES` (per-code quota, default 1), `MAX_ACTIVE_REFRESH_SESSIONS_PER_USER` (default 10) |
| Body, rate-limit and inference bounds | `MAX_REQUEST_BODY_MB`, `MAX_UPLOAD_REQUEST_BODY_MB`, `MAX_BODY_SPOOL_TOTAL_MB` + `MAX_CONCURRENT_BODY_SPOOLS` (global spool budget), `MAX_UNAUTHENTICATED_BODY_MB`, `RATE_LIMIT_AUTH_PER_MINUTE` / `RATE_LIMIT_EXPENSIVE_PER_MINUTE` / `RATE_LIMIT_MUTATION_PER_MINUTE`, `RATE_LIMIT_LOGIN_FAILURE_LIMIT` + `RATE_LIMIT_LOGIN_FAILURE_WINDOW_SECONDS` (per account), `INFERENCE_MAX_ARTIFACT_MB` (default 512), `INFERENCE_MAX_CONCURRENT_LOADS` (default 2), `AGENT_TURN_TOKEN_BUDGET` (default 200000) |
| Scheduled backups | `BACKUP_DIR` (empty disables scheduling; compose pins `/backups`), `BACKUP_PASSPHRASE` (required, environment only), `BACKUP_OFFSITE_DIR`, `BACKUP_RETENTION_DAYS`, `BACKUP_INTERVAL_HOURS`. Archives are format v2 (streamed encrypted chunks; v1 archives remain readable). |
| Targetless execution ceilings | `TARGETLESS_MAX_ROWS`, `TARGETLESS_MAX_FEATURES`, `TARGETLESS_MAX_MEMORY_MB`, `TARGETLESS_MAX_EXECUTION_SECONDS`, and `TARGETLESS_MAX_ESTIMATOR_JOBS` are server-side limits for the explicit targetless API and worker. The request contract cannot override them. Clustering and anomaly estimators also have catalog row limits; pairwise/kernel work, Isolation Forest state, Elliptic Envelope dense dimensions, and estimator concurrency are checked before fitting. |

The backend loads its settings from the environment or root `.env`. Configure the frontend with `NEXT_PUBLIC_API_BASE_URL` in `frontend/.env.local`; the API client appends `/api`. Use `frontend/.env.example` as the template. This variable is public configuration, not a secret.

For any remotely accessible deployment (including staging/beta or non-local URLs, not only `ENVIRONMENT=production`), replace example credentials, generate unique secrets (for example `python -c "import secrets; print(secrets.token_urlsafe(48))"` for `SECRET_KEY` and a Fernet key for `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`), set exact HTTPS frontend origins in `CORS_ORIGINS`/`FRONTEND_URL`, and keep secure cookies enabled. Startup rejects placeholder secrets, non-HMAC JWT algorithms, wildcard/non-HTTPS CORS, and insecure cookie overrides. Do not put backend credentials in any `NEXT_PUBLIC_*` variable.

Registration creates an inactive account until email verification. Configure the email sender for verification delivery. Google sign-in is optional and uses the server-side OAuth redirect/callback; Google secrets belong only in the backend environment. Access tokens are held in frontend memory, while the backend uses server-tracked cookies for session restore/refresh/logout and CSRF checks on modifying cookie-backed requests.

## Start PostgreSQL and Redis with Compose

From the repository root, start only the infrastructure services:

~~~powershell
docker compose --env-file .env -f docker/docker-compose.yml up -d postgres redis
~~~

The Compose mapping binds PostgreSQL to localhost port 5433 and Redis to localhost port 6479, matching the example host URLs. This command starts only those two services; it does not run migrations or start the API, worker, or frontend.

Stop those services without removing their named data volumes:

~~~powershell
docker compose --env-file .env -f docker/docker-compose.yml stop postgres redis
~~~

## Backend installation and startup

From the repository root in PowerShell:

Hash-locked installs are the supported path (INF-15): install from the
hashed lockfile first, not from the loose pin files.

~~~powershell
Set-Location backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements-dev.lock.txt
~~~

`requirements-dev.lock.txt` (development/CI) and `requirements.lock.txt`
(runtime, used by the Docker images) are generated with
`pip-compile --allow-unsafe --generate-hashes` (Python 3.12) from
`requirements-dev.txt` / `requirements.txt`, which remain the pin
sources for lock generation (`requirements-dev.txt` adds pytest,
pytest-cov, Ruff, pyright, and pip-audit on top of the runtime pins).
Regenerate both lockfiles in the same change whenever a `requirements*.txt`
pin changes — CI gates drift via
`backend/scripts/check_requirements_lock_sync.py` — and audit the full
lock with
`pip-audit -r requirements.lock.txt --ignore-vuln CVE-2026-137940`
(the Pillow ignore is documented in CI; torch/torchvision `+cpu`
builds are not on PyPI and are skipped by pip-audit).

### Apply database migrations

Alembic is the schema upgrade path. For a new development database, inspect its connection target, then from the repository root run:

~~~powershell
python -m alembic -c backend/alembic.ini upgrade head
~~~

For an existing database, take and verify a restorable backup, confirm its current Alembic revision, and review the upgrade scripts before running this command. Do not point it at a database whose owner, contents, or schema history are unknown.

A pre-Alembic database may be stamped at `0001_initial_schema` only after comparing its existing five tables with that revision's columns, constraints, indexes, and data assumptions. Back up first. Do not stamp, drop, reset, or manually edit database rows to bypass migration checks. Check the current head with `python -m alembic -c backend/alembic.ini heads` instead of trusting prose; the chain is listed in [Architecture](ARCHITECTURE.md).

### Run the API and worker

Apply the migration as described above, then from `backend/` with the virtual environment active:

~~~powershell
python -m uvicorn app.main:app --reload --port 8100
~~~

Open `http://localhost:8100/docs` for the live OpenAPI schema. The application logs that migrations must be applied; it does not apply them on startup.

In a second terminal, from `backend/`, start the Windows-compatible Celery worker (all queues in one process locally):

~~~powershell
celery -A app.worker.worker:celery_app worker --pool=solo --queues=training,imports,agent,light --loglevel=info
~~~

Compose instead runs queue-isolated workers: `autodata-worker`
(`training` queue, concurrency `TRAINING_WORKER_CONCURRENCY`, default 2)
and `autodata-worker-light` (`imports,agent,light`, default 2), plus
exactly one `autodata-beat` scheduler. The local API and worker both
need the same database, Redis URLs, and storage configuration.

## Frontend installation and startup

From `frontend/`:

~~~powershell
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm ci
npm.cmd run dev -- --hostname 127.0.0.1 --port 3000
~~~

Open `http://localhost:3000`. Configure `NEXT_PUBLIC_API_BASE_URL` to the backend origin when the API is not at its development default. The backend's `CORS_ORIGINS` must allow the frontend origin.

## Docker Compose application workflow

From the repository root, `docker/docker-compose.yml` builds and starts the full stack: PostgreSQL, authenticated Redis, the slim API image (no Chromium; `API_WORKERS` uvicorn processes, PDF rendering dispatched to the light queue), training and light workers (worker image with Chromium), one beat scheduler, and the frontend service. All published ports are loopback-only; public exposure goes through a TLS reverse proxy you operate.

Migrations are an explicit step, never automatic: take a backup, run `docker compose --env-file .env -f docker/docker-compose.yml --profile migrate run --rm autodata-migrate`, then `docker compose --env-file .env -f docker/docker-compose.yml up -d` (both flags are required from the repository root: the compose file lives in `docker/`, `.env` at the root). It changes the configured database schema; review the target database and migration procedure above before using it.

On Linux, `backend/storage` (bind-mounted into the API/workers) must be writable by uid 10001, the non-root container user: `sudo chown -R 10001:10001 backend/storage` once before the first `up`. Scheduled backups write to the `backups` volume at `/backups` (compose pins `BACKUP_DIR` there; the image creates it owned by uid 10001, and `docs/operations/RUNBOOKS.md` covers fixing a pre-existing root-owned volume). `BACKUP_PASSPHRASE` must still be set in `.env` or backups refuse to run.

## Tests and quality checks

These commands inspect or build the checked-out code; they do not start live AI providers. From `backend/`:

~~~powershell
python -m pytest -q
python -m pytest -q --cov=app --cov-report=term   # coverage (T-01)
python -m pytest -m perf tests/test_performance_budgets.py  # opt-in budgets (T-05)
python scripts/check_api_docs.py                  # API.md completeness (DOC-03)
python scripts/check_flaky.py --runs 3 tests/test_api.py    # flaky hunt (T-08)
python -m compileall -q app tests scripts
python -m pip check
python -m ruff check app tests
python -m pyright                                 # enforced-clean modules (T-07)
~~~

From `frontend/`:

~~~powershell
npm test
npm run lint
npm run typecheck
npm run build
npm run e2e:smoke   # Playwright; needs the e2e compose stack
~~~

Frontend tests are Node.js built-in test files under `frontend/tests`
(state logic plus real component render tests) run by the `test` npm
script. Declared npm scripts are `dev`, `build`, `start`, `lint`,
`typecheck`, `test`, `e2e`, and `e2e:smoke`. See
[frontend/README.md](../frontend/README.md) for details.


## Hardening configuration

Remote/staging/Beta deployments must set distinct `SECRET_KEY`,
`PROVIDER_CREDENTIAL_ENCRYPTION_KEY`, and `ARTIFACT_SIGNING_KEY` values.
Unsigned legacy model artifacts are rejected remotely; retrain or re-export
them. `DEPLOYMENT_MODE` selects the security posture: `auto` (default)
infers local vs remote from `ENVIRONMENT` and the public URLs, `remote`
forces the hardened posture, and `local` forces the local posture and
requires `DEPLOYMENT_LOCAL_ACKNOWLEDGED=true` (isolated single-tenant
installs only). `ALLOW_LOCAL_PROVIDER_ENDPOINTS` defaults to false and
startup refuses it on any remotely accessible deployment; loopback
provider endpoints are available only under the local posture.
`ENABLE_API_DOCS` defaults to false and should only be enabled for
isolated/single-tenant deployments. The resource bounds above
(spool budget, rate-limit identity, invite quota, inference caps,
agent token budget) are safe at their defaults; raise them only
with the sizing notes in [operations/SCALING.md](operations/SCALING.md)
and [ARCHITECTURE.md](ARCHITECTURE.md).
See `docs/hardening/EXECUTION_STATUS.md` and `docs/operations/RUNBOOKS.md`.
