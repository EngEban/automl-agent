# Melyron Local Setup

This guide covers local development and checks. The root [README](../README.md) is the product overview; [Architecture](ARCHITECTURE.md) documents runtime and migrations.

## Requirements

- Python 3.11 is the backend Ruff target in `backend/pyproject.toml`. The requirements files do not declare a separate `requires-python` range.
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
| Host database and Compose database | `DATABASE_URL`; for Compose, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, and `DATABASE_URL_DOCKER` |
| Celery/Redis | `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` |
| Authentication and cookies | `SECRET_KEY`, `ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES`, `REFRESH_TOKEN_EXPIRE_MINUTES`; optional `AUTH_COOKIE_SECURE`, `AUTH_COOKIE_SAMESITE`, `AUTH_COOKIE_DOMAIN`, and `REFRESH_RESPONSE_ENCRYPTION_KEY` |
| User-managed provider credentials | Backend-only `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`. Provider credential create/replace requires usable encryption configuration; production startup validates a strong key. |
| Optional Google sign-in | `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`. The redirect URI must match the Google OAuth client configuration. |
| Email verification | `RESEND_API_KEY`, `EMAIL_FROM`, `EMAIL_FROM_NAME`, `EMAIL_VERIFY_SUBJECT`. |
| Data and worker bounds | `MAX_FILE_SIZE_MB`, `MAX_DATASETS_PER_USER` (default 100), `MAX_STORAGE_BYTES_PER_USER` (default 5 GiB, enforced at import with HTTP 429), `UPLOAD_RECONCILIATION_GRACE_SECONDS`, `MAX_ROWS_SAMPLE`, `CSV_CHUNK_SIZE`, `DATASET_MEMORY_WARNING_MB`, `RUN_WORKER_HEARTBEAT_SECONDS`, and `RUN_WORKER_LEASE_SECONDS`. |
| ML defaults and Agent limits | `RANDOM_STATE`, `TEST_SIZE`, `VALIDATION_SIZE`, `MAX_CANDIDATE_MODELS` (automatic shortlist only), `MAX_MANUAL_MODEL_RESOURCE_UNITS`, `MAX_DENSE_CONVERSION_MB`, `PREDICTION_BATCH_SIZE`, `AGENT_MAX_ITERATIONS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_LLM_TIMEOUT_SECONDS`, `AGENT_TOOL_TIMEOUT_SECONDS`, `LLM_TEMPERATURE`, and `LLM_MAX_TOKENS`. |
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

~~~powershell
Set-Location backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
~~~

`requirements-dev.txt` includes the pinned runtime dependencies and adds pytest and Ruff. Production/runtime installation uses `python -m pip install -r requirements.txt`.

Hash-locked installs are available via `requirements.lock.txt` (runtime) and
`requirements-dev.lock.txt` (development), generated with
`pip-compile --generate-hashes` (Python 3.12). Install with
`python -m pip install --require-hashes -r requirements.lock.txt`.
Regenerate both lockfiles in the same change whenever a `requirements*.txt`
pin changes.

### Apply database migrations

Alembic is the schema upgrade path. For a new development database, inspect its connection target, then from the repository root run:

~~~powershell
python -m alembic -c backend/alembic.ini upgrade head
~~~

For an existing database, take and verify a restorable backup, confirm its current Alembic revision, and review the upgrade scripts before running this command. Do not point it at a database whose owner, contents, or schema history are unknown.

A pre-Alembic database may be stamped at `0001_initial_schema` only after comparing its existing five tables with that revision's columns, constraints, indexes, and data assumptions. Back up first. Do not stamp, drop, reset, or manually edit database rows to bypass migration checks. The current head is `e3f6a8c1d204`; the full chain is listed in [Architecture](ARCHITECTURE.md).

### Run the API and worker

Apply the migration as described above, then from `backend/` with the virtual environment active:

~~~powershell
python -m uvicorn app.main:app --reload --port 8100
~~~

Open `http://localhost:8100/docs` for the live OpenAPI schema. The application logs that migrations must be applied; it does not apply them on startup.

In a second terminal, from `backend/`, start the Windows-compatible Celery worker:

~~~powershell
celery -A app.worker.worker:celery_app worker --pool=solo --loglevel=info
~~~

The Compose worker uses concurrency 2 on its Linux container. The local API and worker both need the same database, Redis URLs, and storage configuration.

## Frontend installation and startup

From `frontend/`:

~~~powershell
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm ci
npm.cmd run dev -- --hostname 127.0.0.1 --port 3000
~~~

Open `http://localhost:3000`. Configure `NEXT_PUBLIC_API_BASE_URL` to the backend origin when the API is not at its development default. The backend's `CORS_ORIGINS` must allow the frontend origin.

## Docker Compose application workflow

From the repository root, `docker/docker-compose.yml` can build and start the backend and worker with PostgreSQL and Redis dependencies:

~~~powershell
docker compose --env-file .env -f docker/docker-compose.yml up --build backend autodata-worker
~~~

This full workflow also starts the `autodata-migrate` service, which runs `alembic upgrade head` before the API/worker start. It changes the configured database schema. Review the target database and migration procedure above before using it. The frontend remains a separate local Next.js process unless you provide another deployment layer.

## Tests and quality checks

These commands inspect or build the checked-out code; they do not start live AI providers. From `backend/`:

~~~powershell
python -m pytest -q
python -m compileall -q app tests scripts
python -m pip check
python -m ruff check .
~~~

From `frontend/`:

~~~powershell
node --test
npm run lint
npm run typecheck
npm run build
~~~

Frontend tests are Node.js built-in test files under `frontend/tests`; `package.json` does not define an npm `test` script. The declared npm scripts are `dev`, `build`, `start`, `lint`, and `typecheck`. See [frontend/README.md](../frontend/README.md) for details.


## Hardening configuration

Remote/staging/Beta deployments must set distinct `SECRET_KEY`,
`PROVIDER_CREDENTIAL_ENCRYPTION_KEY`, and `ARTIFACT_SIGNING_KEY` values.
Unsigned legacy model artifacts are rejected remotely; retrain or re-export
them. `ALLOW_LOCAL_PROVIDER_ENDPOINTS` and `ENABLE_API_DOCS` default to
false and should only be enabled for isolated/single-tenant deployments.
See `docs/hardening/EXECUTION_STATUS.md` and `docs/operations/RUNBOOKS.md`.
