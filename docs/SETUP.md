# Local setup and verification

## Requirements

- Python 3.11 or later.
- PostgreSQL and Redis for the full API and worker runtime.
- An Ollama endpoint or another supported LiteLLM provider for live Pipeline Agent requests.
- Groq credentials only if live Report Agent generation is enabled.

The backend can be imported and its automated tests can run without PostgreSQL, Redis, Kaggle credentials, or live LLM requests. Runtime dependencies are pinned in `backend/requirements.txt`; test and development dependencies are in `backend/requirements-dev.txt`, which includes the runtime file.

## Environment

Create .env from .env.example only if .env does not already exist. Preserve existing .env files and never put real credentials in .env.example.

PowerShell:

    if (-not (Test-Path .env)) { Copy-Item .env.example .env }

Configure the host-side DATABASE_URL, optional Compose DATABASE_URL_DOCKER, POSTGRES_* values, Redis URLs, CORS origins, and the two separate agent configurations. REPORT_AGENT_ENABLED defaults to false; provide a valid Report Agent key before enabling live Groq generation. The Next.js frontend has its own non-secret NEXT_PUBLIC_API_BASE_URL setting in frontend/.env.example.

Percent-encode URL-reserved characters in database passwords inside both database URLs; for example, encode @ as %40.

## Windows PowerShell local review (without Docker)

This workflow uses the existing `backend/.venv` and `frontend/node_modules`. It does not install packages. The API requires PostgreSQL at `localhost:5433` and Redis at `localhost:6479`; both must be running before migrations, Celery, or background runs can work. Use PostgreSQL 16 and Redis 7 (or a compatible Redis service) with the existing host-side URLs in the root `.env`.

Open an elevated PowerShell window if Windows requires administrator rights to start services. Find the installed service names, start services that are stopped, and keep this window open so you can stop only services started in this session:

    $pgService = Get-Service | Where-Object { $_.Name -match '^postgresql' -or $_.DisplayName -match 'PostgreSQL' } | Select-Object -First 1
    $redisService = Get-Service | Where-Object { $_.Name -match 'redis|memurai' -or $_.DisplayName -match 'redis|memurai' } | Select-Object -First 1
    if (-not $pgService) { throw 'A local PostgreSQL Windows service was not found.' }
    if (-not $redisService) { throw 'A local Redis-compatible Windows service was not found.' }
    $startedForReview = @()
    foreach ($service in @($pgService, $redisService)) {
        if ($service.Status -ne 'Running') {
            Start-Service -Name $service.Name
            $startedForReview += $service.Name
        }
    }
    if (-not (Test-NetConnection 127.0.0.1 -Port 5433 -InformationLevel Quiet)) { throw 'PostgreSQL is not listening on localhost:5433.' }
    if (-not (Test-NetConnection 127.0.0.1 -Port 6479 -InformationLevel Quiet)) { throw 'Redis is not listening on localhost:6479.' }

If either service is not installed as a Windows service, start it using the service manager or installation that owns it, then confirm the configured port is listening. Do not initialize or reset a database to work around a connection error.

From the repository root, apply pending migrations. This command requires the existing local database and does not reset it:

    Set-Location C:\Eban_projects\autodata-tool
    .\backend\.venv\Scripts\python.exe -m alembic -c backend\alembic.ini upgrade head

Start the API in its own PowerShell window, from the repository root:

    Set-Location C:\Eban_projects\autodata-tool
    .\backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8100 --reload

Start the Celery worker in another window, from the backend directory. Windows uses the `solo` pool:

    Set-Location C:\Eban_projects\autodata-tool\backend
    .\.venv\Scripts\python.exe -m celery -A app.worker.worker:celery_app worker --pool=solo --loglevel=info

Start the frontend in another window. Copy its example environment only when `.env.local` is absent; the example contains the local API origin and no credentials:

    Set-Location C:\Eban_projects\autodata-tool\frontend
    if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
    npm.cmd run dev -- --hostname 127.0.0.1 --port 3000

Open the frontend at http://localhost:3000, API documentation at http://localhost:8100/docs, and the liveness endpoint at http://localhost:8100/health. Stop the API, worker, and frontend with Ctrl+C in their own windows. In the service window, stop only services this session started:

    foreach ($serviceName in $startedForReview) { Stop-Service -Name $serviceName }

The backend defaults and `.env.example` use port 3000 for the frontend. If an existing root `.env` has a different `FRONTEND_URL`, set that non-secret URL to `http://localhost:3000`; ensure `CORS_ORIGINS` includes `http://localhost:3000` and `http://127.0.0.1:3000`. The frontend API client defaults to `http://localhost:8100` and reads `NEXT_PUBLIC_API_BASE_URL` from `frontend/.env.local` when set.

User-managed AI provider credentials require a valid `PROVIDER_CREDENTIAL_ENCRYPTION_KEY` in the root `.env`. The application starts without it, but provider credential create/replace operations fail closed. Generate a new key only when no existing provider credentials depend on another key; retain the key securely and never print it in logs or include it in frontend configuration. Check `REPORT_AGENT_ENABLED` before generating reports: when enabled, report generation may make a live request to the configured Report Agent provider.

## User-managed provider credentials

Provider profiles store credentials only as Fernet authenticated ciphertext. Set PROVIDER_CREDENTIAL_ENCRYPTION_KEY in the backend-only root .env; never put it in a frontend environment file, commit it, reuse SECRET_KEY, or store it in the database. The application does not require this key at startup. Credential create/replace operations fail closed until a valid key is configured.

Generate a Fernet key in a trusted local shell and copy it directly into the backend .env:

    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

The example value in .env.example is deliberately not a valid key. The API exposes only whether a credential is configured; it never returns saved secrets or ciphertext. Provider connection checks are explicit user-triggered requests and use short synthetic prompts without datasets or chat history.

Credential ciphertext is versioned (enc:v1:). Do not replace the active key while v1 credentials exist: they would become unreadable. A future rotation must add a key ring that can decrypt the old version and encrypt a new version, re-encrypt each row in a controlled transaction or resumable batch, verify all rows, and only then retire the old key. Back up the encrypted database and old key securely before rotation; never log or expose either key.

## Docker Compose development

The existing Compose file also defines application, worker, and migration services. For local infrastructure checks, select only PostgreSQL and Redis so no application containers or migrations start. From the repository root, create .env only when it is absent, then run:

    docker compose --env-file .env -f docker/docker-compose.yml up -d postgres redis

Stop only those services without removing their named data volumes with:

    docker compose --env-file .env -f docker/docker-compose.yml stop postgres redis

Do not use `down -v`; it deletes the persistent PostgreSQL and Redis volumes. The service ports are bound to localhost only.

## Python environment

From the repository root:

    cd backend
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-dev.txt
    Set-Location ..

Production/runtime installations use `python -m pip install -r requirements.txt` instead. Docker runtime images also install only `requirements.txt`.

Start the local API after configuring PostgreSQL and Redis:

    alembic -c backend/alembic.ini upgrade head
    uvicorn app.main:app --app-dir backend --reload --port 8100

Open /docs for interactive OpenAPI documentation. The Celery application object is `app.worker.worker:celery_app`. Start a local worker from the backend directory with `celery -A app.worker.worker:celery_app worker --pool=solo --loglevel=info` on Windows.

## Migration history

Fresh databases are migrated through alembic upgrade head. The current model set contains 13 tables. The revision chain is:

1. 0001_initial_schema: original users, sessions, messages, operations, and artifacts.
2. 0002_analysis_runs: analysis runs and run events.
3. b3ee8c7dbb01_add_model_registry_tables: experiments and model versions.
4. 18cd42a0a3f0_add_dataset_sources_table: dataset sources and analysis plans.
5. f7a4c12d8e90_run_event_order_and_idempotency: stable event pagination and run idempotency changes.
6. c8b1e4a9d632_ai_provider_profiles: encrypted provider profiles and per-Agent assignments.

For a database created by the pre-Alembic application:

1. Back it up and confirm the backup can be restored.
2. Compare the original five tables against 0001_initial_schema, including column types, nullability, indexes, foreign keys, and unique constraints.
3. Only after that verification, run the stamp and upgrade commands from the repository root:

       alembic -c backend/alembic.ini stamp 0001_initial_schema
       alembic -c backend/alembic.ini upgrade head

The upgrade applies the remaining eight tables and later indexes/columns. Never stamp, drop, or reset an unverified database.

## Automated tests and checks

Run these from the backend directory. The tests use mocks and local test databases; they do not make live Ollama or Groq requests.

    $env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
    .\.venv\Scripts\python.exe -m pytest -q
    .\.venv\Scripts\python.exe -m compileall -q app tests scripts
    .\.venv\Scripts\python.exe -m pip check

The live diagnostics in scripts/smoke_test_ollama_pipeline.py and scripts/smoke_test_report_agent.py are separate from pytest. Run them only when a live provider check is intended; the Report Agent script can make Groq requests.

## Runtime data

Do not remove or reset backend/storage, PostgreSQL volumes, user datasets, reports, figures, session caches, or model artifacts as part of routine setup or verification.
