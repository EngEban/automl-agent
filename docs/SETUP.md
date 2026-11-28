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

The backend defaults and `.env.example` use port 3000 for the frontend. If an existing root `.env` has a different `FRONTEND_URL`, set that non-secret URL to `http://localhost:3000`; ensure `CORS_ORIGINS` includes `http://localhost:3000` and `http://127.0.0.1:3000`. The frontend API client uses `NEXT_PUBLIC_API_BASE_URL` from `frontend/.env.local`, which defaults to `http://localhost:8100` for development and is required in production.

User-managed AI provider credentials require a valid `PROVIDER_CREDENTIAL_ENCRYPTION_KEY` in the root `.env`. The application starts without it, but provider credential create/replace operations fail closed. Generate a new key only when no existing provider credentials depend on another key; retain the key securely and never print it in logs or include it in frontend configuration. Check `REPORT_AGENT_ENABLED` before generating reports: when enabled, report generation may make a live request to the configured Report Agent provider.

## Authentication sessions

The backend issues short-lived access JWTs and longer-lived refresh JWTs for persistent browser sessions. Access and refresh tokens are stored in HttpOnly cookies; the JavaScript-readable CSRF cookie is used only for matching `X-CSRF-Token` headers on refresh and logout. No authentication token is stored in localStorage or sessionStorage.

`ACCESS_TOKEN_EXPIRE_MINUTES` defaults to 15 and `REFRESH_TOKEN_EXPIRE_MINUTES` defaults to 10080 (7 days). Existing access-lifetime values are capped at 1440 minutes during migration compatibility; update `.env` explicitly to 15. Refresh sessions are persisted in `refresh_sessions` and require the migration `e2a7c91d4f65_add_refresh_sessions.py`.

Use `POST /api/auth/refresh` with a valid CSRF cookie/header and `X-Refresh-Idempotency-Key` for renewal. Reusing an old refresh token with a different idempotency key revokes the affected server-side session. Logout revokes that session before cookie clearing succeeds.

The browser persists only an in-memory/non-secret refresh idempotency UUID in `sessionStorage` while a refresh result is uncertain. It reuses that UUID across timeout or lost-response retries and removes it after a definitive success or invalid-session response. The UUID never authenticates a user and is bound on the server to the presented refresh JTI hash and CSRF context.

Refresh-response ciphertext uses authenticated Fernet encryption with an HKDF-SHA256-derived key separated from JWT signing through explicit salt and context. Set `REFRESH_RESPONSE_ENCRYPTION_KEY` in production for stable encrypted-response key derivation. The key is not a JWT secret and should be retained across deployments. Rotating it invalidates the ability to decrypt previously stored refresh idempotency responses; active refresh sessions can be reauthenticated normally. Never log or expose this key.

For development, cookies use `SameSite=Lax` and can use non-Secure HTTP on localhost. For cross-origin production deployments, use HTTPS, configure exact frontend origins in `FRONTEND_URL` and `CORS_ORIGINS`, and use credential-enabled CORS. `AUTH_COOKIE_SECURE`, `AUTH_COOKIE_SAMESITE`, and `AUTH_COOKIE_DOMAIN` can be set only when the deployment topology requires overrides.

## Google sign-in

Google sign-in is optional. Create an OAuth client of type **Web application** in Google Cloud, then set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REDIRECT_URI` in the backend environment only. The client secret and Google tokens remain server-side; do not add them to frontend environment variables.

For local development, the example callback is `http://localhost:8100/api/auth/google/callback`; register that exact URI as an authorized redirect URI. For production, set `GOOGLE_REDIRECT_URI=https://<public-api-host>/api/auth/google/callback` and register the same HTTPS URI in Google Cloud. Set `FRONTEND_URL` to the public frontend origin and `NEXT_PUBLIC_API_BASE_URL` to the public API origin. This repository does not provide production domains or Google credentials.

The backend uses a short-lived signed state cookie, a one-time database state digest, PKCE, an OIDC nonce, and server-side ID-token signature and claim verification. All callbacks use `response_mode=form_post`, so authorization codes are not placed in callback URLs or access logs. For plain-HTTP local development, use the configured `localhost` callback; it requires a Secure, cross-site state cookie. Safari does not apply the Secure-cookie localhost exception, so use an HTTPS local callback when testing there. Apply the current Alembic head through the normal deployment process before enabling Google sign-in; the OAuth state table is required to reject callback replays. Automatic account linking is disabled: if a Google email already belongs to an email/password account, sign in with that account. Deactivated accounts cannot authenticate through Google.

Before deploying P0.3 on an existing database, back up the database and apply the migration through the normal approved deployment process:

    cd backend
    # .venv/Scripts/python.exe -m alembic upgrade head

Do not run migration commands against the user's existing database unless the user explicitly performs and approves the deployment step. The migration adds a foreign key to `users`, cascade deletion, JTI hashes, rotation/idempotency fields, and indexes.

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

## P0.6 worker lease rollout and retry behavior

Execution-attempt IDs are stored when a P0.6 worker first claims a queued run. A run that was already `STARTED` before this deployment has no attempt ID or matching heartbeat lease. Its age alone cannot prove that the old worker stopped, so automatic recovery leaves that legacy run unchanged.

Before deploying the lease-aware worker:

1. Pause new run submissions using the deployment's normal traffic controls.
2. Let in-flight runs finish and confirm their terminal run events. Check the Celery queue and worker status, then gracefully drain and stop every old worker process. Do not force-revoke active work as a rollout shortcut.
3. Record any unresolved legacy `STARTED` runs and their task IDs. Deploy the API and worker code together, confirm that no old worker remains, and start the new workers.
4. Resume run submissions after the new workers are healthy.

If a legacy `STARTED` run remains unresolved, compare its Celery result, worker logs, run events, session status, and existing artifacts. Do not fail it because it is old. Keep it unchanged and escalate for an operator-reviewed resolution after confirming that no old worker can still act. Use an application-level lifecycle operation or an approved operational runbook; do not edit run rows directly or delete Redis lease keys to force recovery.

New executions register a fresh attempt ID and Redis lease before the database claim. Each later execution attempt gets a new ID; recovery only treats a lease as expired when its heartbeat is valid and older than the configured lease interval. Missing or malformed lease data remains unknown and does not authorize recovery.

The legacy dataset task performs at most two Celery retries for the explicitly classified `DataSourceTimeout` condition. Other failures are not retried automatically. The Agent task does not automatically replay a started request because its tool side effects are not generally idempotent. `POST /api/runs/{run_id}/retry` is limited to a still-queued run with no claimed execution attempt and a missing Redis lease; it redispatches the same `AnalysisRun` and is capped at three dispatch retries. Started or terminal runs cannot be reopened through this entry point.

On the local Windows Proactor event loop, FastAPI `TestClient` can stall while AnyIO starts its asyncio portal: the captured stack remains in `asyncio.windows_events` creating the self-pipe through `socketpair`/`accept`. The API `TestClient` error-envelope checks are deferred to Docker/Linux verification; provider error-detail behavior is covered locally by direct unit tests that do not start the portal.

The following P0.6 checks remain deferred until Docker verification and have not been confirmed successful:

- Real Redis Lua integration tests.
- Windows-stalled Pipeline cancellation tests.
- Windows-stalled SSE replay tests.

## Automated tests and checks

Run these from the backend directory. The tests use mocks and local test databases; they do not make live Ollama or Groq requests.

    $env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
    .\.venv\Scripts\python.exe -m pytest -q
    .\.venv\Scripts\python.exe -m compileall -q app tests scripts
    .\.venv\Scripts\python.exe -m pip check

The live diagnostics in scripts/smoke_test_ollama_pipeline.py and scripts/smoke_test_report_agent.py are separate from pytest. Run them only when a live provider check is intended; the Report Agent script can make Groq requests.

## Runtime data

Do not remove or reset backend/storage, PostgreSQL volumes, user datasets, reports, figures, session caches, or model artifacts as part of routine setup or verification.
