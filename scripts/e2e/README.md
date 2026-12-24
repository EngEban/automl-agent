# Isolated E2E environment

This stack is separate from `docker/docker-compose.yml`. It uses a dedicated internal Docker network, PostgreSQL database and named volume, Redis instance, host ports, and a temporary host artifact directory. PostgreSQL and Redis are published only on loopback. The Docker network has no external route, so provider requests cannot reach a public API.

The API, Celery worker, and migration command use the same explicit E2E `DATABASE_URL`; the API and worker also use the same authenticated Redis broker/result backend and the same mounted artifact directory. Before starting Alembic, FastAPI, or Celery, `backend/scripts/e2e_guard.py` rejects any environment that does not target the exact E2E database, Redis service, and artifact paths. The migration service uses the backend image so Alembic's existing model imports and runtime dependencies are present.

## Start, smoke, stop

From the repository root in PowerShell:

```powershell
.\scripts\e2e\start.ps1
.\scripts\e2e\smoke.ps1
.\scripts\e2e\stop.ps1
```

`start.ps1` creates random local-only database, Redis, signing, and provider-encryption values in `%TEMP%\melyron-e2e\compose.env`. It never reads the repository's `.env` or changes development Compose settings. `smoke.ps1` checks PostgreSQL and Alembic, Redis, the FastAPI health endpoint, the live Celery worker, the mock-provider health endpoint, and browser-to-API CORS through Chromium.

`stop.ps1` stops containers and removes the E2E network. It preserves the isolated PostgreSQL volume, generated temporary environment, and test artifacts. This allows restarts without invalidating the database password. Those files live under `%TEMP%\melyron-e2e` and can be removed after the E2E data is no longer needed.

## Host prerequisites

- Docker Desktop using Linux containers with Docker Compose v2.
- Node.js 24 or later and npm 11.12.1.
- Run `npm ci` in `frontend/`, then `npx playwright install chromium` there once per Playwright version.

The infrastructure smoke is available as `npm run e2e:smoke`; future browser scenarios can use `npm run e2e`.

## Local mock provider

The mock provider is served at `http://127.0.0.1:18080/v1` from inside the shared API/worker loopback namespace. For future provider-dependent E2E tests, configure the user's local `vLLM` provider profile to use this endpoint and model identifier `melyron-e2e-mock`; no credential is required. The response is deterministic and all E2E container egress is blocked by the internal Docker network.

For planning, include `MELYRON_E2E_TARGET=<dataset-column>` and optionally `MELYRON_E2E_TASK=classification` or `regression` in the planning request. For Agent tool selection, include `MELYRON_E2E_TOOL=<tool-name>` in the message. Tool arguments use stable fixture values, and after a tool result the mock returns a deterministic completion. These markers are only for tests and are not production provider behavior.

This infrastructure smoke does not create users, datasets, runs, or Standard AutoML browser scenarios.
