# Contributing to Melyron

Thanks for helping improve Melyron. Keep changes focused, grounded in the current source, and consistent across backend schemas, frontend API types, and documentation.

## Repository map

- `backend/app/api` and `backend/app/schemas`: FastAPI routes and request/response contracts.
- `backend/app/agents/pipeline_agent`: in-product Pipeline Agent.
- `backend/app/core` and `backend/app/services`: deterministic ML, persistence, inference, reporting, and orchestration services.
- `backend/app/tasks` and `backend/app/worker`: Celery tasks and worker configuration.
- `backend/app/db` and `backend/alembic`: SQLAlchemy models and append-only migration history.
- `frontend/src/app` and `frontend/src/features`: Next.js pages and product workflows.
- `frontend/tests` and `backend/tests`: frontend Node tests and backend pytest suite.
- `docs/superpowers`: historical design specifications and implementation plans; preserve this material.

## Development setup

Follow [Local Setup](SETUP.md) for environment variables, PostgreSQL/Redis, migrations, API/worker startup, and frontend commands. Review [Architecture](ARCHITECTURE.md), [API](API.md), and [Pipeline Agent](AGENT.md) before changing their areas.

Do not copy secrets into tracked files. Keep database, provider, OAuth, email, and signing credentials in local or managed secret storage. Treat `backend/storage`, database volumes, uploaded data, reports, and model artifacts as user data.

## Tests and quality checks

Add or update focused tests for behavior changes. Run the relevant backend pytest tests and/or frontend Node.js test files, then the applicable Ruff, TypeScript, lint, and build checks. The exact commands are in [Setup](SETUP.md). Do not claim a check passed unless you ran it and confirmed its result.

For API changes, update Pydantic schemas, frontend API types/clients, and endpoint documentation together. Keep authentication, owner checks, error responses, and idempotency behavior aligned across layers.

## Database migrations

Treat migrations as persistent data changes. Add a new Alembic revision; do not rewrite or remove a revision that may have been applied. Review generated operations and data/backfill behavior, include downgrade behavior when it is safe and supported, and test migrations against a disposable database. Back up and verify existing databases before applying migrations. Never stamp, drop, reset, or edit user database rows to bypass migration checks.

## Pull requests and review

- Keep each change scoped and explain its user or maintenance impact.
- Include a concise summary, relevant issue/context, tests and checks run, migration notes, and any operational implications.
- Request review for API, authentication, data lifecycle, model execution, provider handling, or schema changes.
- Address review feedback with source evidence and update tests/docs when contracts change.
- Do not include unrelated refactoring, generated files, credentials, real user data, or local runtime artifacts.

For security reports, use the private process in the root [Security Policy](../SECURITY.md), not a public issue.
