# Melyron

> **From Data to Intelligence**

Melyron is an **AI-Powered Machine Learning Platform for Automated Tabular Data Analysis.** It helps users prepare datasets, run classification or regression workflows, review model results, manage reusable models, and make predictions.

## Capabilities

- Import tabular datasets from uploads, URLs, Kaggle, and the UCI repository; preview and manage saved datasets.
- Run provider-free Standard AutoML with validated settings, reproducible execution provenance, model evaluation, and standard reports.
- Optionally ask an AI planning assistant to suggest Standard AutoML settings. Review and approve the suggestion before execution.
- Use the Pipeline Agent in Simple or Advanced mode to orchestrate bounded analysis and training tools.
- Track runs, progress events, cancellation, and run history.
- Browse the Model Registry, compare compatible model versions, make single-record or batch CSV predictions, and review prediction history.
- Explore results in the Advanced Visualization Lab, including distributions, relationships, missingness, and holdout evaluation charts.
- Manage accounts, sign-in sessions, and per-user AI provider profiles.

## Architecture

The web client is a Next.js App Router application. FastAPI serves authenticated APIs; PostgreSQL stores account, dataset-session, run, model, and history records; Redis backs Celery task dispatch, task results, and worker leases. Celery workers run Agent, Standard AutoML, and retained legacy analysis tasks. The Pipeline Agent and Standard AutoML share the deterministic Core Execution Service for training and model persistence.

See [Architecture](docs/ARCHITECTURE.md) for the execution flows, data model, and migration history. The endpoint contracts are in the [API reference](docs/API.md).

## Technology

- Frontend: Next.js, React, TypeScript, Tailwind CSS.
- Backend: FastAPI, Pydantic, SQLAlchemy, and Alembic.
- Runtime: PostgreSQL, Redis, and Celery.
- AI orchestration: LiteLLM with user-managed provider profiles for Pipeline Agent turns and optional planning.
- Tabular ML: pandas, NumPy, SciPy, scikit-learn, and Optuna.
- Reports and artifacts: standard report generation, Jinja2, local storage, and generated model/notebook artifacts.

## Screenshots

Screenshots are not included yet. Add current product screenshots here before publication.

## Get started

Read [Local setup](docs/SETUP.md) for requirements, environment configuration, database migrations, API and worker startup, frontend development, tests, and Docker Compose workflows.

The frontend has its own [development guide](frontend/README.md). For Pipeline Agent behavior, see [Agent documentation](docs/AGENT.md).

## API and contributor documentation

- [API reference](docs/API.md) — routes, authentication, inputs, outputs, and errors.
- [Architecture](docs/ARCHITECTURE.md) — runtime components, execution flows, persistence, and migrations.
- [Pipeline Agent](docs/AGENT.md) — modes, tools, provider boundary, and safety checks.
- [Setup](docs/SETUP.md) — environment, commands, migrations, and local checks.
- [Contributing](docs/CONTRIBUTING.md) — development and review expectations.
- [Security policy](SECURITY.md) — private vulnerability reporting and responsible disclosure.

## Testing

Backend tests use pytest. Frontend tests use Node.js's built-in test runner; the frontend package does not define an npm test script.

~~~powershell
# From backend/
python -m pytest -q

# From frontend/
node --test
npm run lint
npm run typecheck
~~~

See [Setup](docs/SETUP.md) for the complete commands and working directories.

## Project scope and status

This repository implements automated analysis for tabular classification and regression, including dataset lifecycle, model registry, inference, run monitoring, and visual analysis. Standard AutoML is deterministic and does not require an AI provider. AI-assisted planning and Pipeline Agent orchestration are optional provider-backed workflows. The root and feature documentation describe the implementation present in this repository, including Execution Provenance and the shared Core Execution Service.
