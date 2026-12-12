# Melyron Architecture

This document describes the current repository implementation. The API reference is in [API.md](API.md); local commands are in [SETUP.md](SETUP.md).

## Runtime overview

~~~mermaid
flowchart LR
  Browser -->|UI| Next["Next.js App Router"]
  Browser -->|/api requests| API["FastAPI"]
  Next --> Browser
  API --> PG[("PostgreSQL")]
  API --> Redis[("Redis")]
  API -->|Celery dispatch| Redis
  Redis --> Worker["Celery workers"]
  Worker --> PG
  Worker --> Core["Core Execution Service"]
  Core --> Files["backend/storage"]
  API --> Files
  Planner["Optional AI planning"] --> Provider["Assigned provider"]
  Agent["Pipeline Agent"] --> Provider
  Planner --> Core
  Agent --> Core
~~~

The application entry point is `backend/app/main.py`. FastAPI mounts the route aggregator at `/api`. The API process and the worker process share PostgreSQL and storage. Redis is both the Celery broker/result backend and the store for attempt-scoped run execution leases. Alembic owns schema changes; importing the application does not call SQLAlchemy `create_all()` or migrate the database.

## Frontend

`frontend/src/app` contains the Next.js App Router pages and layouts. Feature code is organized under `frontend/src/features` (authentication, datasets, Agent workspace, runs, reports, results, models, account, settings, and visualizations); shared components and the typed API client live under `frontend/src/components` and `frontend/src/lib`.

The browser talks directly to the FastAPI origin through `frontend/src/lib/api/client.ts`. The client appends the `/api` prefix, sends short-lived access tokens as bearer credentials, includes cookies for refresh flows, forwards CSRF tokens on modifying requests, and normalizes API and transport errors. See [frontend/README.md](../frontend/README.md).

## FastAPI backend

- `app.api.routes` and `app.schemas` define route handlers and Pydantic request/response contracts. `app.api.deps.CurrentUser` verifies an access token and a live, owner-matched refresh-session record.
- `app.services` contains account, session, provider, inference, registry, run, prediction-history, visualization, execution-planning, and provenance services.
- `app.core` contains data loading and profiling, preprocessing, feature selection, training, report generation, run lifecycle helpers, and the shared deterministic execution path.
- `app.agents.pipeline_agent` implements the Pipeline Agent's prompt, provider call, planning, allowlisted tool schemas, validation, execution, and conversation memory.
- `app.tasks` contains the Celery tasks for Standard AutoML, the Pipeline Agent, and the retained task-ID analysis flow.
- `app.worker.worker:celery_app` is the Celery application. Its registered task modules are `app.tasks.analyze`, `app.tasks.agent_tasks`, and `app.tasks.standard_tasks`.

## Planning, orchestration, and ML execution

These are separate stages with different provider requirements.

| Stage | What it does | Provider requirement |
| --- | --- | --- |
| AI-assisted planning | Reads bounded dataset metadata and a user request, proposes settings, validates them against the dataset, and returns a signed approval receipt. It does not create or dispatch a run. | Optional workflow, but a Pipeline Agent provider assignment is required to request a plan. |
| Pipeline Agent orchestration | Uses a configured Pipeline Agent provider to decide which bounded tools to call, in what order, and with which validated arguments. | Required for Agent runs. |
| Deterministic ML execution | Loads and validates data, resolves the canonical configuration, runs preprocessing/training/evaluation, persists models, and invokes standard report generation. | No AI provider is required. |

### Standard AutoML

`POST /api/runs/standard` accepts direct options or a validated configuration with the corresponding planning approval token. The backend resolves target and task type, validates model and preprocessing settings, and builds the canonical `ExecutionConfiguration` before creating an `AnalysisRun`. The Standard task invokes `app.services.core_execution_service` directly and does not resolve or call a provider during execution.

Manual runs are recorded with provenance origin `standard_manual`. Runs submitted with a verified AI planning receipt use `standard_ai_assisted`. Both set `execution_provider_required` to false; the planning provider is separately attributed in the provenance record.

### Optional AI planning

`POST /api/runs/standard/plan` uses the user's Pipeline Agent provider assignment. The provider receives the request plus bounded metadata such as row and column counts, column names and data types, and any saved target/task type. The planner asks for structured output; backend validation rejects unsupported settings and requires user input when a target cannot be determined. A successful response contains a signed, two-hour approval token bound to the owner, session, and canonical configuration digest. The run endpoint validates that receipt before marking the run AI-assisted.

## Pipeline Agent and the shared Core Execution Service

The Agent execution loop lives in `app.agents.pipeline_agent`. It resolves the authenticated owner and owned session/run, resolves the user's assigned provider for each execution attempt, sends the bounded conversation, validates tool names and arguments against the allowlist, then dispatches the approved tool to the executor.

The allowlisted tools are read-only state and dataset inspection, EDA, preprocessing, target selection, model training, plan proposal, pipeline rerun, report generation, operation-log retrieval, and Kaggle loading. Their exact names and boundaries are documented in [AGENT.md](AGENT.md). Tool schemas reject unlisted fields; the executor rechecks session and run ownership before state-changing work.

The Pipeline Agent's training and report adapters call `app.services.core_execution_service`. Standard AutoML calls that same service directly. The Core Execution Service receives a validated configuration, uses the tabular workflow and existing trainer, records operations and artifacts, persists experiments and model versions, and checks cancellation at safe checkpoints. It does not call an LLM.

Training uses the existing leakage-aware workflow: target/task inference is restricted to training data, preprocessing is fitted within training folds, and the final model is evaluated on a separate holdout. Memory and sampling limits are applied by their owning core services.

## Reports, model artifacts, and predictions

`app.services.standard_report_service` adapts the standard report generator in `app.core.report_generator`. It renders a report from facts saved by the analysis workflow and registers the generated artifact. There is no active separate Report Agent or LangGraph report-generation workflow. A report is a downstream service result of Standard AutoML or the Pipeline Agent, not an independent worker architecture.

The Model Registry stores experiment/model-version metadata in PostgreSQL and model bundle files under backend storage. Inference verifies that a model version belongs to the current user before loading it. The Model Playground supports one-record prediction, compatible-version comparison, bounded batch CSV prediction, and prediction history; Advanced Visualization Lab requests are read-only and return bounded chart data.

PostgreSQL stores user and run records, but uploaded datasets, session caches, generated reports, figures, and model bundles are filesystem artifacts under `backend/storage`. Preserve that directory as user data.

## Run lifecycle, dispatch, cancellation, and recovery

~~~mermaid
sequenceDiagram
  participant UI as Next.js client
  participant API as FastAPI
  participant DB as PostgreSQL
  participant Q as Redis/Celery
  participant W as Worker
  UI->>API: Create Agent or Standard run
  API->>DB: Save AnalysisRun and initial events
  API->>Q: Dispatch task with run ID
  API-->>UI: 202 accepted + run/status URL
  Q->>W: Deliver task
  W->>Q: Acquire attempt lease and heartbeat
  W->>DB: Claim run and persist progress events
  W->>DB: Save terminal status and event
  UI->>API: Read event history or connect to SSE
  API->>DB: Page durable events
  API-->>UI: Ordered events / replay
~~~

Runs share the persisted `AnalysisRun` and `RunEvent` lifecycle. A worker claims a queued run, records progress/events in PostgreSQL, and maintains an attempt-specific Redis heartbeat lease while executing. The API exposes status and durable event history; SSE streams the same persisted event sequence and can resume using `Last-Event-ID`.

Cancellation is cooperative: the API records a cancellation request and workers stop at explicit safe checkpoints. It does not force-kill a running ML operation. Terminal outcomes include success, partial completion, failure, and cancellation; an Agent response may also report an input or approval wait.

`POST /api/runs/{run_id}/retry` is a dispatch retry for a run that is still queued, has no claimed execution attempt, and has no lease; it is capped at three dispatch retries. It cannot reopen started or terminal work. The retained legacy dataset task retries only the classified `DataSourceTimeout` condition, at most twice. Agent and Standard tasks do not automatically replay a started run. Worker recovery checks Celery state and the matching Redis lease before changing an interrupted run. Missing or invalid lease state does not prove that a worker has stopped.

The retained legacy `/api/analysis` task-ID routes share the worker, session, run, and artifact foundations but are separate from the current session/run workflows.

## Ownership and security boundaries

- Every session, run, artifact, model-version, provider profile, and prediction-history operation is checked against its authenticated owner. IDs are not authorization.
- Run ownership is checked together with its parent session. Session deletion and new-run creation use database locking to serialize lifecycle changes.
- Dataset files and artifact paths are resolved beneath approved storage roots. Public API projections omit internal filesystem paths and private credentials.
- The frontend holds access tokens in memory. The backend also supports its access cookie for browser session restoration; refresh and logout use server-tracked refresh sessions and CSRF checks.
- Provider credentials are stored encrypted using the backend-only `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`. Provider profiles return a configured flag, not the stored secret.
- Optional planning sends request text and bounded dataset metadata to the assigned provider. Standard manual execution makes no provider request. Pipeline Agent prompts and tool calls use the configured provider; dataset sample values are excluded from profiling unless explicitly requested through the tool.

## PostgreSQL models and Alembic history

The current SQLAlchemy model metadata defines **18 tables**:

| Area | Tables |
| --- | --- |
| Accounts and authentication | `users`, `refresh_sessions`, `google_oauth_states` |
| Datasets and activity | `sessions`, `session_recent_usage`, `messages`, `operations`, `artifacts`, `dataset_sources` |
| Runs and planning | `analysis_runs`, `run_events`, `analysis_plans` |
| Registry and prediction history | `experiments`, `model_versions`, `prediction_history_operations`, `prediction_history_model_results` |
| Provider profiles | `ai_provider_profiles`, `user_agent_provider_assignments` |

The on-disk revision history contains 16 linear revisions, from `0001_initial_schema` through `d7e0f1a2b3c4`:

~~~text
0001_initial_schema
  -> 0002_analysis_runs
  -> b3ee8c7dbb01_add_model_registry_tables
  -> 18cd42a0a3f0_add_dataset_sources_table
  -> f7a4c12d8e90_run_event_order_and_idempotency
  -> c8b1e4a9d632_ai_provider_profiles
  -> 2faf244c409a_add_index_on_analysis_runs_task_id
  -> d91f6b2a4c80_integrity_indexes_and_event_sequence
  -> e2a7c91d4f65_add_refresh_sessions
  -> 7c4b2a9d1e63_session_upload_idempotency
  -> a91c6e4f2d70_add_account_deactivation
  -> f1c8a7d3e902_google_oauth_state
  -> a4e51c9d2b70_prediction_history
  -> b6c7d8e9f012_session_recent_usage
  -> c9d0e1f2a3b4_dataset_lifecycle
  -> d7e0f1a2b3c4_agent_user_response
~~~

The current head is `d7e0f1a2b3c4` in the checked-in revision chain. Apply migrations only through Alembic. For an existing database, take and verify a backup and confirm its recorded revision/schema before applying an upgrade. See [SETUP.md](SETUP.md) for the command and legacy database adoption guidance.
