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

The application entry point is `backend/app/main.py`. FastAPI mounts the route aggregator at `/api` (with a `/api/v1` alias mount of the same router). The API processes and the worker processes share PostgreSQL and storage. Redis is split by purpose: broker, result backend, and state (attempt-scoped run leases + rate limiting) on separate logical DBs, authenticated in compose. Alembic owns schema changes; importing the application does not call SQLAlchemy `create_all()` or migrate the database.

Melyron has two first-class modalities with supported workflow parity for the capabilities each modality implements: **tabular** (upload/URL/Kaggle/UCI import, Standard AutoML, targetless clustering/anomaly/dimensionality reduction, Agent orchestration) and **image classification** (ZIP/URL/Kaggle/UCI/sample import, profiling and integrity checks, ResNet18/MobileNetV3/EfficientNet-B0 training, comparison and adaptive search, Grad-CAM/error analysis, ONNX export, prediction). Image regression and Vision Transformers are explicitly outside V1. Both modalities share sessions, runs, events, registry, reports, notebooks, and ownership rules; `sessions.modality` and `model_versions.modality` discriminate them without JSON scans.

Celery work is queue-isolated (P-02): `training` (Standard/targetless/image/benchmark/legacy analysis), `imports` (async dataset imports), `agent` (Pipeline Agent turns), and `light` (maintenance, email outbox, backup, PDF rendering). Compose runs a training worker and a light worker (`imports,agent,light`) with separate concurrency/memory limits, one beat scheduler, and a slim API image without Chromium (`REPORT_RENDER_MODE=worker` dispatches PDF rendering to the light queue). Scaling limits and sizing formulas are in [operations/SCALING.md](operations/SCALING.md).

## Frontend

`frontend/src/app` contains the Next.js App Router pages and layouts. Feature code is organized under `frontend/src/features` (authentication, datasets, Agent workspace, runs, reports, results, models, account, settings, and visualizations); shared components and the typed API client live under `frontend/src/components` and `frontend/src/lib`.

The browser talks directly to the FastAPI origin through `frontend/src/lib/api/client.ts`. The client appends the `/api` prefix, sends short-lived access tokens as bearer credentials, includes cookies for refresh flows, forwards CSRF tokens on modifying requests, and normalizes API and transport errors. See [frontend/README.md](../frontend/README.md).

## FastAPI backend

- `app.api.routes` and `app.schemas` define route handlers and Pydantic request/response contracts. `app.api.deps.CurrentUser` verifies an access token and a live, owner-matched refresh-session record.
- `app.services` contains account, session, provider, inference, registry, run, prediction-history, visualization, execution-planning, and provenance services.
- `app.core` contains data loading and profiling, preprocessing, feature selection, training, report generation, run lifecycle helpers, and the shared deterministic execution path.
- `app.agents.pipeline_agent` implements the Pipeline Agent's prompt, provider call, planning, allowlisted tool schemas, validation, execution, and conversation memory.
- `app.tasks` contains separate Celery tasks for Standard AutoML, explicit targetless runs, image training, dataset imports, feature-selection benchmarks, the Pipeline Agent, maintenance/outbox/backup, PDF rendering, and the retained task-ID analysis flow. Targetless runs currently support five clustering estimators and four anomaly detectors through one feature-only execution service.
- `app.worker.worker:celery_app` is the Celery application. Its registered task modules are `app.tasks.analyze`, `app.tasks.agent_tasks`, `app.tasks.standard_tasks`, `app.tasks.targetless_tasks`, `app.tasks.feature_selection_benchmark_tasks`, `app.tasks.image_tasks`, `app.tasks.dataset_import_tasks`, `app.tasks.maintenance_tasks`, and `app.tasks.report_tasks`, routed to the queues described above with `task_acks_late` redelivery and a one-hour result expiry (run state of record is PostgreSQL).

Advanced Feature Selection recommendations use a dedicated PostgreSQL `feature_selection_recommendations` table. The row binds the owner and dataset session with a composite foreign key and stores only the validated request/configuration, policy explanation, context digest, content fingerprint, lifecycle timestamps, and optional associated training run. Approval recomputes the full dataset fingerprint and the P0 policy/context. Unsupported fingerprints cannot be approved. A caller-supplied idempotency key deduplicates a retry; identical requests without a key remain separate recommendation lifecycles.

## Image classification

Image datasets are sessions with `modality='image'`; detail lives in `dataset_meta["image"]` (class list, counts, fingerprint, split policy). Import paths (ZIP upload, URL, Kaggle, UCI, built-in sample, and the async import-job variants) share the same ZIP-safety, quota, and ownership gates as tabular imports. Training (`run_image_training_task`, training queue) fine-tunes ResNet18, MobileNetV3, or EfficientNet-B0 with bounded epochs/image size/batch, CPU-thread and memory budgets (`IMAGE_TRAIN_*` settings), optional CUDA when present and allowed, checkpoint/resume, and cooperative cancellation. Results include holdout metrics, per-class and error analysis, Grad-CAM explanations, run comparison and Optuna adaptive search (validation macro-F1 objective only), ONNX export with deployment readiness, and Playground prediction with the same manifest/dependency verification as tabular models. The Pipeline Agent can propose image training, but execution requires explicit plan approval exactly like tabular plans. Dataset versions, import jobs, reports, and reproduction notebooks (including direct Colab/Kaggle handoff) apply to image sessions unchanged.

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

The targetless configuration foundation is separate from `ExecutionOptions` and `ExecutionConfiguration`. It requires an explicit `operation_kind: "targetless"`, validates task and estimator metadata against implemented catalog entries, resolves selected features before persistence, and records only server-derived resource ceilings. The feature-only preparation service fits the existing `IntelligentPreprocessor` without a target, optionally applies a separate label-free variance or correlation selector, checks estimated and actual matrix memory, and returns the fitted pipeline with ordered source-row mapping and sample scope. Data loading records source-row positions for loaded samples; preparation retains duplicate observations and never routes through `prepare_xy_for_training`. Optional evaluation labels are excluded from the canonical feature list and every preprocessing input. `POST /api/runs/targetless` stores a canonical targetless snapshot and dispatches a dedicated Celery task. The targetless Core service writes separate format-1 `Artifact` rows for a fitted model and a fitted-dataset result envelope. The model file contains the fitted pipeline, estimator, manifest, and feature schema; the result file contains fitted-row values when the selected contract provides them and always contains source-row mapping. Relational metadata stays bounded and contains task/operation identity, feature schema, output scope, capability semantics, dependency versions, hashes, timestamps, and run ownership through the existing session/run records. The authenticated artifact list projects this metadata without deserialization, and the existing by-ID download route validates owner, run, path containment, manifest compatibility, and file checksum. Phase 4.1-C combined targetless artifacts remain recognized as legacy. These artifacts are not `ModelVersion` records: supervised Registry, Playground, prediction, and comparison continue to use supervised records and filters. A bounded result summary and artifact IDs are persisted on the run; row-level labels, scores, and source-row mappings stay in the result artifact. Targetless snapshots carry a configuration digest and execution identity without changing supervised provenance snapshots. Clustering supports K-Means, MiniBatch K-Means, DBSCAN, Agglomerative Clustering, and Birch, with fitted-row labels and the existing cluster-assignment capability for estimators declaring `predict`. Clustering runs persist cluster summaries and bounded internal metrics; DBSCAN noise is excluded from quality metrics and counted separately. Anomaly detection supports Isolation Forest, Local Outlier Factor, One-Class SVM, and Elliptic Envelope. It retains +1/-1 model labels and raw scores, and normalizes scores so higher values mean more anomalous; scores are not probabilities and are not comparable across estimator families. LOF novelty=False uses `fit_predict` and `negative_outlier_factor_` on the fitted rows and does not expose new-row operations. LOF novelty=True fits without scoring the training rows and exposes `predict`, `decision_function`, and `score_samples` for unseen rows. Per-method direction and threshold metadata are recorded in manifest schema version 2; format-1 manifest readers remain supported. LOF, One-Class SVM, and Elliptic Envelope use estimator-specific row, pairwise, dense-feature, and memory safeguards. No dimensionality-reduction algorithm is included.

Analysis Studio exposes clustering and anomaly detection as explicit targetless operations through the existing catalog and run monitor. Anomaly Results pages fitted-row outputs and exports CSV; the Visualization Lab uses bounded, source-aligned samples. The shared deliverable pipeline registers anomaly reports and Melyron-backed reproduction notebooks. Registry and Run History project safe targetless metadata, while Playground scores new records only when the verified manifest declares compatible operations. Targetless artifacts remain outside supervised prediction history and comparison.

### Optional AI planning

`POST /api/runs/standard/plan` uses the user's Pipeline Agent provider assignment. The provider receives the request plus bounded metadata such as row and column counts, column names and data types, and any saved target/task type. The planner asks for structured output; backend validation rejects unsupported settings and requires user input when a target cannot be determined. A successful response contains a signed, two-hour approval token bound to the owner, session, and canonical configuration digest. The run endpoint validates that receipt before marking the run AI-assisted.

## Pipeline Agent and the shared Core Execution Service

The Agent execution loop lives in `app.agents.pipeline_agent`. It resolves the authenticated owner and owned session/run, resolves the user's assigned provider for each execution attempt, sends the bounded conversation, validates tool names and arguments against the allowlist, then dispatches the approved tool to the executor.

The allowlisted tools are read-only state and dataset inspection, EDA, preprocessing, target selection, model training, plan proposal, pipeline rerun, report generation, operation-log retrieval, and Kaggle loading. Their exact names and boundaries are documented in [AGENT.md](AGENT.md). Tool schemas reject unlisted fields; the executor rechecks session and run ownership before state-changing work.

The Pipeline Agent's training and report adapters call `app.services.core_execution_service`. Standard AutoML calls that same service directly. Explicit Agent clustering and anomaly detection validate targetless configurations and call the existing targetless execution service in the current Agent run context. The supervised Core Execution Service receives a validated configuration, uses the tabular workflow and existing trainer, records operations and artifacts, persists experiments and model versions, and checks cancellation at safe checkpoints. It does not call an LLM.

Advanced Feature Selection approvals are consumed only inside a claimed Advanced Agent run. Immediately before Core training, the executor loads the current session DataFrame once, recomputes the recommendation context from that same in-memory snapshot, and conditionally updates the durable record from `approved` to `consumed` while associating the run ID. Core training receives that snapshot and the configuration read from the record. Duplicate Celery deliveries are already stopped by the run claim; a second run cannot satisfy the conditional one-time transition. Dispatch failures occur before this boundary and leave the recommendation approved. A training attempt that consumes authorization and then fails remains consumed, so recovery requires a new recommendation.

The lifecycle state machine allows `pending → approved`, `pending → rejected`, `pending → expired`, `pending → stale`, and `approved → consumed`, `approved → expired`, or `approved → stale`. Rejected, expired, stale, and consumed states are terminal. Creation accepts an optional `Idempotency-Key`; replays with that key return the original record, while separate requests without a key remain independent.

Training uses the existing leakage-aware workflow: target/task inference is restricted to training data, preprocessing is fitted within training folds, and the final model is evaluated on a separate holdout. Memory and sampling limits are applied by their owning core services.

## Reports, model artifacts, and predictions

`app.services.standard_report_service` adapts the standard report generator in `app.core.report_generator`. It renders a report from facts saved by the analysis workflow and registers the generated artifact. Explicit clustering uses the separate `app.services.targetless_report_service` adapter and a clustering-only report template, then registers the report and a Melyron-backed reproduction notebook as run-associated generic `Artifact` records. The report contains clustering summaries and internal clustering diagnostics only; it does not render target analysis, holdout, confusion matrix, or supervised scores. PDF rendering falls back to registered HTML when the existing Playwright renderer is unavailable. The notebook calls the production data loader, canonical targetless validator, feature-only preprocessor, catalog factory, and clustering evaluation service. It checks the saved dependency versions and source-row mapping hash before exporting fitted-row labels. It requires the Melyron backend environment and matching data/loader settings; it is a reproducible re-fit recipe, not a self-contained model bundle. There is no active separate Report Agent or LangGraph report-generation workflow.

The Model Registry stores experiment/model-version metadata in PostgreSQL and model bundle files under backend storage. New artifact bundles keep format version 1 and the fitted pipeline layout, with an optional independently versioned `model_manifest` sibling. The manifest records catalog identity, task, inference operations/output semantics, probability support, and Python/scikit-learn/numpy/scipy/joblib versions. A compact copy is stored under `ModelVersion.metrics_json.artifact_metadata` so Registry reads need no artifact deserialization or migration. When that persisted manifest exists, inference validates it and checks exact matches for all five recorded versions before calling `joblib.load`; a mismatch returns HTTP 409 with a structured compatibility code and recorded/current versions. Manifest-free format-1 and direct-pipeline artifacts follow an explicitly unverified legacy policy: they remain usable when task/model evidence and the required callable operation can be safely established, but Registry metadata reports dependencies as `unverified`. Known task-scoped catalog aliases preserve existing supervised artifacts without assigning identities to custom estimators. Unknown legacy artifacts that lack enough task evidence are rejected with guidance to restore their metadata or retrain. Registry and Playground exclude malformed, unsupported-format, or dependency-incompatible artifacts from prediction and comparison. Inference verifies that a model version belongs to the current user before loading it and rejects unsupported tasks or operations with a compatibility response. Targetless fitted artifacts and fitted-dataset results use the generic owned `Artifact` table and format-1 joblib files, not `ModelVersion`; the artifact listing and by-ID download contract exposes bounded metadata while the Registry, prediction, Playground, and comparison remain supervised-only. Manifest/dependency checks precede any targetless joblib load; legacy files without manifests are explicitly unverified and cannot be loaded by the targetless loader. Supervised Playground prediction supports new-row `predict`; probability UI follows per-version capability metadata. A separate Cluster Assignment mode operates on verified targetless artifacts and is excluded from supervised prediction history. The Results Visualization Lab retains the existing supervised charts and adds clustering distribution, available metrics/centers, and bounded source-aligned scatter data. Advanced Visualization Lab requests are read-only and return bounded chart data.

PostgreSQL stores user and run records, but uploaded datasets, session caches, generated reports, figures, and model bundles are filesystem artifacts under `backend/storage`. Preserve that directory as user data.

Dimensionality reduction uses the existing targetless result artifact and Manifest V3. Visualization Lab reads the NPY matrix through the existing memory-mapped result loader and selects evenly spaced fitted positions, keeping source IDs at those same positions. The API caps the sample at 2,000 points. Reports use the same selection method with a 500-point cap. The existing loader also checks the stored artifact on each request, so large files can incur read time before sampling.

DR reports and notebooks use the shared report and code generators and are attached to the originating run. A generation failure leaves the fitted result available. The notebook reuses targetless preparation and DR execution, checks schema and source mapping digests, and exports fitted coordinates with source IDs. It requires the original data and matching dependencies. The current SVG chart supports two axes and a single-component strip plot. Source-feature coloring is unavailable because the source dataset may change after fitting.

The Pipeline Agent executes explicitly selected DR operations through the targetless service. Proposed DR configurations use the existing AnalysisPlan approval lifecycle and are compared with the validated configuration at execution time. Results retain the run's model, result, report, and notebook references.

Run History projects bounded DR summaries and associates attachments by run and session. The Registry's DR section pages through the existing history API and resolves fitted models through the session artifact listing. Manifest V3 supplies capability and dependency information. Supervised ModelVersions retain their existing registry and lifecycle.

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

Runs share the persisted `AnalysisRun` and `RunEvent` lifecycle. Standard and targetless work use separate Celery task functions. Each worker claims a queued run, records progress/events in PostgreSQL, and maintains an attempt-specific Redis heartbeat lease while executing. The API exposes status and durable event history; SSE streams the same persisted event sequence and can resume using `Last-Event-ID`.

Cancellation is cooperative: the API records a cancellation request and workers stop at explicit safe checkpoints before and between loading, preprocessing, fitting, and artifact persistence. A running estimator `fit`, `fit_predict`, or preprocessing operation is not guaranteed to be interruptible; a deadline is observed when the operation returns, with Celery time limits as a final worker ceiling on supported pools. Terminal outcomes include success, partial completion, failure, and cancellation; an Agent response may also report an input or approval wait.

`POST /api/runs/{run_id}/retry` is a dispatch retry for a run that is still queued, has no claimed execution attempt, and has no lease; it is capped at three dispatch retries. It cannot reopen started or terminal work. The retained legacy dataset task retries only the classified `DataSourceTimeout` condition, at most twice. Agent and Standard tasks do not automatically replay a started run. Worker recovery checks Celery state and the matching Redis lease before changing an interrupted run. Missing or invalid lease state does not prove that a worker has stopped.

The retained legacy `/api/analysis` task-ID routes share the worker, session, run, and artifact foundations but are separate from the current session/run workflows.

## Ownership and security boundaries

- Every session, run, artifact, model-version, provider profile, and prediction-history operation is checked against its authenticated owner. IDs are not authorization.
- Run ownership is checked together with its parent session. Session deletion and new-run creation use database locking to serialize lifecycle changes.
- Dataset files and artifact paths are resolved beneath approved storage roots. Public API projections omit internal filesystem paths and private credentials.
- The frontend holds access tokens in memory. The backend also supports its access cookie for browser session restoration; refresh and logout use server-tracked refresh sessions and CSRF checks.
- Provider credentials are stored encrypted using the backend-only `PROVIDER_CREDENTIAL_ENCRYPTION_KEY`. Provider profiles return a configured flag, not the stored secret.
- Optional planning sends request text and bounded dataset metadata to the assigned provider. Standard manual execution makes no provider request. Pipeline Agent prompts and tool calls use the configured provider; dataset sample values are excluded from profiling unless explicitly requested through the tool.

## Hardening and resource bounds

Summary of the full-review H/M/L behaviour now in the code; the
settings themselves (defaults and ceilings) live in
`backend/app/config/settings.py` and [SETUP.md](SETUP.md).

- **Deployment posture (`DEPLOYMENT_MODE`)**: `auto` infers local vs
  remote from `ENVIRONMENT` and the public URLs, `remote` forces the
  hardened posture, and `local` forces the local posture only with
  `DEPLOYMENT_LOCAL_ACKNOWLEDGED=true`. Remote posture refuses
  loopback provider endpoints and unsigned legacy artifacts at
  startup.
- **Request-body spool budget**: per-request body ceilings are
  backed by a per-process global budget
  (`MAX_BODY_SPOOL_TOTAL_MB`, `MAX_CONCURRENT_BODY_SPOOLS`) so many
  concurrent unauthenticated bodies cannot fill RAM/disk before
  auth runs; credential-less requests are capped at the small JSON
  ceiling even on upload routes. Excess is rejected, never queued.
- **Rate-limit identity**: limits key on the authenticated identity
  where available, login failures key on the account (email hash,
  so IP rotation does not reset the budget), every authenticated
  mutation has a ceiling (`RATE_LIMIT_MUTATION_PER_MINUTE`), and
  `X-Forwarded-For` is parsed from the right only behind configured
  trusted proxies (`TRUSTED_PROXY_IPS`/`TRUSTED_PROXY_HOPS`).
- **Registration invites**: invite mode enforces a per-code use
  quota (`REGISTRATION_INVITE_MAX_USES`, default 1) counted from
  the audit log by hashed code id; Google sign-up cannot present a
  code, so new Google accounts stay closed in invite mode.
- **Inference caps**: API-process model loading is bounded by
  artifact size (`INFERENCE_MAX_ARTIFACT_MB`), concurrent loads
  (`INFERENCE_MAX_CONCURRENT_LOADS`) and a byte-bounded model cache
  (`INFERENCE_MODEL_CACHE_ENTRIES`/`_MAX_MB`); signature and
  dependency verification still run on every request.
- **Agent token budget**: each Pipeline Agent turn has a token
  budget (`AGENT_TURN_TOKEN_BUDGET`) accounted after every provider
  response (estimated when the provider reports no usage); the turn
  stops before further LLM/tool work once crossed.
- **Backups (format v2)**: scheduled encrypted backups stream the
  archive in sequence-numbered Fernet chunks (peak memory is one
  chunk; truncation/reordering is detected), still read legacy v1
  archives, and never include secrets/keys. See
  [operations/RUNBOOKS.md](operations/RUNBOOKS.md).
- **Calibration metrics**: tabular and image classification report
  the same probability-quality quantities — Brier score, log loss,
  10-bin expected calibration error and macro PR AUC — when the
  fitted model exposes valid probabilities.
- **Dummy baseline**: every supervised comparison includes a dummy
  reference row (majority class / mean). If all real candidates
  fail cross-validation, the dummy is delivered as an explicitly
  labelled fallback instead of failing the run silently.

## Verification and brand

The product brand is **Melyron** ("From Data to Intelligence").
User-visible defaults (app name, API title, email sender/subjects,
Pipeline Agent prompt, account-data download) use the Melyron name;
remaining `automl` strings are the generic AutoML term (for example
Standard AutoML), the repository name `automl-agent`, or legacy
internal identifiers (cookie/storage keys, `image-automl` API routes,
`standard_automl` execution kind, database name) kept for
session/data/API compatibility.

GitHub Actions CI runs six jobs — backend (with PostgreSQL/Redis
services and coverage), frontend, Docker image builds, security
(gitleaks, pip-audit, npm audit), and Playwright E2E against the
isolated e2e Compose stack. The verified green baseline and the
remaining optional gates are recorded in
[operations/CI_MANUAL_CHANGES.md](operations/CI_MANUAL_CHANGES.md).

## PostgreSQL models and Alembic history

The current SQLAlchemy model metadata defines **30 tables**:

| Area | Tables |
| --- | --- |
| Accounts and authentication | `users`, `refresh_sessions`, `google_oauth_states`, `one_time_tokens`, `email_outbox`, `audit_logs` |
| Datasets and activity | `sessions`, `dataset_versions`, `dataset_import_jobs`, `session_recent_usage`, `messages`, `operations`, `artifacts`, `dataset_sources`, `feature_selection_recommendations`, `feature_selection_benchmarks`, `feature_selection_benchmark_candidates`, `feature_selection_benchmark_fold_results` |
| Runs and planning | `analysis_runs`, `run_events`, `analysis_plans` |
| Registry and prediction history | `experiments`, `model_versions`, `prediction_history_operations`, `prediction_history_model_results` |
| Provider profiles | `ai_provider_profiles`, `user_agent_provider_assignments` |
| Notebook handoff | `notebook_provider_connections`, `notebook_handoff_records`, `notebook_oauth_states` |

The on-disk revision history contains 31 linear revisions, from `0001_initial_schema` through `a91d2c4e6f80`. Do not trust this prose for the head during operations: run `alembic -c backend/alembic.ini heads` (DOC-02). The chain at the time of writing:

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
  -> e3f6a8c1d204_feature_selection_recommendation_lifecycle
  -> b7c2e91a4f08_fs_recommendation_reserved_release
  -> c4d8f2a61b93_feature_selection_benchmark
  -> a1b2c3d4e5f6_user_pending_email
  -> f2a9c4d81b07_notebook_handoff
  -> a7c3e91f2b04_image_modality
  -> b8d4f2a91c03_dataset_versioning
  -> c9e5a31b72d4_dataset_import_jobs
  -> d4b6f8a2c913_model_family_identity_and_indexes
  -> e8a1c4f07b52_repair_phase8_ops_security
  -> f9a2c7d41b03_repair_phase9_path_indexes
  -> a7c3e91b4d20_refresh_response_expiry
  -> b7e1c9a04d52_users_email_lower_unique
  -> e5f7a9b2c431_verify_index_definitions_email_casefold
  -> a91d2c4e6f80_user_display_name
~~~

The current head is `a91d2c4e6f80` in the checked-in revision chain. Apply migrations only through Alembic, as the explicit compose `migrate` profile step after a verified backup. For an existing database, take and verify a backup and confirm its recorded revision/schema before applying an upgrade. See [SETUP.md](SETUP.md) for the command and legacy database adoption guidance.
