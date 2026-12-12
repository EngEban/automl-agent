# Task 08.5.3 — Standard AutoML Execution Path

## Goal

Let a user train and evaluate models from an existing owned Dataset Session through the existing Analysis Studio, without resolving or invoking an AI provider.

## Existing integration points

- `POST /api/chat/{session_id}` creates an `AnalysisRun`, serializes creation against archive/delete, checks idempotency and active runs, emits creation/queue events, and dispatches a Celery task.
- `AnalysisRun.config_json` stores JSON and already has the owner-scoped idempotency constraint; no schema migration is needed.
- `POST /api/runs/{run_id}/cancel`, status, history, SSE, dispatch retry, `claim_run`, `RunExecutionLease`, lifecycle event helpers, and session status synchronization provide the shared run lifecycle.
- `validate_execution_configuration` resolves `ExecutionOptions` against an in-memory DataFrame. `execute_training_configuration` revalidates, trains, and persists Experiment, ModelVersion, model files, metrics, charts, and report-training state. `generate_and_register_report` registers the deterministic standard report as an Artifact.
- Analysis Studio already owns target, task, model, CV, tuning, feature-selection, and preprocessing controls; `useRunMonitor` already monitors, cancels, and links run results.

## Design

### Start request

Add `POST /api/runs/standard` accepting `session_id` and the existing `ExecutionOptions` fields. Resolve the supplied options and the session's stored target against the owned active session's dataset before creating a run. Return an actionable validation error or an explicit `needs_input` response when the target is missing or ambiguous; do not create a competing run for invalid input. Force report mode to `standard`.

Reuse `lock_active_user`, the chat route's active-session row-lock guard, queued-orphan reconciliation, the existing idempotency key behavior, active-run conflict response, `crud.create_run`, and the same `run.created` / `run.queued` event pattern. Store the canonical validated config under an explicit `execution_kind: standard_automl` discriminator and dispatch a new task with the persisted run ID. Do not call provider assignment or provider runtime APIs.

### Worker

Register a `run_standard_automl_task` in the existing Celery app. It will verify the run/session/owner tuple, return safely for duplicate or terminal deliveries, acquire the standard execution lease, call `claim_run`, and use existing events/session status handling. It will parse the persisted canonical config and call only `execute_training_configuration` from Core.

After training, generate deterministic EDA/report inputs using the existing `TabularWorkflow`, dataset description, operations, and Core-saved training state, then call `generate_and_register_report` in `standard` mode. Report failure after successful training records a truthful `partially_completed` run and keeps model/results available. Training errors record failure through the common lifecycle; cancellation honors the shared cancellation signal and terminal status rules. The worker will not import or call Pipeline Agent, provider runtime, or LLM tool-calling code.

Add a Standard discriminator branch to the existing queued dispatch retry endpoint. Keep cancellation, status, history, SSE, and result persistence on current routes/services.

### Frontend

Add a distinct **Start Standard AutoML** action beside the existing Agent analysis action in Analysis Studio. It submits the same validated controls and selected session to the Standard endpoint, then calls the existing `useRunMonitor.startRun`. Reuse dataset selection, archived-session gating, active-run blocking, live events, cancellation, response links, and Results navigation. The Agent action and conversation remain available and retain existing semantics. The Standard action is not conditioned on provider assignment state.

### Validation and security

- Lock and verify authenticated user and active session ownership before reading the dataset.
- Reject archived sessions and requests while another run is active; honor idempotency keys as the existing route does.
- Validate source options with the closed `ExecutionOptions` schema and resolve against the actual dataset before queuing. Reject invalid targets, task/model/metric combinations, and training options with clear HTTP validation details.
- Revalidate the stored canonical configuration in Core at execution time.
- Never resolve, require, attribute, or invoke an AI provider for Standard runs.

## Tests

Backend focused tests cover route validation/ownership/archive/idempotency/conflicts, no provider calls, worker Core integration, duplicate delivery, cancellation, training failure, partial report failure, successful model/experiment/artifact/report persistence, and dispatch retry. Frontend tests cover Standard endpoint payload and delegation to the existing run monitor while preserving Agent submission. Run these alongside canonical configuration/Core tests and the existing focused Agent/run lifecycle regressions.

## Out of scope

AI-assisted planning, execution provenance persistence, new run lifecycle/tables, unrelated Agent/legacy changes, migrations, Docker changes, and Desktop conversion.
