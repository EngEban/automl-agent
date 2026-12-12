# Task 08.5.4 — Optional AI-Assisted AutoML Planning

## Goal

Let a user describe an analysis in natural language, review a provider-generated suggestion that has been validated against an owned active Dataset Session, and explicitly approve it for the existing provider-free Standard AutoML run path.

## Existing integration points

- `resolve_assigned_provider` and `complete_sync` in `provider_runtime.py` resolve the signed-in owner's configured Pipeline Agent provider and support structured JSON Schema completion.
- `ExecutionOptions` and `ExecutionConfiguration` define the closed supported option set. `validate_execution_configuration` resolves options against the actual dataset and returns either a canonical configuration or `ExecutionNeedsInput`.
- `POST /api/runs/standard` already verifies user/session ownership and archive state, resolves canonical options, persists the existing `AnalysisRun`, emits lifecycle events, and dispatches the provider-free Standard worker.
- Analysis Studio already owns dataset context, Standard submission, and the shared run monitor. The Agent conversation remains a separate workflow.

## Design

### Planning API and service

Add `POST /api/runs/standard/plan` with an owned `session_id` and a bounded natural-language request. Reuse the existing Pipeline Agent provider assignment and invocation runtime with a strict JSON Schema response format and no tools. A dedicated planning service will parse the response into `ExecutionOptions`, then call the existing dataset-aware validator and return both the AI's suggested options/explanations and the backend-validated canonical `ExecutionConfiguration`.

The provider receives only the user-authored request plus bounded dataset metadata: row count, column names and dtypes, and saved target/task metadata. No row values, samples, paths, notes, credentials, or full dataset content are sent. The real in-memory frame remains local for canonical validation.

Planning does not create messages, runs, events, operations, experiments, or artifacts and never dispatches a worker or calls an Agent tool. Missing provider/configuration and provider failures return safe service errors; malformed structured output returns a gateway error; invalid settings and ambiguous targets return actionable validation errors. No plan is persisted.

### Explicit approval and execution

Extend the existing Standard request with an optional canonical configuration, mutually exclusive with manual options. The Standard endpoint checks that the configuration belongs to the selected session and uses standard report mode, reloads the actual dataset, and re-runs `validate_execution_configuration` before creating the same `AnalysisRun`. This keeps the browser payload untrusted and makes backend validation authoritative. Manual options continue using their current request path.

### Analysis Studio

Add a planning text area and “Generate AI plan” action. Show the AI summary and per-setting explanations separately from the backend-validated target, task, preprocessing, feature selection, candidate models, validation, and tuning settings. A distinct “Approve plan and start Standard AutoML” button submits the validated canonical config to `/runs/standard` and then uses the current run monitor. Editing the planning request or changing sessions clears the prior plan. Manual Standard and Agent actions remain independent and unchanged.

## Security and validation

- Apply the existing active-user and active-session ownership/archive guard before reading the saved dataset.
- Never expose provider credentials or raw provider errors.
- Use strict output parsing and existing `ExecutionOptions` validation; never accept unknown configuration fields.
- Enforce session ID and standard report mode again on approval, then recompute the canonical configuration from the actual dataset.
- Keep Standard AutoML usable when provider assignment is missing or broken; planning availability must not gate manual Standard execution.
- Add no tables, migrations, provenance writes, alternate run lifecycle, execution engine, or tool calls.

## Tests

Backend tests cover valid structured planning, bounded metadata-only provider messages, malformed/incomplete output, invalid and ambiguous proposals, provider unavailable/failure, ownership/archive rejection, absence of run/dispatch side effects, revalidated canonical approval, and manual provider-free Standard execution. Frontend tests cover plan request without run submission, explicit canonical approval through the Standard helper/monitor, and unchanged manual submission. Run focused planning, Standard, canonical configuration, Core service, Agent lifecycle, frontend workflow, typecheck, and diff checks.

## Out of scope

Execution provenance persistence (08.5.5), automatic approval, training from the planning endpoint, a second execution lifecycle, unrelated Agent or legacy workflow changes, migrations, infrastructure changes, and visual redesign.
