# Task 08.5.5 — Execution Provenance and Reproducibility Metadata

## Intent

Make new Standard manual, Standard AI-assisted, and Agent runs traceable from the owner-scoped run detail response without storing credentials, raw planning prompts, provider responses, or dataset rows/values. The record is execution traceability metadata; it does not promise that every environment can reproduce bit-identical model results.

## Repository findings

- `AnalysisRun.config_json` is a non-null JSON column and already stores canonical Standard configuration and trusted Agent request metadata. Run lifecycle updates replace only the outer JSON object while preserving sibling keys.
- Agent provider attribution is already stored as a safe list in `_provider_attributions`, and the owner-scoped run status API exposes it.
- `Experiment.config_json` and `ModelVersion` JSON fields already persist parts of the training result; `Experiment.run_id` links results to their run.
- Standard execution resolves `ExecutionConfiguration` before run creation and revalidates it in Core. Agent execution resolves the actual canonical configuration in the Core service, after the Agent has selected the target and task.
- The Task 08.5.4 planning endpoint is stateless today. Its response therefore needs a signed, owner/session/config-bound approval receipt so an approved Standard run can reliably retain its planning operation ID and provider attribution without trusting browser-supplied attribution.
- Existing Alembic revisions include unrelated in-worktree migration additions. JSON storage on the existing run row is sufficient, so this task adds no schema migration.

## Design

### Persisted shape

Store `execution_provenance` inside each new `AnalysisRun.config_json` with schema version, run/session IDs, server-selected origin (`standard_manual`, `standard_ai_assisted`, or `agent`), creation time, optional rerun parent, optional AI planning association/attribution, provider-required status, and an append-only list of effective configuration records. Each effective record has an ID, validation timestamp, the existing canonical `ExecutionConfiguration`, and safe execution-provider attribution when applicable. No raw prompt or provider completion is included.

Standard routes write the effective configuration at run creation. AI-assisted origin is selected only after a signed planning receipt validates for the authenticated user, selected session, and exact canonical configuration digest. Manual Standard cannot provide this receipt. Standard records explicitly say an execution provider was not required.

Agent routes create their provenance envelope from trusted route context. The Core execution service appends the canonical configuration actually validated for each training invocation before training starts. Each record is immutable after insertion; a repeated or changed Agent training call creates a separate record. The experiment stores the associated execution record ID alongside its existing configuration. Agent provider identity remains in the existing safe run attribution list and is also associated with the effective execution record when available.

### Lifecycle and lineage

Run lifecycle transitions and dispatch/execution retries preserve provenance. A retry of the same run retains the same Standard configuration record; Agent training attempts append distinct immutable records only when Core validates a training invocation. A new Agent rerun receives a fresh provenance envelope with `rerun_of` pointing to its parent. Existing Standard behavior does not gain a new rerun path. Historical runs without provenance return `null`; origin is not guessed from untrusted or ambiguous legacy JSON.

### Read and UI

Extend the existing owner-checked `GET /api/runs/{run_id}` response with a strict public provenance schema. Validate and allowlist every nested field before serialization. Enrich the response with linked Experiment IDs from rows already constrained by `Experiment.run_id`; never serialize arbitrary `config_json` directly. Show origin, effective configurations, planning attribution separately from Agent execution provider attribution, execution provider requirement, run/experiment links, and rerun lineage in the existing run monitor details section.

### Privacy and limits

- Never persist credentials, access tokens, source paths, dataset values/rows, planning prompts, or raw provider responses in provenance.
- Reuse `ExecutionConfiguration`, including resolved task, effective candidates, CV, test size, and random seed; do not create another configuration schema.
- Explain this as traceability. Runtime/library versions, hardware, BLAS behavior, and other environment details are not currently captured, so bit-for-bit reproducibility is not promised.
- Keep historical configuration immutable; only append new Agent execution records to the envelope's record list.
- Add no table, migration, new run lifecycle, or changes to ML behavior.

## Alternatives considered

1. Add an `execution_provenance` database table and migration: stronger relational constraints, but it duplicates the run-to-JSON ownership already present and adds schema/migration complexity without a demonstrated query requirement.
2. Store provenance only in Experiment/ModelVersion: it misses failed/cancelled runs and AI planning association before training.
3. Keep provenance in `AnalysisRun.config_json` and expose a validated projection: uses the existing immutable-per-run record boundary, covers failed runs, and avoids migration while linking experiments through existing run IDs. This is selected.

## Tests

Cover all three origins, canonical config correctness, signed planning association and tampering, provider-free Standard attribution, Agent provider attribution, lifecycle immutability, retry/rerun lineage, failed/cancelled/partial states, ownership-scoped reads, and exclusion of prompts, credentials, and dataset values. Run relevant Core, configuration, Standard, Agent, run-management, report, frontend, and type checks.
