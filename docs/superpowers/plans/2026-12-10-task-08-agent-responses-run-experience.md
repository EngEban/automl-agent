# Task 08 — Agent Responses & Run Experience

## Spec
User brief: Task 08 — Agent Responses & Run Experience, supplied in the attachment `نص ملصق.txt` on 2026-12-10. The brief is authoritative. Preserve the existing Run lifecycle and Task07/Dataset Lifecycle work; do not start Task09.

## Global constraints
- Preserve all pre-existing workspace edits/deletions. Do not stage, commit, reset, clean, checkout, or stash.
- Keep internal tool calls, tool results, raw event payloads, exception details, secrets, and filesystem paths out of public API/UI; retain internal DB logs.
- Base response achievements and result links only on persisted backend outcomes. Keep training and artifact outcomes independent.
- Preserve owner checks, event sequence and lifecycle protections. Reruns create new immutable AnalysisRun records and use the current provider assignment.
- Automated verification uses deterministic fixtures/mocks; no live provider key, Ruff, Docker, or final Docker work.
- Task07 browser/manual verification remains deferred in the final QA checklist.

## Task 1 — Persisted response contract
**Files:** add `backend/app/schemas/agent_response.py`, `backend/app/services/agent_response.py`, additive Alembic migration after `c9d0e1f2a3b4_dataset_lifecycle.py`; modify `backend/app/db/models.py`; add focused response tests.
**Interface:** `AgentUserResponse` validates outcome, summary, achievements, result links, limitations, next action. `build_agent_user_response(...)` accepts a run status, completed tool outcomes, IDs, and optional safe failure category; it returns only confirmed facts and fixed same-origin result links. `sanitize_agent_text(text)` removes paths, secret-like values, stack traces, and internal tool identifiers.
**RED/GREEN:** test success-only achievements/links, independent report failure, failed/partial/cancelled/waiting outcomes, schema validation, and sanitization before implementation. Persist nullable JSON on `AnalysisRun` without altering existing rows.

## Task 2 — Safe API and worker outcomes
**Files:** modify Pipeline Agent, Agent task, chat/run schemas and routes, and focused backend tests.
**Interface:** worker persists `AnalysisRun.user_response_json`; public run reads return the validated response and safe summary. Message reads include only user/final assistant content and omit tool-call/result fields. One public event mapper is shared by history and SSE; it retains lifecycle types, maps internal event types/stages to allowlisted labels, fixed messages, and safe booleans while internal DB rows remain unchanged.
**RED/GREEN:** cover no success claim after failure/incomplete, provider failure without raw details, artifact partial completion, tool/event isolation, safe user messages, SSE/history consistency, and unmodified internal event storage.

## Task 3 — Rerun and history metadata
**Files:** modify `/api/runs` route, run-history service/schema, run API tests.
**Interface:** `POST /runs/{run_id}/rerun` requires an idempotency key and an owner-owned terminal succeeded/partial/failed run with a valid saved Agent request. It validates and copies only message/mode/options/report mode, checks archived/active session and current account, creates a new run with `_rerun_of`, emits normal creation events, enqueues the existing worker, and returns the new run ID. Repeated keys return the same rerun; key reuse for a different source run conflicts. History returns start/finish timestamps, safe current stage/error summary, provider attribution, and server-derived rerun eligibility.
**RED/GREEN:** verify original run and provider snapshot stay unchanged, new run does not copy execution/provider metadata, current provider attribution is resolved by the worker, ownership/eligibility/archive/active-run checks, and idempotency.

## Task 4 — Run monitor and history UX
**Files:** modify run/history frontend API, API types, state helpers, monitor/history components, and frontend tests.
**Interface:** Run Monitor renders the structured response, safe errors, real timestamps/duration/provider snapshot and only backend-confirmed result links. It keeps cancellation and sequence reconciliation. Run History offers rerun only when server eligibility is true and opens the newly created run in Agent Workspace; request failures are shown as safe actionable feedback. History displays available start/finish and duration data.
**RED/GREEN:** cover lifecycle labels, real stage/progress behavior, duration with absent timestamps, result-link eligibility, rerun eligibility/navigation, and network/duplicate rerun states. Run targeted backend tests, frontend tests, TypeScript typecheck, and `git diff --check` at completion.

## Review focus
1. Report artifact failure after successful training does not downgrade training facts or claim a report link.
2. Public run/message/event APIs never serialize stored tool arguments/results, raw steps, paths, tokens, provider errors, or stack traces.
3. Rerun idempotency, ownership, archived sessions, active runs, and provider snapshot separation remain correct.
4. Delayed/missing SSE events do not regress the persisted run snapshot or invent stage/progress.
5. Legacy/invalid saved configurations are not silently rewritten.
