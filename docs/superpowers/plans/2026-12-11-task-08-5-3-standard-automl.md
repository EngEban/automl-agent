# Task 08.5.3 Standard AutoML Implementation Plan

> **For agentic workers:** Execute this plan inline in the current session. Check off each task as it is completed.

**Goal:** Add a complete provider-free Standard AutoML path through the existing Analysis Studio and AnalysisRun lifecycle.

**Architecture:** Resolve request options into the canonical `ExecutionConfiguration` at a new Standard run endpoint, persist the validated config in existing run JSON, and dispatch a dedicated Celery worker that calls the shared Core execution and report services. Reuse the current run lease, events, cancellation, status monitor, and result links.

**Tech Stack:** FastAPI, SQLAlchemy, Celery, Pydantic, pandas, existing Core services, React/TypeScript, pytest, Node test runner.

**Spec:** [Task 08.5.3 design](../specs/2026-12-11-task-08-5-3-standard-automl.md)

## Global constraints

- Preserve all existing worktree changes and deleted files.
- Do not stage, commit, reset, clean, checkout, or stash.
- Do not add a competing lifecycle or unnecessary migrations.
- Do not use Agent orchestration/provider runtime for Standard runs.
- Do not implement Tasks 08.5.4 or 08.5.5.
- Do not alter unrelated routes/workers, Docker infrastructure, or Desktop architecture.

## Task 1: Add the Standard run endpoint

**Files:** `backend/app/api/routes/runs.py`, focused backend tests.

- [x] Add a strict request model for session ID and current `ExecutionOptions`.
- [x] Reuse user/session locking, archive guard, queued reconciliation, idempotency, active-run conflict, AnalysisRun creation, and run lifecycle events.
- [x] Resolve the dataset-aware canonical config before creating the run; return clear validation errors and preserve `needs_input` for target ambiguity.
- [x] Persist the canonical config with a Standard discriminator and dispatch the new task.
- [x] Test successful run creation, invalid/ambiguous targets, ownership/archive restrictions, active-run/idempotency semantics, and provider-free route behavior.

## Task 2: Implement Standard worker on the shared lifecycle

**Files:** new `backend/app/tasks/standard_tasks.py`, `backend/app/worker/worker.py`, `backend/app/api/routes/runs.py`, focused worker tests.

- [x] Register a dedicated task and verify persisted run/session/owner context before mutation.
- [x] Reuse lease acquisition, `claim_run`, run events, cancellation, and session status transitions.
- [x] Execute only through `execute_training_configuration`; cover duplicate delivery, cancellation, and training failure.
- [x] Generate deterministic EDA inputs and register the standard report; represent report-only failure as partial completion.
- [x] Test successful Experiment/ModelVersion/metrics/model artifact/report persistence and dispatch retry.

## Task 3: Add the Analysis Studio Standard flow

**Files:** `frontend/src/features/agent-workspace/agent-api.ts`, `analysis-studio-settings.tsx`, `agent-workspace-page.tsx`, focused frontend tests.

- [x] Add an API helper for `POST /runs/standard` using existing execution option types and idempotency headers.
- [x] Add a separate Standard AutoML action using current dataset and configuration controls.
- [x] Reuse existing run monitor, cancel behavior, active-run guards, and results navigation.
- [x] Preserve existing Agent submission/conversation behavior.
- [x] Test the request payload and that the accepted run is passed to the monitor.

## Task 4: Verify and review

- [x] Run focused Standard backend route/worker tests.
- [x] Run existing canonical config and Core Execution Service tests, plus relevant run lifecycle/Agent regression tests.
- [x] Run focused Analysis Studio/API/run-monitor frontend tests and TypeScript checks if available.
- [x] Run `git diff --check` and inspect changed files to ensure no unrelated work was overwritten.
- [x] Report exact commands and results, provider-free evidence, and any remaining limitations.
