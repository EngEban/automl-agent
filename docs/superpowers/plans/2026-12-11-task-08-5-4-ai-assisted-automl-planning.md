# Task 08.5.4 AI-Assisted AutoML Planning Implementation Plan

> Execute inline in the existing worktree and preserve all prior user modifications.

**Goal:** Add optional, side-effect-free AI planning and explicit approval through the existing provider-free Standard AutoML lifecycle.

**Architecture:** Resolve the existing Pipeline Agent assignment for one structured, tool-free provider completion. Keep the full dataset local and pass only bounded metadata to the provider. Parse suggestions as existing `ExecutionOptions`, validate with the existing dataset-aware validator, and return the canonical `ExecutionConfiguration`. On approval, the current Standard endpoint revalidates the canonical config and creates/dispatches the same existing run type.

**Tech Stack:** FastAPI, Pydantic, SQLAlchemy, existing provider runtime and execution configuration services, React/TypeScript, pytest, Node test runner.

**Spec:** [Task 08.5.4 design](../specs/2026-12-11-task-08-5-4-ai-assisted-automl-planning.md)

## Constraints

- Preserve all pre-existing dirty changes and deleted files.
- Do not stage, commit, reset, clean, checkout, stash, migrate, or mutate a database.
- Do not create a run, dispatch, execute tools, or persist provenance during planning.
- Do not refactor Core, the worker, or Agent workflow; keep Standard AutoML provider-free.
- Do not add a second lifecycle or redesign the UI.

## Task 1: Planning schemas, service, and API

**Files:** new planning schema/service, `backend/app/api/routes/runs.py`, focused backend tests.

- [ ] Add bounded request/response schemas whose configuration fields reuse `ExecutionOptions` and `ExecutionConfiguration`.
- [ ] Add strict provider-output schema and a bounded metadata-only prompt.
- [ ] Reuse Pipeline Agent provider assignment and structured `complete_sync` with no tools.
- [ ] Validate suggestions with the existing canonical validator and return clear provider, malformed-output, unsupported-setting, and needs-input errors.
- [ ] Add `/runs/standard/plan` with account, ownership, and archive guards; prove it creates no run or worker dispatch.

## Task 2: Approval through existing Standard endpoint

**Files:** `backend/app/api/routes/runs.py`, Standard backend tests.

- [ ] Accept either existing manual options or a canonical configuration, never both.
- [ ] On approval, verify selected session/report mode and revalidate against the actual dataset before existing run creation.
- [ ] Test revalidation and ensure manual Standard execution still never resolves a provider.

## Task 3: Analysis Studio planning and approval

**Files:** frontend API/types, planning workflow, Analysis Studio UI and workspace state, focused frontend tests.

- [ ] Add typed planning and approval API helpers.
- [ ] Add request text, Generate AI plan, AI explanation, and clearly labeled backend-validated settings.
- [ ] Make explicit approval submit the canonical config through the existing Standard endpoint and run monitor.
- [ ] Clear stale plans on session/request change; preserve the manual Standard and Agent actions.
- [ ] Test planning without execution and approval through the Standard flow.

## Task 4: Verification and report

- [ ] Run focused planning and Standard backend tests.
- [ ] Run canonical configuration, Core execution, and relevant Agent/run lifecycle regressions.
- [ ] Run focused frontend tests and TypeScript checks.
- [ ] Run Ruff and `git diff --check`; inspect changed paths and preserve existing worktree state.
- [ ] Report exact commands/results, root behavior boundaries, and limitations.
