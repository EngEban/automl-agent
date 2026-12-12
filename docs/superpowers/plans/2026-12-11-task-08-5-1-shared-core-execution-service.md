# Task 08.5.1 Shared Core Execution Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract deterministic training and standard report persistence into backend services callable without Pipeline Agent or provider resolution.

**Architecture:** Add a provider-free `core_execution_service` that owns the Agent training operation, run progress/cancellation checkpoints, run-scoped outputs, atomic Experiment/ModelVersion registration, and report artifact registration. Keep `executor.py` as the validated tool adapter and keep terminal AnalysisRun transitions in the existing Agent/legacy task orchestrators so a later provider failure can be recorded as partial completion. Reuse a shared training/evaluation primitive in `analyze_dataset` while retaining its task-ID artifact and legacy lifecycle semantics.

**Tech Stack:** Python, pandas, SQLAlchemy, existing `TabularWorkflow`, Core trainer, `standard_report_service`, and pytest.

**Spec:** User supplied Task 08.5.1 request at `C:\Users\HP\.codex\attachments\2e0dec4c-3299-4494-ab97-ac35a1fc4377\نص ملصق.txt`.

## Global Constraints

- Preserve all existing worktree changes and deleted files.
- Do not stage or commit.
- Never run git reset, clean, checkout, or stash.
- Do not apply migrations to the main database.
- Do not add a new API route or frontend flow in this task.
- Do not add the canonical execution configuration, Unsupervised Learning, or KNN.
- Do not modify visual design or start Task 08.5.2 or a later task.
- Service modules must not import, resolve, or invoke an LLM provider or Pipeline Agent.

## Review Focus

- Missing or mismatched run/session/owner must fail before training or persistence.
- Cancellation before or during training must not register a completed model.
- Repeated runs must keep model artifacts in distinct run-scoped locations.
- Report generation or Artifact registration failure must retain saved training and registry outcomes.
- Provider resolution failure after successful Core work must leave confirmed tool results available for partial run completion.

---

### Task 1: Extract the provider-free execution service

**Files:**
- Create: `backend/app/services/core_execution_service.py`
- Modify: `backend/app/agents/pipeline_agent/executor.py`
- Modify: `backend/app/tasks/analyze.py`
- Create: `backend/tests/test_core_execution_service.py`
- Modify: focused executor/legacy tests where their monkeypatch seam moves.

**Interfaces:**
- `execute_training(session_id, arguments, db, *, run_id, user_id=None, context=None) -> dict[str, Any]` runs the validated Agent training operation and persists its run-linked outputs.
- `run_training_evaluation(X, y, preprocessor, task_type, *, target_is_categorical, target_name, cancel_check=None, progress_callback=None, trainer_options=None, trainer=None) -> dict[str, Any]` is the shared deterministic training primitive used by Agent and legacy callers.
- `generate_and_register_report(db, *, session_id, run_id, report_inputs, report_mode, emit_events, storage_id, ...) -> dict[str, Any]` calls the existing standard report service, validates the output, registers the run-scoped Artifact, and records report progress events.
- `CoreExecutionContext` provides optional data/path/state/lifecycle callbacks for the Agent adapter and deterministic tests; direct service callers use provider-free defaults.

- [x] **Step 1: Add direct service contract tests.** Cover provider-free training and evaluation, Experiment/ModelVersion ownership links, model/report Artifact outcomes, cancellation, and report-registration failure preserving training results.
- [x] **Step 2: Run the new tests and confirm they fail because the shared service is absent.**
- [x] **Step 3: Implement the provider-free service by moving the current Agent training behavior and report Artifact registration without rewriting Core algorithms. Keep terminal run transitions in caller orchestrators.**
- [x] **Step 4: Replace Agent training/report deterministic blocks with thin adapters while preserving tool response dictionaries and validation.**
- [x] **Step 5: Route legacy training through `run_training_evaluation` and standard report generation through the shared service operation; keep legacy ownership, retry, cancellation, task-ID model path, and Artifact records intact.**
- [x] **Step 6: Run the direct service tests and focused existing Agent executor, report, registry, selector, trainer, and legacy-analysis tests.**
- [x] **Step 7: Review provider imports, run ownership, event order, cancellation checkpoints, run-scoped outputs, and partial completion behavior; run `git diff --check`.**

**Verification:** Run focused backend pytest commands for the new service and existing Agent/legacy tests. No frontend tests are needed because no UI/API contract changes.

## Compatibility Notes

- Agent runs register an Experiment and ModelVersion against the explicit AnalysisRun and Dataset Session. The model artifact is stored under `sessions/<session>/training_runs/<sha256(run_id)>/best_model.pkl`; report Artifacts also carry `run_id` metadata.
- Agent task orchestration remains the owner of terminal AnalysisRun transitions. A provider failure after a successful tool result can therefore become `partially_completed` without rolling back Core outputs.
- The legacy `analyze_dataset` worker shares the deterministic trainer/evaluator and standard report generator. It keeps its task-ID model file, legacy Artifact records, Celery lease/retry behavior, and its own run finalization; it does not create Agent-style Experiment/ModelVersion rows.
- The supplied worktree already routes report-mode requests through the standard-only report service; this extraction leaves that pre-existing behavior unchanged.
