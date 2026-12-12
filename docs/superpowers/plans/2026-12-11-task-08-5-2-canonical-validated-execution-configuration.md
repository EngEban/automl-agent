# Task 08.5.2 Canonical Validated Execution Configuration Implementation Plan

> **For agentic workers:** Execute this plan inline in the current session. Steps use checkbox syntax for tracking.

**Goal:** Give the shared Core execution service one typed configuration contract while preserving current Agent, legacy analysis, and run-history compatibility.

**Architecture:** Factor the existing chat training controls into a reusable Pydantic base, then define a canonical configuration with required session, target, and resolved task type. Keep dataset-aware checks in a service adapter that reuses the current target inference, trainer split/CV helpers, model registry, preprocessing validation, and limits. Existing tool mappings and legacy Analysis arguments translate to this model before Core training.

**Tech Stack:** Python, Pydantic v2, pandas, existing Core trainer/model selector/preprocessing workflow, pytest.

**Spec:** User supplied Task 08.5.2 request at `C:\Users\HP\.codex\attachments\f32fc3e7-6723-410e-834a-b849a9da4a26\Pasted text.txt`.

## Global Constraints

- Preserve all existing worktree changes and deleted files.
- Do not stage or commit; never reset, clean, checkout, or stash.
- Do not add routes, frontend flow, migrations, KNN, or unsupervised learning.
- Do not change ML algorithms or rebuild Core modules.
- Do not start Task 08.5.3 or later tasks.
- Preserve public request/tool responses and safely read historical Run configurations.

## Review Focus

- Missing or ambiguous targets/tasks remain explicit and never become arbitrary valid configs.
- Classification/regression, algorithm, metric, feature, and preprocessing compatibility is validated against the selected dataset before training.
- CV, tuning, candidate-count, and preprocessing resource bounds match existing Core behavior.
- Existing Agent and legacy adapters keep their option/default semantics and artifact lifecycle.
- Historical Run config JSON remains readable without a migration or shape rewrite.

---

### Task 1: Share option schema and define the canonical model

**Files:**
- Create: `backend/app/schemas/execution_configuration.py`
- Modify: `backend/app/schemas/chat.py`
- Test: `backend/tests/test_execution_configuration.py`

**Interfaces:** `AnalysisOptions` remains the public optional request model. `ExecutionConfiguration` has required `session_id`, `target_column`, and `task_type`, plus the current nested preprocessing/feature selection and bounded model/CV/tuning/report controls. Its JSON serialization is stable and excludes no unsupported values by coercion.

- [x] Test classification/regression parsing, JSON serialization, supported fields, unknown-field rejection, and all existing numeric/option bounds.
- [x] Factor common fields and validators into a reusable schema base without changing `ChatRequest`'s public field names or defaults.
- [x] Define the final canonical model with required resolved identity/target/task fields and explicit supported controls.
- [x] Run schema tests and existing ChatRequest/tool-schema tests.

### Task 2: Add adapters and Dataset-aware validation

**Files:**
- Create: `backend/app/services/execution_configuration.py`
- Modify: `backend/tests/test_execution_configuration.py`

**Interfaces:** `adapt_tool_arguments`, `adapt_analysis_options`, and `adapt_legacy_analysis_options` produce validated source options. `validate_execution_configuration(session_id, options, frame, stored_target=...)` returns a canonical `ExecutionConfiguration` or an explicit needs-input result/error.

- [x] Test missing/unknown targets and ambiguous target/task inference.
- [x] Test target/task, model/metric, preprocessing/feature, CV folds, tuning trials, and candidate-count compatibility using deterministic frames.
- [x] Reuse model selector/trainer/preprocessing helpers for dataset-dependent decisions and bounds.
- [x] Assert automatic defaults resolve to the same task, candidates, folds, scoring, and tuning behavior used by the current trainer.

### Task 3: Route existing execution paths through the canonical contract

**Files:**
- Modify: `backend/app/services/core_execution_service.py`
- Modify: `backend/app/agents/pipeline_agent/executor.py` only if the adapter boundary requires it
- Modify: `backend/app/tasks/analyze.py`
- Modify: `backend/tests/test_core_execution_service.py` and focused Agent/legacy tests

- [x] Test direct Core execution with a canonical configuration and preserve existing tool response dictionaries.
- [x] Adapt existing Agent tool arguments inside the compatibility boundary; Core's typed execution path consumes only the canonical model.
- [x] Adapt legacy Analysis inputs to the same canonical model while preserving task-ID artifacts, retries, and lifecycle behavior.
- [x] Keep existing Experiment/ModelVersion JSON keys and historical Run config parsing compatible; add no migration.
- [x] Run the Core Execution Service, Agent, legacy analysis, model-selector, and report tests.

### Task 4: Final verification

- [x] Run the focused canonical configuration tests.
- [x] Run relevant existing Agent/legacy tests and the Core Execution Service regression suite.
- [x] Run `git diff --check`; review that no routes, frontend files, migrations, or unsupported model families changed.

## Verification notes

- The resolved settings include the trainer's existing `TEST_SIZE` and `RANDOM_STATE`, keeping the effective configuration self-describing without adding user-facing controls or changing trainer behavior.
- Two legacy lifecycle fixtures now contain enough rows to pass the trainer's existing inference and holdout partition requirements; their assertions and lifecycle coverage remain unchanged.
- The focused config/Core/Agent/model-selector/report command passed 110 tests. The five legacy lifecycle cases and all 17 run-history tests passed; the four rerun tests passed.
- The broader `test_run_management.py` run has two unrelated failures in already-modified run dispatch/provider-attribution behavior: one assertion expects five Celery args while the current route sends six including report mode; another fake provider lacks the `attribution()` method used by the current worker. These files and behavior were outside this task and were left intact.
- The standard-report subprocess smoke tests each hit their existing 30-second timeout when importing `app.main`/the Celery worker, including when run alone. The focused Pipeline report-generation tests passed.
- `ruff` passed on the task's Python files, and `git diff --check` exited successfully (Git emitted only existing CRLF-to-LF working-copy warnings).
