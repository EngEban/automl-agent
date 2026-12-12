# Unified Dataset Picker & Recent Suggestions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add an owner-scoped, reusable Dataset Picker with five recent suggestions, searchable all-session selection, and non-destructive recent dismissal.

**Architecture:** Store picker state separately from Dataset Sessions in a `session_recent_usage` table keyed by owner and Session ID. The backend exposes owner-checked recent, search/list, use, and dismissal operations; the frontend centralizes those calls and rendering in `DatasetPicker`, while parent pages retain URL, run, and report context behavior.

**Tech Stack:** FastAPI, SQLAlchemy 2.x, Alembic, PostgreSQL/SQLite test fixtures, React/Next.js, TypeScript, Node test runner with the repository’s existing TypeScript loader.

**Spec:** `docs/superpowers/specs/2026-12-08-unified-dataset-picker-design.md`

## Global Constraints

- Use Dataset Session ID as the dataset identity, never filename.
- Store owner-scoped `last_used_at` and `dismissed_at`; search and opening the picker do not update usage.
- Dismissal must not delete sessions, files, artifacts, experiments, or runs; using a dismissed session clears its dismissal.
- Enforce ownership in every relevant backend query and endpoint.
- Add one reversible Alembic migration and do not apply it to the main application database.
- Preserve existing worktree changes and deleted files; do not run reset, clean, checkout, stash, stage, or commit.
- Limit UI integration to Agent Workspace, Reports, and Results existing selection flows.

## Review Focus

- Two sessions with the same filename remain separate because every result and callback uses Session ID: backend and frontend identity tests in Tasks 2 and 4.
- A dismissed session remains searchable and selectable, and successful use clears dismissal: backend transition tests in Task 2 and picker tests in Task 4.
- Foreign Session IDs cannot be used, dismissed, searched, or returned: owner-isolation tests in Task 2.
- Deep-linked report/result sessions remain visible without changing run-scoped behavior: integration tests/TypeScript check in Task 5.
- Existing migration heads and both upgrade/downgrade paths remain valid: migration checks in Task 1 and verification task.

### Task 1: Add the reversible recent-usage schema

**Files:**
- Create: `backend/alembic/versions/<new_revision>_session_recent_usage.py`
- Modify: `backend/app/db/models.py`
- Test: `backend/tests/test_session_recent_usage.py` (schema/model fixture coverage if needed)

**Interfaces:**
- Produces `SessionRecentUsage` with owner/session composite identity and nullable `last_used_at`/`dismissed_at`.
- Migration upgrade creates only the new table, constraints, and deterministic indexes; downgrade removes only those objects.

- [ ] Inspect current `alembic heads`, current revision configuration, and the current migration head before choosing the new `down_revision`.
- [ ] Add the ORM model and relationship/constraints without changing existing Session ownership or deleting existing records.
- [ ] Write the single migration manually, seed `last_used_at` from each owner’s latest existing analysis run without changing Dataset Session data, review generated SQL shape, and confirm the revision graph has one head.
- [ ] Verify upgrade and downgrade against a dedicated disposable database; never point the command at the main application database.

### Task 2: Implement owner-scoped backend recent/search/use/dismiss behavior

**Files:**
- Modify: `backend/app/db/crud.py`
- Modify: `backend/app/api/routes/sessions.py`
- Modify: `backend/app/schemas/session.py`
- Modify: `backend/tests/test_session_recommendations.py`
- Create or modify: `backend/tests/test_session_recent_usage.py`

**Interfaces:**
- `list_sessions(db, user_id, limit, offset, search=None)` returns only owned Sessions and supports ID/name/source search without filename-based merging.
- `list_recommended_sessions(db, user_id, limit=5)` returns at most five non-dismissed, previously used owned Sessions ordered by `last_used_at DESC, session_id ASC`.
- `use_session(db, user_id, session_id)` creates/updates the owner/session recent row, sets `last_used_at`, clears `dismissed_at`, and returns the owned Session or not-found.
- `dismiss_session_recent(db, user_id, session_id)` sets `dismissed_at` only for the owned usage row and never deletes Session data.
- Routes return the existing lightweight session shape plus any required recent timestamp and use a consistent not-found response for foreign IDs.

- [ ] Write failing tests for ownership, ordering, cap, uniqueness, search, dismissal preservation, re-use restoration, and invalid/foreign transitions.
- [ ] Implement owner-scoped queries and transaction boundaries; use a conflict-safe upsert or locked row update for recent state.
- [ ] Extend `/sessions` with bounded `search`, keep pagination, add `/sessions/{id}/use`, and add `/sessions/{id}/recent` dismissal without changing destructive delete behavior.
- [ ] Run the focused backend tests and inspect SQL errors rather than adding import/runtime shims.

### Task 3: Add the shared frontend picker API and component

**Files:**
- Create: `frontend/src/features/datasets/dataset-picker-api.ts`
- Create: `frontend/src/features/datasets/dataset-picker.tsx`
- Modify: `frontend/src/types/api.ts`
- Create or modify: `frontend/tests/dataset-picker.test.mjs`

**Interfaces:**
- API functions: `listDatasetRecents(token, signal?)`, `searchDatasetSessions(token, search, limit, offset, signal?)`, `useDatasetSession(token, sessionId, signal?)`, and `dismissDatasetRecent(token, sessionId, signal?)`.
- `DatasetPicker` accepts `accessToken`, `value`, `selectedSession`, `onChange(session)`, optional label/hint/disabled, and preserves a supplied deep-linked selection.

- [ ] Write frontend tests for five-item recent display/order, search result selection by Session ID, duplicate-name separation, confirmation/removal, and refresh after successful use/removal.
- [ ] Implement typed API calls using the existing API client and error/cancellation conventions.
- [ ] Implement the picker with the existing form/surface/button design system, a recent section, owner-wide search, non-destructive confirmed dismissal, and no usage call on mount/search.
- [ ] Ensure selecting a session calls the use endpoint exactly once for the changed selection and reports the selected Session object to the parent only after success.
- [ ] Run the focused picker tests and TypeScript check.

### Task 4: Integrate the picker into existing selection surfaces

**Files:**
- Modify: `frontend/src/features/agent-workspace/agent-workspace-page.tsx`
- Modify: `frontend/src/features/reports/reports-page.tsx`
- Modify: `frontend/src/features/results/results-page.tsx`
- Modify: related feature API imports/types only where required

**Interfaces:**
- Agent Workspace keeps `selectSession` and its deep-link/message loading behavior; the picker supplies the selected Session ID and metadata.
- Reports keeps report generation selection and `contextRunId` handling; changing dataset context still clears only the appropriate run context.
- Results keeps run/session mismatch validation and URL synchronization; changing the dataset still clears the selected run as before.

- [ ] Replace each existing session-selection control with `DatasetPicker` only in these three existing selection flows.
- [ ] Preserve loading/error/authorization handling and deep-linked selected sessions.
- [ ] Keep the Datasets library, imports, rename/delete, Model Registry, Playground, and unrelated pages untouched.
- [ ] Add/adjust frontend integration assertions and run TypeScript checking.

### Task 5: Final focused verification

**Files:**
- No source changes; only test adjustments if a focused test exposes an implementation defect.

- [ ] Run `pytest` for the focused session/recent tests and any existing dataset/session tests.
- [ ] Run the frontend picker/state tests and the repository TypeScript check.
- [ ] Run the dedicated PostgreSQL concurrency test only when `MODEL_REGISTRY_TEST_DATABASE_URL` is confirmed disposable; verify concurrent use/dismissal and recent uniqueness with actual PostgreSQL behavior.
- [ ] Run `git diff --check`, inspect `git status --short`, and confirm no unrelated files or deletions were restored.
- [ ] Report exact commands, results, migration status, limitations, and any skipped PostgreSQL verification.
