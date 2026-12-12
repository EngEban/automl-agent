# Task 08.5.5 Execution Provenance Implementation Plan

> Execute inline and preserve all existing user modifications and deleted files.

**Goal:** Persist versioned, privacy-safe execution provenance for Standard manual, Standard AI-assisted, and Agent runs and expose it in the owner-scoped run experience.

**Architecture:** Use the existing `AnalysisRun.config_json` JSON boundary. Create server-selected provenance envelopes with immutable effective-config records. Bind AI planning attribution and approval to a signed receipt over owner, session, plan ID, and canonical config digest. Capture Agent's actual canonical configuration at the Core validation boundary. Project provenance through a strict public model on run detail and the existing monitor UI.

**Spec:** [Task 08.5.5 design](../specs/2026-12-12-task-08-5-5-execution-provenance.md)

## Constraints

- Do not store secrets, prompts, provider output, dataset rows or values.
- Do not change training algorithms, provider-free Standard execution, or Agent orchestration.
- Do not add an unnecessary migration or alternate run lifecycle.
- Preserve the worktree; do not stage, commit, reset, clean, checkout, stash, or run migrations.

## Task 1: Provenance schemas and service

**Files:** new provenance schema/service and focused backend tests.

- [x] Add strict public and internal provenance models.
- [x] Add helpers to create trusted envelopes, append immutable effective-config records, validate JSON snapshots, and build/verify signed AI planning approval receipts.
- [x] Test payload privacy, immutable append semantics, owner/session/config binding, and receipt expiry/tampering.

## Task 2: Integrate the three execution origins

**Files:** Standard plan/run routes and service, Agent creation/rerun routes, Core execution service, experiment configuration, focused tests.

- [x] Store `standard_manual` provenance with canonical configuration at run creation.
- [x] Sign planning receipt with server-generated plan ID and safe planning provider attribution; require and verify it to mark a run `standard_ai_assisted`.
- [x] Store Agent origin and rerun lineage at run creation; capture the actual canonical configuration at Core validation and associate it with the experiment.
- [x] Ensure worker retries, lifecycle state changes, failures, cancellations, and partial completion preserve prior records.
- [x] Prove Standard execution still resolves no provider and Agent provider attribution stays safe and separate.

## Task 3: Scoped API and frontend

**Files:** run public schemas/views, run detail route/history as appropriate, frontend types and run monitor, focused tests.

- [x] Expose only a validated provenance projection from the existing owner-checked run detail API.
- [x] Include linked experiment IDs and preserve existing provider attribution response behavior.
- [x] Show origin, effective settings, AI planning attribution versus Agent execution provider attribution, run/experiment links, and rerun lineage in existing UI.
- [x] Test owner isolation, malformed persisted JSON handling, and frontend provenance rendering.

## Task 4: Verification

- [x] Run provenance-focused tests.
- [x] Run Core execution, canonical configuration, Standard AutoML, Agent task/run lifecycle, and report regressions.
- [x] Run frontend workflow/UI tests, TypeScript, Ruff, and `git diff --check`.
- [x] Report exact results, migration decision, provenance fields, and reproducibility limits.
