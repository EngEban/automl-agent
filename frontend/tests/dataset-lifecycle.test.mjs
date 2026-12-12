import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  canConfirmDatasetDelete,
  datasetsForLifecycleView,
  isArchivedDataset,
} from "../src/features/datasets/dataset-state.ts";

function session(id, archivedAt = null) {
  return {
    id,
    name: id,
    source_type: "upload",
    status: "ready",
    target_column: null,
    task_type: null,
    archived_at: archivedAt,
    created_at: "2026-12-01T00:00:00Z",
  };
}

function preview(overrides = {}) {
  return {
    session: { id: "session-1", name: "Dataset", source_type: "upload", status: "ready", archived_at: null },
    runs: [],
    blocking_runs: [],
    experiments: [],
    model_versions: [],
    artifacts: [],
    storage_files: [],
    record_counts: { dataset_sources: 0, recent_usage_entries: 0, messages: 0, operations: 0, run_events: 0, analysis_plans: 0 },
    preserved_prediction_history_count: 0,
    unsafe_storage_paths: [],
    active_session_status: null,
    safe_to_delete: true,
    can_delete: true,
    dependency_fingerprint: "a".repeat(64),
    confirmation_phrase: "DELETE session-1",
    ...overrides,
  };
}

test("active and archived management views are separated by lifecycle state", () => {
  const sessions = [session("active"), session("archived", "2026-12-08T10:00:00Z")];
  assert.equal(isArchivedDataset(sessions[0]), false);
  assert.equal(isArchivedDataset(sessions[1]), true);
  assert.deepEqual(datasetsForLifecycleView(sessions, false).map((item) => item.id), ["active"]);
  assert.deepEqual(datasetsForLifecycleView(sessions, true).map((item) => item.id), ["archived"]);
});

test("permanent deletion requires a deletable preview and the exact phrase", () => {
  const current = preview();
  assert.equal(canConfirmDatasetDelete(current, "DELETE session-1"), true);
  assert.equal(canConfirmDatasetDelete(current, "DELETE SESSION-1"), false);
  assert.equal(canConfirmDatasetDelete({ ...current, can_delete: false }, current.confirmation_phrase), false);
  assert.equal(canConfirmDatasetDelete(null, current.confirmation_phrase), false);
});

test("Datasets page wires archive, restore, backend preview, and confirmation into the existing manager", () => {
  const page = readFileSync(new URL("../src/features/datasets/datasets-page.tsx", import.meta.url), "utf8");
  const api = readFileSync(new URL("../src/features/datasets/dataset-api.ts", import.meta.url), "utf8");
  assert.match(page, /archiveDatasetSession/);
  assert.match(page, /restoreDatasetSession/);
  assert.match(page, /previewDatasetSessionDeletion/);
  assert.match(page, /canConfirmDatasetDelete\(deletePreview, deleteConfirmation\)/);
  assert.match(page, /blocking_runs/);
  assert.match(page, /preserved_prediction_history_count/);
  assert.match(api, /\/archive/);
  assert.match(api, /\/restore/);
  assert.match(api, /delete-preview/);
  assert.match(api, /body: confirmation/);
});
