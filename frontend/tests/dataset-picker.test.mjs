import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  filterDatasetPickerResults,
  isNewDatasetSelection,
  recentDatasetSuggestions,
  removeDatasetSuggestion,
  uniqueDatasetSessions,
} from "../src/features/datasets/dataset-picker-state.ts";

function session(id, name, overrides = {}) {
  return {
    id,
    name,
    source_type: "upload",
    status: "ready",
    target_column: null,
    task_type: null,
    created_at: "2026-12-01T00:00:00Z",
    ...overrides,
  };
}

test("recent suggestions are unique by Session ID, newest-first input, and capped at five", () => {
  const items = [
    session("1", "Newest"),
    session("2", "Second"),
    session("2", "Duplicate display name"),
    session("3", "Third"),
    session("4", "Fourth"),
    session("5", "Fifth"),
    session("6", "Sixth"),
  ];

  assert.deepEqual(recentDatasetSuggestions(items).map(({ id }) => id), ["1", "2", "3", "4", "5"]);
  assert.equal(uniqueDatasetSessions(items).length, 6);
});

test("search results match Session ID, name, and source without merging duplicate names", () => {
  const items = [
    session("same-a", "Shared filename", { source_type: "url" }),
    session("same-b", "Shared filename", { source_type: "kaggle" }),
    session("other", "Climate", { source_type: "upload" }),
  ];

  assert.deepEqual(filterDatasetPickerResults(items, "same-b").map(({ id }) => id), ["same-b"]);
  assert.deepEqual(filterDatasetPickerResults(items, "shared filename").map(({ id }) => id), ["same-a", "same-b"]);
  assert.deepEqual(filterDatasetPickerResults(items, "KAGGLE").map(({ id }) => id), ["same-b"]);
});

test("selecting a different Session ID is a use action, while reselecting it is a no-op", () => {
  assert.equal(isNewDatasetSelection(null, "session-a"), true);
  assert.equal(isNewDatasetSelection("session-a", "session-b"), true);
  assert.equal(isNewDatasetSelection("session-a", "session-a"), false);
  assert.equal(isNewDatasetSelection("session-a", ""), false);
});

test("removing a recent suggestion changes only the local recent list by Session ID", () => {
  const items = [session("same-a", "Shared filename"), session("same-b", "Shared filename")];
  const remaining = removeDatasetSuggestion(items, "same-a");

  assert.deepEqual(remaining.map(({ id }) => id), ["same-b"]);
  assert.equal(items.length, 2);
});

test("the shared picker is integrated into dataset-aware workspace, registry, and playground flows", () => {
  for (const relativePath of [
    "../src/features/agent-workspace/agent-workspace-page.tsx",
    "../src/features/reports/reports-page.tsx",
    "../src/features/results/results-page.tsx",
    "../src/features/models/model-registry-page.tsx",
    "../src/features/models/model-playground-page.tsx",
  ]) {
    const page = readFileSync(new URL(relativePath, import.meta.url), "utf8");
    assert.match(page, /<DatasetPicker/);
    assert.match(page, /onChange=\{\(.*\) =>/);
  }

  for (const relativePath of [
    "../src/features/models/model-playground-page.tsx",
    "../src/features/models/model-comparison-panel.tsx",
    "../src/features/models/batch-csv-prediction-panel.tsx",
  ]) {
    assert.match(readFileSync(new URL(relativePath, import.meta.url), "utf8"), /sessionId/);
  }

  const api = readFileSync(new URL("../src/features/datasets/dataset-picker-api.ts", import.meta.url), "utf8");
  assert.match(api, /\/sessions\/\$\{encodeURIComponent\(sessionId\)\}\/use/);
  assert.match(api, /\/sessions\/\$\{encodeURIComponent\(sessionId\)\}\/recent/);
});
