import assert from "node:assert/strict";
import test from "node:test";

import {
  DatasetActionGate,
  datasetDeleteFailureMessage,
  datasetImportFailureMessage,
  datasetRenameFailureMessage,
  filterAndSortSessions,
} from "../src/features/datasets/dataset-state.ts";
import {
  ApiCancelledError,
  ApiError,
  ApiNetworkError,
  ApiTimeoutError,
} from "../src/lib/api/errors.ts";
import {
  isDatasetDetailLoading,
  selectionAfterCancelledDetailRequest,
} from "../src/lib/api/cancellation-state.ts";

function session(overrides = {}) {
  return {
    id: "11111111-1111-4111-8111-111111111111",
    name: "Climate records",
    source_type: "upload",
    status: "created",
    target_column: null,
    task_type: null,
    created_at: "2026-04-02T10:00:00Z",
    ...overrides,
  };
}

test("dataset search scopes to names, ids, and sources and sorting is stable on the source array", () => {
  const source = [
    session(),
    session({ id: "22222222-2222-4222-8222-222222222222", name: "Sales", source_type: "kaggle", created_at: "2026-04-03T10:00:00Z" }),
    session({ id: "33333333-3333-4333-8333-333333333333", name: "Weather", source_type: "url", created_at: "2026-04-01T10:00:00Z" }),
  ];

  assert.deepEqual(filterAndSortSessions(source, " KAGGLE ", "newest").map((item) => item.name), ["Sales"]);
  assert.deepEqual(filterAndSortSessions(source, "33333333", "newest").map((item) => item.name), ["Weather"]);
  assert.deepEqual(filterAndSortSessions(source, "", "oldest").map((item) => item.name), ["Weather", "Climate records", "Sales"]);
  assert.deepEqual(filterAndSortSessions(source, "", "name_asc").map((item) => item.name), ["Climate records", "Sales", "Weather"]);
  assert.equal(source[0].name, "Climate records");
});

test("dataset action gate prevents duplicate management and import submissions, then allows retry", () => {
  const gate = new DatasetActionGate();
  assert.equal(gate.tryStart(), true);
  assert.equal(gate.tryStart(), false);
  gate.release();
  assert.equal(gate.tryStart(), true);
  gate.release();
  assert.equal(gate.isActive(), false);
});

test("cancelled detail requests settle only the matching selection and never keep an old detail loading", () => {
  assert.equal(selectionAfterCancelledDetailRequest("older", "older"), null);
  assert.equal(selectionAfterCancelledDetailRequest("newer", "older"), "newer");
  assert.equal(isDatasetDetailLoading("newer", { sessionId: "older", error: "old error" }), true);
  assert.equal(isDatasetDetailLoading("newer", { sessionId: "newer", error: "failed" }), false);
  assert.equal(isDatasetDetailLoading(null, null), false);
});

test("rename and delete show actionable safe feedback for conflicts, cancellation, network errors, and timeouts", () => {
  assert.equal(datasetRenameFailureMessage(new ApiCancelledError()), "");
  assert.match(datasetRenameFailureMessage(new ApiNetworkError()), /could not be reached/);
  assert.match(datasetRenameFailureMessage(new ApiTimeoutError(10_000)), /confirm the current name/);
  assert.match(datasetRenameFailureMessage(new ApiError("private path", 422, {})), /printable characters/);
  assert.doesNotMatch(datasetRenameFailureMessage(new ApiError("private path", 500, {})), /private path/);

  assert.equal(datasetDeleteFailureMessage(new ApiCancelledError()), "");
  assert.match(datasetDeleteFailureMessage(new ApiError("private detail", 409, {})), /Deletion is blocked/);
  assert.match(datasetDeleteFailureMessage(new ApiNetworkError()), /result is uncertain/);
  assert.match(datasetDeleteFailureMessage(new ApiTimeoutError(10_000)), /result is uncertain/);
});

test("URL and Kaggle imports distinguish source guidance, success flow gate, and uncertain outcomes", () => {
  assert.match(datasetImportFailureMessage(new ApiCancelledError(), "url"), /^$/);
  assert.match(datasetImportFailureMessage(new ApiNetworkError(), "url"), /check the Dataset Library/i);
  assert.match(datasetImportFailureMessage(new ApiTimeoutError(10_000), "kaggle"), /before retrying/i);
  assert.match(datasetImportFailureMessage(new ApiError("private", 422, {}), "url"), /supported CSV/);
  assert.match(datasetImportFailureMessage(new ApiError("private", 422, {}), "kaggle"), /dataset identifier/);
  assert.match(datasetImportFailureMessage(new ApiError("private", 503, {}), "kaggle"), /credentials/);
  assert.doesNotMatch(datasetImportFailureMessage(new ApiError("private token", 500, {}), "url"), /private token/);
});
