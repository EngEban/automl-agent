import assert from "node:assert/strict";
import test from "node:test";

import {
  buildModelRegistryQuery,
  groupModelVersionsByExperiment,
  hasRecordedMetadata,
  isCurrentModelRegistryRequest,
  modelArtifactLabel,
  modelLifecycleActions,
  modelLifecycleStatusLabel,
  modelLifecycleStatusTone,
  modelMetricSummary,
  modelRegistryContentState,
  modelRegistryFailureMessage,
  modelResultsHref,
  modelVersionDetailHref,
  reconcileModelRegistryPage,
} from "../src/features/models/model-registry-state.ts";
import {
  ApiCancelledError,
  ApiNetworkError,
  ApiTimeoutError,
} from "../src/lib/api/errors.ts";

function model(overrides = {}) {
  return {
    id: "a1234567-1234-1234-1234-123456789abc",
    model_name: "RandomForest",
    version: 1,
    lifecycle_status: "candidate",
    experiment_id: "b1234567-1234-1234-1234-123456789abc",
    experiment_name: "Climate classification",
    experiment_created_at: "2026-03-01T00:00:00Z",
    run_id: "c1234567-1234-1234-1234-123456789abc",
    session_id: "d1234567-1234-1234-1234-123456789abc",
    dataset_name: "Climate data",
    task_type: "classification",
    target_column: "label",
    created_at: "2026-03-01T00:00:00Z",
    metrics: { best_score: 0.91, metric: "F1_Weighted" },
    version_count: 2,
    artifact_available: true,
    bundle_format_version: null,
    ...overrides,
  };
}

test("registry request builds server search, task filter, sort, and pagination parameters", () => {
  const params = new URLSearchParams(buildModelRegistryQuery({
    page: 2,
    pageSize: 20,
    search: "  Random Forest & climate  ",
    taskType: "classification",
    runId: "run-123",
    sessionId: "session-456",
    sortBy: "version",
    sortOrder: "desc",
  }));
  assert.equal(params.get("page"), "2");
  assert.equal(params.get("page_size"), "20");
  assert.equal(params.get("search"), "Random Forest & climate");
  assert.equal(params.get("task_type"), "classification");
  assert.equal(params.get("run_id"), "run-123");
  assert.equal(params.get("session_id"), "session-456");
  assert.equal(params.get("sort_by"), "version");
  assert.equal(params.get("sort_order"), "desc");
});

test("active-only registry queries are explicit for model selectors", () => {
  const params = new URLSearchParams(buildModelRegistryQuery({
    page: 1,
    pageSize: 100,
    search: "",
    taskType: "",
    activeOnly: true,
    sortBy: "created_at",
    sortOrder: "desc",
  }));
  assert.equal(params.get("active_only"), "true");
});

test("lifecycle labels, tones, and actions match persisted states", () => {
  assert.equal(modelLifecycleStatusLabel("production"), "Promoted");
  assert.equal(modelLifecycleStatusLabel("candidate"), "Candidate");
  assert.equal(modelLifecycleStatusLabel("archived"), "Archived");
  assert.equal(modelLifecycleStatusTone("production"), "green");
  assert.equal(modelLifecycleStatusTone("archived"), "amber");
  assert.deepEqual(modelLifecycleActions("candidate"), ["promote", "archive"]);
  assert.deepEqual(modelLifecycleActions("production"), ["archive"]);
  assert.deepEqual(modelLifecycleActions("archived"), ["restore"]);
});

test("versions group only by persisted experiment identity and sort by descending version", () => {
  const grouped = groupModelVersionsByExperiment([
    model({ version: 1 }),
    model({ version: 3, id: "e1234567-1234-1234-1234-123456789abc" }),
    model({ experiment_id: "f1234567-1234-1234-1234-123456789abc", experiment_name: "Other experiment", version: 1 }),
  ]);
  assert.equal(grouped.length, 2);
  assert.deepEqual(grouped[0].models.map((item) => item.version), [3, 1]);
  assert.equal(grouped[0].experimentId, "b1234567-1234-1234-1234-123456789abc");
  assert.equal(grouped[1].experimentName, "Other experiment");
});

test("pagination and detail/results links retain model-version and run/session identifiers", () => {
  const selected = model();
  assert.equal(reconcileModelRegistryPage(9, 3), 3);
  assert.equal(reconcileModelRegistryPage(0, 0), 1);
  assert.equal(modelVersionDetailHref(selected.id), `/workspace/models/detail?id=${selected.id}`);
  assert.equal(modelResultsHref(selected), `/workspace/results?session_id=${selected.session_id}&run_id=${selected.run_id}`);
});

test("loading, empty, error, and cancellation states stay distinct and stale responses are ignored", () => {
  assert.equal(modelRegistryContentState("loading", false), "loading");
  assert.equal(modelRegistryContentState("ready", false), "empty");
  assert.equal(modelRegistryContentState("ready", true), "ready");
  assert.equal(modelRegistryContentState("error", false), "error");
  assert.equal(modelRegistryContentState("cancelled", false), "cancelled");
  assert.equal(modelRegistryContentState("cancelled", true), "ready");
  assert.equal(isCurrentModelRegistryRequest(true, 4, 4), true);
  assert.equal(isCurrentModelRegistryRequest(true, 3, 4), false);
  assert.equal(isCurrentModelRegistryRequest(false, 4, 4), false);
  assert.equal(modelRegistryFailureMessage(new ApiCancelledError()), "");
});

test("network and timeout failures remain visible, while absent metrics and artifacts are explicit", () => {
  assert.match(modelRegistryFailureMessage(new ApiNetworkError()), /could not be reached/i);
  assert.match(modelRegistryFailureMessage(new ApiTimeoutError(1000)), /took too long/i);
  assert.equal(modelMetricSummary({}), "No summary metric recorded");
  assert.equal(modelMetricSummary({ best_score: Number.NaN }), "No summary metric recorded");
  assert.equal(modelArtifactLabel(false), "Artifact unavailable");
  assert.equal(modelArtifactLabel(true), "Artifact available");
  assert.equal(hasRecordedMetadata({}), false);
  assert.equal(hasRecordedMetadata({ method: "mutual_information" }), true);
});
