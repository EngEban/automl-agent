import assert from "node:assert/strict";
import test from "node:test";

import {
  compareModelCompatibility,
  createSharedPredictionJobs,
  hasCompatibleClassProbabilityLabels,
  isCurrentComparisonRequest,
  runIndependentPredictions,
} from "../src/features/models/model-comparison-state.ts";
import {
  formatPlaygroundResult,
  formatRegressionPrediction,
  PredictionSubmissionGate,
} from "../src/features/models/model-playground-state.ts";

function model(overrides = {}) {
  return {
    id: "model-a",
    model_name: "Model A",
    version: 1,
    task_type: "classification",
    target_column: "outcome",
    feature_schema: { amount: "float64", event_date: "object", active: "bool" },
    feature_metadata: { event_date: { logical_type: "date_like" } },
    ...overrides,
  };
}

test("compatible registered versions share task, feature, date metadata, and target semantics", () => {
  const result = compareModelCompatibility([
    model(),
    model({ id: "model-b", model_name: "Model B", version: 2 }),
  ]);
  assert.deepEqual(result, { compatible: true, reasons: [] });
});

test("regression versions require the same stored target and dataset name", () => {
  const regression = model({ task_type: "regression", dataset_name: "sales.csv" });
  assert.equal(compareModelCompatibility([
    regression,
    model({ id: "model-b", task_type: "regression", dataset_name: "sales.csv" }),
  ]).compatible, true);
  const mismatch = compareModelCompatibility([
    regression,
    model({ id: "model-b", task_type: "regression", dataset_name: "sales-eu.csv" }),
  ]);
  assert.equal(mismatch.compatible, false);
  assert.match(mismatch.reasons.join(" "), /different registered datasets/);
});

test("comparison rejects incompatible tasks, feature names or types, logical dates, and targets", () => {
  const baseline = model();
  const cases = [
    [model({ task_type: "regression" }), /different task types/],
    [model({ feature_schema: { amount: "float64", event_time: "object", active: "bool" } }), /different input feature names/],
    [model({ feature_schema: { amount: "int64", event_date: "object", active: "bool" } }), /different input feature types/],
    [model({ feature_metadata: {} }), /different logical feature metadata/],
    [model({ target_column: "other_outcome" }), /different target columns/],
    [model({ target_column: null }), /target column is missing/],
  ];

  for (const [candidate, expectedReason] of cases) {
    const result = compareModelCompatibility([baseline, candidate]);
    assert.equal(result.compatible, false);
    assert.match(result.reasons.join(" "), expectedReason);
  }
});

test("shared prediction jobs carry the exact same input record reference", () => {
  const record = { amount: 4.25, event_date: "2026-12-04", active: true };
  const jobs = createSharedPredictionJobs(["model-a", "model-b", "model-c"], record);
  assert.deepEqual(jobs.map((job) => job.modelId), ["model-a", "model-b", "model-c"]);
  assert.ok(jobs.every((job) => job.record === record));
});

test("independent prediction failures do not prevent other model results", async () => {
  const jobs = createSharedPredictionJobs(["good", "bad", "also-good"], { amount: 1 });
  const settled = new Map();
  await runIndependentPredictions(
    jobs,
    async (id) => {
      if (id === "bad") throw new Error("request failed");
      return `${id}-prediction`;
    },
    (id, result) => settled.set(id, result),
  );

  assert.equal(settled.get("good").status, "fulfilled");
  assert.equal(settled.get("good").value, "good-prediction");
  assert.equal(settled.get("bad").status, "rejected");
  assert.equal(settled.get("also-good").status, "fulfilled");
});

test("classification probability sets align by typed class identity, independent of response order", () => {
  const first = formatPlaygroundResult({ task_type: "classification", probability_available: true }, {
    predictions: [1], class_labels: [1, 0], probabilities: [[0.75, 0.25]],
  });
  const second = formatPlaygroundResult({ task_type: "classification", probability_available: true }, {
    predictions: [0], class_labels: [0, 1], probabilities: [[0.4, 0.6]],
  });
  assert.equal(hasCompatibleClassProbabilityLabels([first, second]), true);

  const stringLabel = formatPlaygroundResult({ task_type: "classification", probability_available: true }, {
    predictions: ["1"], class_labels: ["1", "0"], probabilities: [[0.75, 0.25]],
  });
  assert.equal(hasCompatibleClassProbabilityLabels([first, stringLabel]), false);
  assert.equal(hasCompatibleClassProbabilityLabels([first, undefined]), false);
});

test("selection changes and schema refresh generations invalidate stale comparison requests", () => {
  assert.equal(isCurrentComparisonRequest(4, 4, ["a", "b"], ["a", "b"]), true);
  assert.equal(isCurrentComparisonRequest(3, 4, ["a", "b"], ["a", "b"]), false);
  assert.equal(isCurrentComparisonRequest(4, 4, ["a", "b"], ["b", "a"]), false);
  assert.equal(isCurrentComparisonRequest(4, 4, ["a", "b"], ["a"]), false);
});

test("comparison submission gate prevents duplicate multi-model requests", () => {
  const gate = new PredictionSubmissionGate();
  assert.equal(gate.tryStart(), true);
  assert.equal(gate.tryStart(), false);
  gate.release();
  assert.equal(gate.tryStart(), true);
});

test("regression comparison keeps the returned numeric precision", () => {
  const value = 0.12345678901234566;
  const first = formatPlaygroundResult({ task_type: "regression" }, { predictions: [value] });
  const second = formatPlaygroundResult({ task_type: "regression" }, { predictions: [value] });
  assert.equal(first.kind, "regression");
  assert.equal(first.value, value);
  assert.equal(formatRegressionPrediction(first.value), value.toString());
  assert.equal(second.value, first.value);
});
