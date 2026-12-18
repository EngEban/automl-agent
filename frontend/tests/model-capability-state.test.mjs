import assert from "node:assert/strict";
import test from "node:test";

import {
  formatPlaygroundResult,
  supportsNewRowPrediction,
} from "../src/features/models/model-playground-state.ts";

test("only supervised artifacts with new-row prediction capability enter prediction flows", () => {
  assert.equal(supportsNewRowPrediction({ task_type: "classification", new_row_inference: true }), true);
  assert.equal(supportsNewRowPrediction({ task_type: "regression", new_row_inference: true }), true);
  assert.equal(supportsNewRowPrediction({ task_type: "clustering", new_row_inference: true }), false);
  assert.equal(supportsNewRowPrediction({ task_type: "classification", new_row_inference: false }), false);
  assert.equal(supportsNewRowPrediction({ task_type: "classification", new_row_inference: true, dependency_compatibility: "incompatible" }), false);
  assert.equal(supportsNewRowPrediction({ task_type: "classification", new_row_inference: true, dependency_compatibility: "unverified" }), true);
  // The supervised-task check keeps older API responses safe during rolling deploys.
  assert.equal(supportsNewRowPrediction({ task_type: "classification", new_row_inference: undefined }), true);
});

test("probability output is hidden when the registry says it is unsupported", () => {
  const response = {
    predictions: ["yes"],
    probabilities: [[0.1, 0.9]],
    class_labels: ["no", "yes"],
  };

  const result = formatPlaygroundResult(
    { task_type: "classification", probability_available: false },
    response,
  );

  assert.equal(result.kind, "classification");
  assert.equal(result.classProbabilities, null);
  assert.equal(
    formatPlaygroundResult(
      { task_type: "classification", probability_available: null },
      response,
    ).classProbabilities,
    null,
  );
});
