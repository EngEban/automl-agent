import test from "node:test";
import assert from "node:assert/strict";
import {
  historyErrorCodeFrom,
  historyErrorMessage,
  historyOperationLabel,
  historyOperationStatus,
  historyResultFromPlayground,
  historyStatusLabel,
} from "../src/features/models/prediction-history-state.ts";

test("single and comparison history preserve classification labels and aligned probabilities", () => {
  assert.deepEqual(historyResultFromPlayground({
    kind: "classification",
    label: "yes",
    classProbabilities: [
      { label: "no", identity: "string:no", probability: 0.15, predicted: false },
      { label: "yes", identity: "string:yes", probability: 0.85, predicted: true },
    ],
  }), {
    prediction: "yes",
    class_labels: ["no", "yes"],
    probabilities: [0.15, 0.85],
  });
});

test("history result mapping preserves regression precision and omits unavailable probabilities", () => {
  assert.deepEqual(historyResultFromPlayground({ kind: "regression", value: 0.123456789012345 }), {
    prediction: 0.123456789012345,
  });
  assert.deepEqual(historyResultFromPlayground({
    kind: "classification",
    label: "customer value",
    classProbabilities: null,
  }), { prediction: "customer value" });
  assert.equal(historyResultFromPlayground({ kind: "invalid", message: "no output" }), null);
});

test("history status reflects all-success, mixed, failed, and cancelled comparison outcomes", () => {
  assert.equal(historyOperationStatus(["success", "success"]), "success");
  assert.equal(historyOperationStatus(["failed", "failed"]), "failed");
  assert.equal(historyOperationStatus(["success", "failed"]), "partial");
  assert.equal(historyOperationStatus(["success", "cancelled"]), "partial");
  assert.equal(historyOperationStatus(["cancelled", "cancelled"]), "partial");
});

test("history stores safe error categories and human-readable operation labels", () => {
  assert.equal(historyErrorCodeFrom({ name: "ApiError", status: 409 }), "model_unavailable");
  assert.equal(historyErrorCodeFrom({ name: "ApiError", status: 422 }), "invalid_input");
  assert.equal(historyErrorCodeFrom(new Error("secret filesystem path")), "prediction_failed");
  assert.equal(historyErrorMessage("prediction_failed"), "The prediction request could not be completed.");
  assert.equal(historyOperationLabel("comparison"), "Model Comparison");
  assert.equal(historyStatusLabel("partial"), "Partial");
});
