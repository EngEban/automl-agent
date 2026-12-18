import assert from "node:assert/strict";
import test from "node:test";

import {
  emptyPlaygroundValues,
  formatPlaygroundResult,
  formatRegressionPrediction,
  getFeatureInputFields,
  isCurrentPlaygroundRequest,
  modelSelectionLabel,
  playgroundFailureMessage,
  PredictionSubmissionGate,
  validatePlaygroundInput,
} from "../src/features/models/model-playground-state.ts";
import {
  ApiCancelledError,
  ApiError,
  ApiNetworkError,
  ApiTimeoutError,
} from "../src/lib/api/errors.ts";

const schema = {
  amount: "float64",
  count: "int64",
  segment: "object",
  active: "bool",
  occurred_at: "datetime64[ns]",
};

test("model selection labels the exact registered model version and task", () => {
  assert.equal(modelSelectionLabel({ model_name: "Forest", version: 3, task_type: "classification" }), "Forest · v3 · classification");
});

test("dynamic feature form supports schema-backed numeric, boolean, categorical, and date fields", () => {
  const form = getFeatureInputFields(schema);
  assert.equal(form.supported, true);
  assert.deepEqual(form.fields.map(({ name, kind }) => [name, kind]), [
    ["amount", "number"],
    ["count", "number"],
    ["segment", "text"],
    ["active", "boolean"],
    ["occurred_at", "date_text"],
  ]);
  assert.match(form.fields.find(({ name }) => name === "segment").hint, /categories are not enumerated/);
  assert.equal(getFeatureInputFields({ code: "complex128" }).supported, false);
  assert.equal(getFeatureInputFields({}).supported, false);
});

test("fitted date-like object metadata selects a hinted date text input without changing ordinary text", () => {
  const metadata = { event_date: { logical_type: "date_like" } };
  const form = getFeatureInputFields({ event_date: "object", description: "object" }, metadata);
  assert.equal(form.fields.find(({ name }) => name === "event_date").kind, "date_text");
  assert.match(form.fields.find(({ name }) => name === "event_date").hint, /valid date or timestamp/);
  assert.equal(form.fields.find(({ name }) => name === "description").kind, "text");

  const legacy = getFeatureInputFields({ event_date: "object" });
  assert.equal(legacy.fields[0].kind, "text");
});

test("input validation converts supported values and missing fields without inventing defaults", () => {
  const values = {
    amount: "12.5",
    count: "4",
    segment: "  west  ",
    active: "false",
    occurred_at: "2026-04-12T09:30:00Z",
  };
  const valid = validatePlaygroundInput(schema, values);
  assert.equal(valid.ok, true);
  assert.deepEqual({ ...valid.record }, {
    amount: 12.5,
    count: 4,
    segment: "west",
    active: false,
    occurred_at: "2026-04-12T09:30:00Z",
  });
  assert.deepEqual({ ...validatePlaygroundInput(schema, emptyPlaygroundValues(schema)).record }, {
    amount: null,
    count: null,
    segment: null,
    active: null,
    occurred_at: null,
  });
});

test("input validation rejects non-finite, underflowed, fractional integer, unsafe, and unexpected values", () => {
  for (const amount of ["NaN", "Infinity", "-Infinity", "1e999", "1e-999"]) {
    assert.equal(validatePlaygroundInput(schema, { ...emptyPlaygroundValues(schema), amount }).ok, false, amount);
  }
  assert.equal(validatePlaygroundInput(schema, { ...emptyPlaygroundValues(schema), count: "1.5" }).ok, false);
  assert.equal(validatePlaygroundInput(schema, { ...emptyPlaygroundValues(schema), count: "9007199254740992" }).ok, false);
  assert.equal(validatePlaygroundInput(schema, { ...emptyPlaygroundValues(schema), unexpected: "value" }).ok, false);
  assert.equal(validatePlaygroundInput(schema, { ...emptyPlaygroundValues(schema), segment: "x".repeat(4097) }).ok, false);
});

test("classification maps every probability to its returned class label", () => {
  const classification = formatPlaygroundResult(
    { task_type: "classification", probability_available: true },
    {
      predictions: ["approved"],
      class_labels: ["rejected", "approved"],
      probabilities: [[0.125, 0.875]],
      confidences: [0.875],
    },
  );
  assert.deepEqual(classification, {
    kind: "classification",
    label: "approved",
    classProbabilities: [
      { label: "rejected", identity: "string:rejected", probability: 0.125, predicted: false },
      { label: "approved", identity: "string:approved", probability: 0.875, predicted: true },
    ],
  });
});

test("classification does not invent confidence when probability labels or values are missing", () => {
  assert.deepEqual(formatPlaygroundResult(
    { task_type: "classification", probability_available: true },
    { predictions: ["approved"], confidences: [0.875] },
  ), { kind: "classification", label: "approved", classProbabilities: null });
  assert.deepEqual(formatPlaygroundResult(
    { task_type: "classification", probability_available: true },
    { predictions: ["approved"], probabilities: [[0.4, 0.6]] },
  ), { kind: "classification", label: "approved", classProbabilities: null });
  assert.deepEqual(formatPlaygroundResult(
    { task_type: "classification", probability_available: true },
    { predictions: ["approved"], class_labels: ["approved", "rejected"] },
  ), { kind: "classification", label: "approved", classProbabilities: null });
});

test("classification preserves backend probability column ordering and rejects malformed rows", () => {
  const result = formatPlaygroundResult(
    { task_type: "classification", probability_available: true },
    {
      predictions: ["approved"],
      class_labels: ["zebra", "approved", "amber"],
      probabilities: [[0.2, 0.5, 0.3]],
    },
  );
  assert.deepEqual(result.classProbabilities?.map(({ label, predicted }) => [label, predicted]), [
    ["zebra", false], ["approved", true], ["amber", false],
  ]);
  assert.equal(formatPlaygroundResult(
    { task_type: "classification", probability_available: true },
    { predictions: ["yes"], class_labels: ["yes", "no"], probabilities: [[0.2]] },
  ).kind, "classification");
  assert.deepEqual(formatPlaygroundResult(
    { task_type: "classification", probability_available: true },
    { predictions: ["yes"], class_labels: ["yes", "no"], probabilities: [[0.2, 0.2]] },
  ), { kind: "classification", label: "yes", classProbabilities: null });
});

test("regression preserves the returned numeric value and its display precision", () => {
  const value = 0.12345678901234566;
  assert.deepEqual(formatPlaygroundResult(
    { task_type: "regression" },
    { predictions: [value] },
  ), { kind: "regression", value });
  assert.equal(formatRegressionPrediction(value), value.toString());
  assert.equal(formatRegressionPrediction(-0), "-0");
  assert.equal(formatPlaygroundResult({ task_type: "regression" }, { predictions: ["6.25"] }).kind, "invalid");
  assert.equal(formatPlaygroundResult({ task_type: "classification" }, {}).kind, "invalid");
});

test("submission gate prevents duplicate requests and can be released for retry or reset", () => {
  const gate = new PredictionSubmissionGate();
  assert.equal(gate.tryStart(), true);
  assert.equal(gate.isActive(), true);
  assert.equal(gate.tryStart(), false);
  gate.release();
  assert.equal(gate.isActive(), false);
  assert.equal(gate.tryStart(), true);
});

test("cancellation and stale responses are distinct from network, timeout, and unavailable-model errors", () => {
  assert.equal(playgroundFailureMessage(new ApiCancelledError()), "");
  assert.match(playgroundFailureMessage(new ApiNetworkError()), /connection/);
  assert.match(playgroundFailureMessage(new ApiTimeoutError(30_000)), /too long/);
  assert.match(playgroundFailureMessage(new ApiError("safe", 409, {})), /artifact is unavailable/);
  assert.match(playgroundFailureMessage(new ApiError("safe", 422, {})), /input does not match/);
  assert.match(playgroundFailureMessage(new ApiError("safe", 500, {})), /service could not complete/);
  assert.equal(isCurrentPlaygroundRequest(true, 4, 4, "model-a", "model-a"), true);
  assert.equal(isCurrentPlaygroundRequest(true, 3, 4, "model-a", "model-a"), false);
  assert.equal(isCurrentPlaygroundRequest(true, 4, 4, "model-a", "model-b"), false);
  assert.equal(isCurrentPlaygroundRequest(false, 4, 4, "model-a", "model-a"), false);
});

test("reset values clear every schema-backed field", () => {
  assert.deepEqual(emptyPlaygroundValues({ amount: "float64", active: "bool" }), { amount: "", active: "" });
});
