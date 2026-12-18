import assert from "node:assert/strict";
import test from "node:test";

import { parseAnomalyScoringInput, supportedAnomalyScoreMethods } from "../src/features/models/anomaly-scoring-state.ts";

function artifact({ novelty = null, operations = ["predict", "decision_function", "score_samples"] } = {}) {
  return {
    artifact_kind: "fitted_model",
    task_type: "anomaly_detection",
    dependency_compatibility: "verified",
    supported_operations: ["fit", "fit_predict", ...operations],
    new_row_operations: operations,
    anomaly_output_contract: {
      novelty,
      raw_score_directions: { score_samples: "lower_is_more_anomalous", decision_function: "lower_is_more_anomalous" },
    },
  };
}

test("Playground only exposes manifest-declared anomaly score methods", () => {
  assert.deepEqual(supportedAnomalyScoreMethods(artifact()), ["score_samples", "decision_function"]);
  assert.deepEqual(supportedAnomalyScoreMethods(artifact({ novelty: false, operations: [] })), []);
  assert.deepEqual(supportedAnomalyScoreMethods(artifact({ operations: ["predict", "score_samples"] })), ["score_samples"]);
  assert.deepEqual(supportedAnomalyScoreMethods({ ...artifact(), dependency_compatibility: "incompatible" }), []);
});

test("anomaly records require exact keys, finite scalar values, and bounded row counts", () => {
  assert.deepEqual(parseAnomalyScoringInput('[{"amount": 3, "region": "N"}]', ["region", "amount"]), {
    ok: true,
    records: [{ region: "N", amount: 3 }],
  });
  assert.equal(parseAnomalyScoringInput('[{"amount":3,"region":"N","extra":1}]', ["amount", "region"]).ok, false);
  assert.equal(parseAnomalyScoringInput('[{"amount":1e999,"region":"N"}]', ["amount", "region"]).ok, false);
  assert.equal(parseAnomalyScoringInput("[]", ["amount"]).ok, false);
});
