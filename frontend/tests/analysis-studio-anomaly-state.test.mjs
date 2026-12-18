import assert from "node:assert/strict";
import test from "node:test";

import { buildAnomalyExecutionOptions } from "../src/features/agent-workspace/analysis-studio-anomaly-state.ts";

const isolationForest = {
  id: "anomaly_detection.isolation_forest",
  task_type: "anomaly_detection",
  max_estimator_jobs: 2,
  parameter_schemas: [
    { name: "n_estimators", value_type: "integer", minimum: 10, maximum: 1000, allowed_values: [], allow_none: false },
    { name: "contamination", value_type: "number_or_auto", minimum: 0.000001, maximum: 0.5, allowed_values: ["auto"], allow_none: false },
    { name: "n_jobs", value_type: "integer", minimum: 1, maximum: 8, allowed_values: [], allow_none: false },
  ],
};

test("anomaly request preserves feature order and requires explicit evaluation mapping", () => {
  const defaults = { n_estimators: "100", contamination: "auto", n_jobs: "2" };
  assert.equal(buildAnomalyExecutionOptions(isolationForest, ["amount", "age"], "label", { type: "string", value: "" }, defaults), null);
  assert.deepEqual(buildAnomalyExecutionOptions(isolationForest, ["amount", "age"], "label", { type: "number", value: "1" }, defaults), {
    operation_kind: "targetless",
    task_type: "anomaly_detection",
    estimator_id: "anomaly_detection.isolation_forest",
    feature_columns: ["amount", "age"],
    evaluation_target_column: "label",
    evaluation_anomaly_label_value: 1,
    estimator_parameters: { n_estimators: 100, contamination: "auto", n_jobs: 2 },
  });
});

test("anomaly request rejects features that contain the evaluation label and server-excessive jobs", () => {
  assert.equal(buildAnomalyExecutionOptions(isolationForest, ["amount", "label"], "label", { type: "string", value: "outlier" }, { n_estimators: "100", contamination: "auto", n_jobs: "2" }), null);
  assert.equal(buildAnomalyExecutionOptions(isolationForest, ["amount"], "", { type: "string", value: "" }, { n_estimators: "100", contamination: "auto", n_jobs: "3" }), null);
});

test("LOF payload carries explicit novelty mode without advertising unsupported outputs", () => {
  const lof = {
    id: "anomaly_detection.local_outlier_factor",
    task_type: "anomaly_detection",
    parameter_schemas: [
      { name: "n_neighbors", value_type: "integer", minimum: 1, maximum: 5000, allowed_values: [], allow_none: false },
      { name: "novelty", value_type: "boolean", minimum: null, maximum: null, allowed_values: [], allow_none: false },
    ],
  };
  assert.deepEqual(buildAnomalyExecutionOptions(lof, ["x", "y"], "", { type: "string", value: "" }, { n_neighbors: "10", novelty: "false" }), {
    operation_kind: "targetless",
    task_type: "anomaly_detection",
    estimator_id: lof.id,
    feature_columns: ["x", "y"],
    estimator_parameters: { n_neighbors: 10, novelty: false },
  });
});
