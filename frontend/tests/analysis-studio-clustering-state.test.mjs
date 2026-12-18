import assert from "node:assert/strict";
import test from "node:test";

import { buildClusteringExecutionOptions } from "../src/features/agent-workspace/analysis-studio-clustering-state.ts";

const kmeans = {
  id: "clustering.kmeans",
  task_type: "clustering",
  parameter_schemas: [
    { name: "n_clusters", value_type: "integer", minimum: 2, maximum: 100, allowed_values: [], allow_none: false },
    { name: "init", value_type: "string", minimum: null, maximum: null, allowed_values: ["k-means++", "random"], allow_none: false },
    { name: "random_state", value_type: "integer", minimum: 0, maximum: 2147483647, allowed_values: [], allow_none: true },
  ],
};

test("clustering request preserves catalog ID, exact feature order, and excludes evaluation label", () => {
  assert.deepEqual(buildClusteringExecutionOptions(kmeans, ["income", "age"], "segment", {
    n_clusters: "3",
    init: "random",
    random_state: "7",
  }), {
    operation_kind: "targetless",
    task_type: "clustering",
    estimator_id: "clustering.kmeans",
    feature_columns: ["income", "age"],
    evaluation_target_column: "segment",
    estimator_parameters: { n_clusters: 3, init: "random", random_state: 7 },
  });
});

test("clustering request rejects implicit task IDs, invalid features, and out-of-schema parameters", () => {
  assert.equal(buildClusteringExecutionOptions({ ...kmeans, id: "classification.kmeans" }, ["age"], "", { n_clusters: "3", init: "random" }), null);
  assert.equal(buildClusteringExecutionOptions(kmeans, [], "", { n_clusters: "3", init: "random" }), null);
  assert.equal(buildClusteringExecutionOptions(kmeans, ["age", "age"], "", { n_clusters: "3", init: "random" }), null);
  assert.equal(buildClusteringExecutionOptions(kmeans, ["age"], "age", { n_clusters: "3", init: "random" }), null);
  assert.equal(buildClusteringExecutionOptions(kmeans, ["age"], "", { n_clusters: "1", init: "random" }), null);
  assert.equal(buildClusteringExecutionOptions(kmeans, ["age"], "", { n_clusters: "3", init: "random", unvalidated: "x" }), null);
});
