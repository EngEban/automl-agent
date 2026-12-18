import assert from "node:assert/strict";
import test from "node:test";

import { availableModelOptions } from "../src/features/agent-workspace/model-catalog-state.ts";

const entry = (id, task_type, legacy_name) => ({ id, task_type, legacy_name });
const catalog = [
  entry("classification.decision_tree", "classification", "DecisionTree"),
  entry("classification.random_forest", "classification", "RandomForest"),
  entry("regression.decision_tree", "regression", "DecisionTree"),
  entry("regression.linear_regression", "regression", "LinearRegression"),
  entry("clustering.kmeans", "clustering", "KMeans"),
];

test("model options use backend task metadata and preserve every task-specific catalog ID", () => {
  assert.deepEqual(
    availableModelOptions(catalog, "classification").map(({ legacy_name }) => legacy_name),
    ["DecisionTree", "RandomForest"],
  );
  assert.deepEqual(
    availableModelOptions(catalog, "regression").map(({ legacy_name }) => legacy_name),
    ["DecisionTree", "LinearRegression"],
  );
  assert.deepEqual(
    availableModelOptions(catalog, "").map(({ id }) => id),
    [
      "classification.decision_tree",
      "classification.random_forest",
      "regression.decision_tree",
      "regression.linear_regression",
    ],
  );
});
