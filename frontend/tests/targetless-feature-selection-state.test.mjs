import assert from "node:assert/strict";
import test from "node:test";

import { buildAnomalyExecutionOptions } from "../src/features/agent-workspace/analysis-studio-anomaly-state.ts";
import { buildClusteringExecutionOptions } from "../src/features/agent-workspace/analysis-studio-clustering-state.ts";
import { buildCompositionOptions } from "../src/features/agent-workspace/analysis-studio-composition-state.ts";
import { buildDimensionalityReductionExecutionOptions } from "../src/features/agent-workspace/analysis-studio-dimensionality-reduction-state.ts";
import {
  DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT,
  TARGETLESS_FEATURE_SELECTION_METHODS,
  targetlessFeatureSelectionConfigFromDraft,
  validateTargetlessFeatureSelectionConfig,
} from "../src/features/agent-workspace/analysis-studio-targetless-feature-selection-state.ts";

const kmeans = {
  id: "clustering.kmeans",
  task_type: "clustering",
  training_operations: ["fit_predict"],
  new_row_operations: ["predict"],
  parameter_schemas: [
    { name: "n_clusters", value_type: "integer", minimum: 2, maximum: 100, allowed_values: [], allow_none: false },
  ],
};
const isolationForest = {
  id: "anomaly_detection.isolation_forest",
  task_type: "anomaly_detection",
  max_estimator_jobs: 2,
  parameter_schemas: [
    { name: "n_estimators", value_type: "integer", minimum: 10, maximum: 1000, allowed_values: [], allow_none: false },
  ],
};
const pca = {
  id: "dimensionality_reduction.pca",
  task_type: "dimensionality_reduction",
  training_operations: ["fit_transform"],
  new_row_operations: ["transform"],
  parameter_schemas: [
    { name: "n_components", value_type: "integer", minimum: 1, maximum: 10, allowed_values: [], allow_none: false },
  ],
};

const SUPERVISED_METHODS = [
  "mutual_information",
  "univariate_test",
  "chi2",
  "extra_trees",
  "l1_model",
  "rfe",
  "sfs",
];

test("only the two label-free methods exist for targetless selection", () => {
  assert.deepEqual([...TARGETLESS_FEATURE_SELECTION_METHODS], [
    "variance_filter",
    "correlation_filter",
  ]);
  for (const method of SUPERVISED_METHODS) {
    assert.equal(validateTargetlessFeatureSelectionConfig({ method }), null, method);
    assert.equal(
      targetlessFeatureSelectionConfigFromDraft({
        ...DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT,
        enabled: true,
        method,
      }),
      undefined,
      method,
    );
  }
});

test("draft conversion: disabled omits, enabled sends, invalid blocks", () => {
  assert.equal(
    targetlessFeatureSelectionConfigFromDraft(DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT),
    null,
  );
  assert.deepEqual(
    targetlessFeatureSelectionConfigFromDraft({
      enabled: true,
      method: "correlation_filter",
      threshold: "0.9",
      topK: "5",
      minFeatures: "2",
    }),
    { method: "correlation_filter", threshold: 0.9, top_k: 5, min_features: 2 },
  );
  assert.deepEqual(
    targetlessFeatureSelectionConfigFromDraft({
      enabled: true,
      method: "variance_filter",
      threshold: "",
      topK: "",
      minFeatures: "",
    }),
    { method: "variance_filter", threshold: 0, min_features: 1 },
  );
  for (const draft of [
    { enabled: true, method: "correlation_filter", threshold: "1.5", topK: "", minFeatures: "1" },
    { enabled: true, method: "variance_filter", threshold: "-1", topK: "", minFeatures: "1" },
    { enabled: true, method: "variance_filter", threshold: "0", topK: "0", minFeatures: "1" },
    { enabled: true, method: "variance_filter", threshold: "0", topK: "301", minFeatures: "1" },
    { enabled: true, method: "variance_filter", threshold: "0", topK: "2", minFeatures: "3" },
    { enabled: true, method: "variance_filter", threshold: "abc", topK: "", minFeatures: "1" },
  ]) {
    assert.equal(targetlessFeatureSelectionConfigFromDraft(draft), undefined, JSON.stringify(draft));
  }
});

test("runtime validation rejects extra keys and non-numeric parameters", () => {
  assert.equal(
    validateTargetlessFeatureSelectionConfig({ method: "variance_filter", alpha: 0.1 }),
    null,
  );
  assert.equal(
    validateTargetlessFeatureSelectionConfig({ method: "variance_filter", threshold: "0" }),
    null,
  );
  assert.equal(
    validateTargetlessFeatureSelectionConfig({ method: "variance_filter", top_k: 2.5 }),
    null,
  );
});

test("all four builders send feature_selection when enabled and omit it when disabled", () => {
  const selection = { method: "variance_filter", threshold: 0.01, top_k: 3, min_features: 1 };
  const expected = { method: "variance_filter", threshold: 0.01, top_k: 3, min_features: 1 };

  const clustering = buildClusteringExecutionOptions(
    kmeans, ["a", "b"], "", { n_clusters: "2" }, selection,
  );
  assert.deepEqual(clustering.feature_selection, expected);
  assert.equal(
    "feature_selection" in buildClusteringExecutionOptions(kmeans, ["a"], "", { n_clusters: "2" }, null),
    false,
  );

  const anomaly = buildAnomalyExecutionOptions(
    isolationForest, ["a", "b"], "", { type: "string", value: "" },
    { n_estimators: "100" }, selection,
  );
  assert.deepEqual(anomaly.feature_selection, expected);

  const reduction = buildDimensionalityReductionExecutionOptions(
    pca, ["a", "b"], { n_components: "2" }, "", selection,
  );
  assert.deepEqual(reduction.feature_selection, expected);

  const composition = buildCompositionOptions(
    "session-1", ["a", "b"], pca, { n_components: "2" },
    kmeans, { n_clusters: "2" }, "", undefined, 2000, selection,
  );
  assert.deepEqual(composition.feature_selection, expected);
  assert.equal(
    "feature_selection" in buildCompositionOptions(
      "session-1", ["a", "b"], pca, { n_components: "2" },
      kmeans, { n_clusters: "2" }, "",
    ),
    false,
  );
});

test("builders refuse supervised or invalid feature selection instead of sending it", () => {
  for (const method of SUPERVISED_METHODS) {
    const selection = { method, top_k: 2 };
    assert.equal(
      buildClusteringExecutionOptions(kmeans, ["a"], "", { n_clusters: "2" }, selection),
      null,
      method,
    );
    assert.equal(
      buildAnomalyExecutionOptions(
        isolationForest, ["a"], "", { type: "string", value: "" },
        { n_estimators: "100" }, selection,
      ),
      null,
      method,
    );
    assert.equal(
      buildDimensionalityReductionExecutionOptions(
        pca, ["a"], { n_components: "1" }, "", selection,
      ),
      null,
      method,
    );
    assert.equal(
      buildCompositionOptions(
        "session-1", ["a", "b"], pca, { n_components: "2" },
        kmeans, { n_clusters: "2" }, "", undefined, 2000, selection,
      ),
      null,
      method,
    );
  }
});
