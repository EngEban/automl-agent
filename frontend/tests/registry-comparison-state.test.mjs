import assert from "node:assert/strict";
import test from "node:test";

import {
  formatRegistryComparisonMetric,
  registryComparisonCompatibility,
  registryEvaluationContextKey,
  registryEvaluationContextsMatch,
  registryEvaluationMetrics,
  registryMetricNames,
  removeRegistryComparisonSelection,
  toggleRegistryComparisonSelection,
} from "../src/features/models/registry-comparison-state.ts";

function item(overrides = {}) {
  return {
    id: "version-1",
    model_name: "RandomForest",
    version: 1,
    session_id: "dataset-1",
    dataset_name: "Climate data",
    task_type: "classification",
    target_column: "label",
    ...overrides,
  };
}

function detail(overrides = {}) {
  const base = item();
  return {
    ...base,
    metrics: {
      evaluation: {
        available: true,
        method: "stratified_holdout",
        test_size: 0.2,
        test_rows: 20,
        random_state: 42,
        metrics: { Accuracy: 0.91, F1_Weighted: 0.89 },
      },
      final_test_metrics: { Accuracy: 0.91, F1_Weighted: 0.89 },
      results: [{ model: "RandomForest", Accuracy: 0.88, F1_Weighted: 0.86 }],
      selection_metric: "F1_Weighted",
      cv_selection_score: 0.86,
    },
    training_configuration: {
      training_controls: { cv_folds: 5, cv_scoring: "F1_Weighted" },
      preprocessing_config: { scaling: "standard" },
    },
    hyperparameters: { n_estimators: 50 },
    ...overrides,
  };
}

test("registry comparison selects and removes multiple distinct versions", () => {
  const first = item();
  const second = item({ id: "version-2", version: 2 });
  const selected = toggleRegistryComparisonSelection([], first);
  const both = toggleRegistryComparisonSelection(selected, second);

  assert.deepEqual(both.map((model) => model.id), ["version-1", "version-2"]);
  assert.deepEqual(toggleRegistryComparisonSelection(both, first).map((model) => model.id), ["version-2"]);
  assert.deepEqual(removeRegistryComparisonSelection(both, "version-1").map((model) => model.id), ["version-2"]);
});

test("comparison compatibility rejects different tasks and targets and identifies dataset changes", () => {
  const compatible = registryComparisonCompatibility([
    item(),
    item({ id: "version-2", version: 2 }),
  ]);
  assert.deepEqual(compatible, {
    enoughModels: true,
    taskAndTargetMatch: true,
    datasetIdentityMatches: true,
  });

  assert.equal(registryComparisonCompatibility([
    item(),
    item({ id: "version-2", task_type: "regression" }),
  ]).taskAndTargetMatch, false);
  assert.equal(registryComparisonCompatibility([
    item(),
    item({ id: "version-2", target_column: "other_label" }),
  ]).taskAndTargetMatch, false);
  assert.equal(registryComparisonCompatibility([
    item(),
    item({ id: "version-2", session_id: "dataset-2", dataset_name: "Other data" }),
  ]).datasetIdentityMatches, false);
});

test("holdout and cross-validation values remain separate and preserve zero and precision", () => {
  const model = detail({
    metrics: {
      evaluation: {
        available: true,
        method: "stratified_holdout",
        test_size: 0.2,
        test_rows: 20,
        random_state: 42,
        metrics: {
          Accuracy: 0,
          F1_Weighted: 0.1234567890123,
          R2: 99,
          Precision: null,
        },
      },
      final_test_metrics: { Accuracy: 0 },
      results: [
        { model: "AnotherModel", Accuracy: 0.99 },
        { model: "RandomForest", Accuracy: 0, F1_Weighted: 0.75 },
      ],
      selection_metric: "F1_Weighted",
      cv_selection_score: 0.75,
    },
  });

  assert.deepEqual(registryEvaluationMetrics(model, "holdout"), {
    Accuracy: 0,
    F1_Weighted: 0.1234567890123,
  });
  assert.deepEqual(registryEvaluationMetrics(model, "cross_validation"), {
    Accuracy: 0,
    F1_Weighted: 0.75,
  });
  assert.deepEqual(registryMetricNames([model], "holdout"), ["Accuracy", "F1_Weighted"]);
  assert.equal(formatRegistryComparisonMetric(0), "0");
  assert.equal(formatRegistryComparisonMetric(0.1234567890123), "0.1234567890123");
  assert.equal(formatRegistryComparisonMetric(undefined), "Not recorded");
});

test("evaluation context checks keep holdout and cross-validation comparisons distinct", () => {
  const first = detail();
  const sameContext = detail({ id: "version-2", version: 2 });
  const differentHoldout = detail({
    id: "version-3",
    metrics: {
      evaluation: {
        available: true,
        method: "stratified_holdout",
        test_size: 0.3,
        test_rows: 30,
        random_state: 7,
        metrics: { Accuracy: 0.93 },
      },
      results: [{ model: "RandomForest", Accuracy: 0.9 }],
    },
  });

  assert.ok(registryEvaluationContextKey(first, "holdout"));
  assert.ok(registryEvaluationContextKey(first, "cross_validation"));
  assert.equal(registryEvaluationContextsMatch([first, sameContext], "holdout"), true);
  assert.equal(registryEvaluationContextsMatch([first, sameContext], "cross_validation"), true);
  assert.equal(registryEvaluationContextsMatch([first, differentHoldout], "holdout"), false);
  assert.equal(registryEvaluationContextsMatch([first, differentHoldout], "cross_validation"), false);
});

test("missing metrics and incomplete evaluation context stay unavailable", () => {
  const missing = detail({
    metrics: {
      evaluation: { available: false, metrics: {} },
      results: [],
    },
    training_configuration: {},
  });
  assert.deepEqual(registryEvaluationMetrics(missing, "holdout"), {});
  assert.deepEqual(registryEvaluationMetrics(missing, "cross_validation"), {});
  assert.equal(registryEvaluationContextKey(missing, "holdout"), null);
  assert.equal(registryEvaluationContextsMatch([missing, missing], "cross_validation"), false);
});


test("image registry comparison uses image evaluation and class context", () => {
  const image = (overrides = {}) => detail({
    modality: "image",
    task_type: "image_classification",
    target_column: null,
    image_architecture: "resnet18",
    image_class_names: ["cats", "dogs"],
    image_config: {
      dataset_fingerprint: "a".repeat(64),
      seed: 42,
      splits: { train_ratio: 0.7, val_ratio: 0.15, test_ratio: 0.15, seed: 42 },
    },
    image_evaluation: {
      evaluated_on: "test",
      sample_count: 20,
      class_names: ["cats", "dogs"],
      accuracy: 0.9,
      macro_precision: 0.88,
      macro_recall: 0.87,
      macro_f1: 0.875,
      weighted_f1: 0.89,
      roc_auc: 0.95,
      pr_auc: 0.94,
    },
    ...overrides,
  });
  const first = image();
  const second = image({ id: "version-2", version: 2 });
  assert.equal(registryComparisonCompatibility([first, second]).taskAndTargetMatch, true);
  assert.deepEqual(registryEvaluationMetrics(first, "holdout"), {
    Accuracy: 0.9,
    Precision: 0.88,
    Recall: 0.87,
    F1_Weighted: 0.89,
    F1_Macro: 0.875,
    ROC_AUC: 0.95,
    PR_AUC: 0.94,
  });
  assert.equal(registryEvaluationContextsMatch([first, second], "holdout"), true);
  assert.equal(registryComparisonCompatibility([
    first,
    image({ id: "version-3", image_class_names: ["dogs", "cats"] }),
  ]).taskAndTargetMatch, false);
});
