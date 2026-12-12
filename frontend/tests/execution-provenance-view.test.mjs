import assert from "node:assert/strict";
import test from "node:test";

import {
  effectiveConfigurationRows,
  executionOriginLabel,
} from "../src/features/agent-workspace/execution-provenance-view.ts";

const configuration = {
  session_id: "session-123",
  target_column: "label",
  task_type: "classification",
  task_type_source: "inferred",
  feature_selection: {
    method: "mutual_information",
    top_k: 8,
    min_features: 2,
  },
  preprocessing: {
    numeric_imputation: "median",
    numeric_missing_indicator: true,
    scaling: "standard",
  },
  model_selection: ["DecisionTree"],
  effective_training: {
    model_candidates: ["DecisionTree", "RandomForest"],
    cv_folds: 4,
    cv_scoring: "F1_Macro",
    tuning_enabled: true,
    tuning_trials: 5,
    test_size: 0.25,
    random_state: 13,
  },
  report_mode: "standard",
};

test("execution provenance labels all three server-selected origins", () => {
  assert.equal(executionOriginLabel("standard_manual"), "Standard AutoML · Manual");
  assert.equal(executionOriginLabel("standard_ai_assisted"), "Standard AutoML · AI-assisted");
  assert.equal(executionOriginLabel("agent"), "AI Agent");
});

test("effective configuration rows expose training and preprocessing settings", () => {
  const rows = Object.fromEntries(effectiveConfigurationRows(configuration).map(({ label, value }) => [label, value]));
  assert.equal(rows.Target, "label");
  assert.equal(rows.Task, "classification (inferred)");
  assert.equal(rows["Model candidates"], "DecisionTree, RandomForest");
  assert.equal(rows["Cross-validation"], "4 folds · F1_Macro");
  assert.equal(rows.Holdout, "25%");
  assert.equal(rows["Random seed"], "13");
  assert.equal(rows["Hyperparameter tuning"], "Enabled · 5 trials");
  assert.equal(rows["Feature selection"], "mutual_information · top 8 · minimum 2");
  assert.equal(rows["Numeric imputation"], "median");
  assert.equal(rows.Scaling, "standard");
});
