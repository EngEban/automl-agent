import assert from "node:assert/strict";
import test from "node:test";

import {
  analysisTaskLabel,
  analysisTargetLabel,
  buildAdvancedAnalysisOptions,
  buildSimpleAnalysisPrompt,
  featureSelectionConfigFromDraft,
  preprocessingConfigFromDraft,
  preprocessingSummaryLabel,
  validatePreprocessingDraft,
  validateFeatureSelectionDraft,
  validateTrainingControlsDraft,
} from "../src/features/agent-workspace/analysis-studio-state.ts";

const baseFeatureSelection = {
  enabled: true,
  method: "mutual_information",
  topK: "20",
  minimum: "1",
  threshold: "0.95",
  trees: "50",
};

test("feature-selection drafts validate into backend-shaped options", () => {
  assert.equal(validateFeatureSelectionDraft(baseFeatureSelection), "");
  assert.deepEqual(featureSelectionConfigFromDraft(baseFeatureSelection), {
    method: "mutual_information",
    top_k: 20,
    min_features: 1,
  });
  assert.match(validateFeatureSelectionDraft({ ...baseFeatureSelection, minimum: "21" }), /minimum at or below/i);
  assert.equal(featureSelectionConfigFromDraft({ ...baseFeatureSelection, minimum: "21" }), undefined);
});

test("automatic tuning leaves the backend's existing dataset-size policy unchanged", () => {
  const options = buildAdvancedAnalysisOptions({
    targetColumn: "",
    taskType: "",
    featureSelection: { ...baseFeatureSelection, enabled: false },
    trainingControls: {
      modelSelection: [],
      cvFolds: "",
      cvScoring: "",
      tuningEnabled: null,
      tuningTrials: "10",
    },
    preprocessing: {
      numericImputation: "automatic",
      numericFillValue: "0",
      numericMissingIndicator: false,
      categoricalImputation: "automatic",
      categoricalFillValue: "__MISSING__",
      categoricalMissingIndicator: false,
      scaling: "automatic",
      categoricalUnknownHandling: "automatic",
      rareThreshold: "",
      maxCategories: "",
    },
  });
  assert.deepEqual(options, {});
});

test("explicit model selection is not capped at the old five-model shortlist", () => {
  assert.equal(validateTrainingControlsDraft({
    modelSelection: [
      "LogisticRegression",
      "DecisionTree",
      "RandomForest",
      "HistGradientBoosting",
      "GradientBoosting",
      "classification.svc",
    ],
    cvFolds: "",
    cvScoring: "",
    tuningEnabled: null,
    tuningTrials: "",
  }), "");
});

test("Advanced payload preserves explicit target, task, and selector settings", () => {
  assert.deepEqual(buildAdvancedAnalysisOptions({
    targetColumn: " Churn ",
    taskType: "classification",
    featureSelection: baseFeatureSelection,
  }), {
    target_column: "Churn",
    task_type: "classification",
    feature_selection: {
      method: "mutual_information",
      top_k: 20,
      min_features: 1,
    },
  });
});

test("Advanced payload carries structured model, CV, and Optuna controls", () => {
  const trainingControls = {
    modelSelection: ["RandomForest", "DecisionTree"],
    cvFolds: "4",
    cvScoring: "F1_Macro",
    tuningEnabled: true,
    tuningTrials: "6",
  };
  assert.equal(validateTrainingControlsDraft(trainingControls), "");
  assert.deepEqual(buildAdvancedAnalysisOptions({
    targetColumn: "label",
    taskType: "classification",
    featureSelection: { ...baseFeatureSelection, enabled: false },
    trainingControls,
  }), {
    target_column: "label",
    task_type: "classification",
    model_selection: ["RandomForest", "DecisionTree"],
    cv_folds: 4,
    cv_scoring: "F1_Macro",
    tuning_enabled: true,
    tuning_trials: 6,
  });
  assert.match(validateTrainingControlsDraft({ ...trainingControls, tuningTrials: "11" }), /1 to 10/);
});

test("Advanced payload carries supported preprocessing overrides and summarizes them", () => {
  const preprocessing = {
    numericImputation: "constant",
    numericFillValue: "0",
    numericMissingIndicator: true,
    categoricalImputation: "constant",
    categoricalFillValue: "__MISSING__",
    categoricalMissingIndicator: false,
    scaling: "none",
    categoricalUnknownHandling: "ignore",
    rareThreshold: "0.1",
    maxCategories: "20",
  };
  assert.equal(validatePreprocessingDraft(preprocessing), "");
  assert.deepEqual(preprocessingConfigFromDraft(preprocessing), {
    numeric_imputation: "constant",
    numeric_fill_value: 0,
    numeric_missing_indicator: true,
    categorical_imputation: "constant",
    categorical_fill_value: "__MISSING__",
    scaling: "none",
    categorical_unknown_handling: "ignore",
    rare_threshold: 0.1,
    max_categories: 20,
  });
  assert.deepEqual(buildAdvancedAnalysisOptions({
    targetColumn: "label",
    taskType: "classification",
    featureSelection: { ...baseFeatureSelection, enabled: false },
    preprocessing,
  }).preprocessing, preprocessingConfigFromDraft(preprocessing));
  assert.match(preprocessingSummaryLabel(preprocessing), /numeric constant/);
  assert.match(preprocessingSummaryLabel(preprocessing), /scaling none/);
  assert.match(validatePreprocessingDraft({ ...preprocessing, maxCategories: "1" }), /2 to 500/);
  assert.match(validatePreprocessingDraft({ ...preprocessing, categoricalFillValue: "" }), /categorical fill value/i);
});

test("Simple guided prompt carries explicit choices without unsupported payload fields", () => {
  const prompt = buildSimpleAnalysisPrompt({ targetColumn: "Churn", taskType: "classification" });
  assert.match(prompt, /target column is "Churn"/i);
  assert.match(prompt, /classification task/i);
  assert.equal(analysisTargetLabel(""), "Automatic selection (must be unambiguous)");
  assert.equal(analysisTaskLabel(""), "Automatic Task 07 inference");
});
