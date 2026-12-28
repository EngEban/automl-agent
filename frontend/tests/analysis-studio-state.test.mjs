import assert from "node:assert/strict";
import test from "node:test";

import {
  analysisModeForOptions,
  analysisTaskLabel,
  analysisTargetLabel,
  buildAdvancedAnalysisOptions,
  buildSimpleAnalysisPrompt,
  estimateSfsFitCost,
  featureSelectionConfigFromDraft,
  featureSelectionMethodForTask,
  preprocessingConfigFromDraft,
  preprocessingSummaryLabel,
  resolvedTaskType,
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
  direction: "forward",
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

const chi2Draft = { ...baseFeatureSelection, method: "chi2", topK: "3", minimum: "1" };

test("chi-square stays available for classification and unresolved tasks", () => {
  assert.equal(validateFeatureSelectionDraft(chi2Draft, "classification"), "");
  assert.deepEqual(featureSelectionConfigFromDraft(chi2Draft, "classification"), {
    method: "chi2",
    top_k: 3,
    min_features: 1,
  });
  assert.equal(validateFeatureSelectionDraft(chi2Draft, ""), "");
  assert.deepEqual(featureSelectionConfigFromDraft(chi2Draft), {
    method: "chi2",
    top_k: 3,
    min_features: 1,
  });
  const options = buildAdvancedAnalysisOptions({ targetColumn: "", taskType: "", featureSelection: chi2Draft });
  assert.deepEqual(options.feature_selection, { method: "chi2", top_k: 3, min_features: 1 });
});

test("chi-square is rejected for regression before submission", () => {
  assert.match(validateFeatureSelectionDraft(chi2Draft, "regression"), /classification tasks only/i);
  assert.equal(featureSelectionConfigFromDraft(chi2Draft, "regression"), undefined);
  const options = buildAdvancedAnalysisOptions({
    targetColumn: "",
    taskType: "regression",
    featureSelection: chi2Draft,
  });
  assert.equal("feature_selection" in options, false);
  assert.equal(options.task_type, "regression");
});

test("switching to regression replaces a stale chi-square selection", () => {
  assert.equal(featureSelectionMethodForTask("chi2", "regression"), "mutual_information");
  assert.equal(featureSelectionMethodForTask("chi2", "classification"), "chi2");
  assert.equal(featureSelectionMethodForTask("chi2", ""), "chi2");
  assert.equal(featureSelectionMethodForTask("extra_trees", "regression"), "extra_trees");
  assert.equal(featureSelectionMethodForTask("variance_filter", "regression"), "variance_filter");
});

test("resolved task type never assumes a task the user and session did not state", () => {
  assert.equal(resolvedTaskType("", "regression"), "regression");
  assert.equal(resolvedTaskType("", "classification"), "classification");
  assert.equal(resolvedTaskType("classification", "regression"), "classification");
  assert.equal(resolvedTaskType("", "clustering"), "");
  assert.equal(resolvedTaskType("", null), "");
  assert.equal(resolvedTaskType("", undefined), "");
});

const l1Draft = {
  ...baseFeatureSelection,
  method: "l1_model",
  alpha: "",
  cValue: "",
  maxIter: "",
};

test("L1 drafts validate regularization bounds and accept blank automatic defaults", () => {
  assert.equal(validateFeatureSelectionDraft(l1Draft, "regression"), "");
  assert.equal(validateFeatureSelectionDraft(l1Draft, "classification"), "");
  assert.equal(validateFeatureSelectionDraft(l1Draft, ""), "");
  assert.match(validateFeatureSelectionDraft({ ...l1Draft, alpha: "0" }, "regression"), /greater than 0/);
  assert.match(validateFeatureSelectionDraft({ ...l1Draft, alpha: "1001" }, "regression"), /at most 1000/);
  assert.match(validateFeatureSelectionDraft({ ...l1Draft, cValue: "-1" }, "classification"), /greater than 0/);
  assert.match(validateFeatureSelectionDraft({ ...l1Draft, maxIter: "50" }, "classification"), /100 to 20000/);
  assert.match(validateFeatureSelectionDraft({ ...l1Draft, maxIter: "20001" }, ""), /100 to 20000/);
  assert.equal(validateFeatureSelectionDraft({ ...l1Draft, alpha: "0.05", maxIter: "100" }, "regression"), "");
});

test("L1 payloads stay task-appropriate and never assume an unresolved task", () => {
  assert.deepEqual(featureSelectionConfigFromDraft(l1Draft, "regression"), {
    method: "l1_model",
    min_features: 1,
    top_k: 20,
  });
  assert.deepEqual(featureSelectionConfigFromDraft(
    { ...l1Draft, alpha: "0.05", cValue: "2", maxIter: "900" },
    "regression",
  ), {
    method: "l1_model",
    min_features: 1,
    top_k: 20,
    alpha: 0.05,
    max_iter: 900,
  });
  assert.deepEqual(featureSelectionConfigFromDraft(
    { ...l1Draft, alpha: "0.05", cValue: "2", maxIter: "900" },
    "classification",
  ), {
    method: "l1_model",
    min_features: 1,
    top_k: 20,
    C: 2,
    max_iter: 900,
  });
  assert.deepEqual(featureSelectionConfigFromDraft(
    { ...l1Draft, alpha: "0.05", cValue: "2" },
    "",
  ), {
    method: "l1_model",
    min_features: 1,
    top_k: 20,
  });
});

test("L1 stays available for every resolved task and Advanced payloads carry it", () => {
  assert.equal(featureSelectionMethodForTask("l1_model", "regression"), "l1_model");
  assert.equal(featureSelectionMethodForTask("l1_model", "classification"), "l1_model");
  assert.equal(featureSelectionMethodForTask("l1_model", ""), "l1_model");
  assert.deepEqual(buildAdvancedAnalysisOptions({
    targetColumn: "label",
    taskType: "regression",
    featureSelection: { ...l1Draft, alpha: "0.1" },
  }), {
    target_column: "label",
    task_type: "regression",
    feature_selection: { method: "l1_model", min_features: 1, top_k: 20, alpha: 0.1 },
  });
});

const rfeDraft = {
  ...baseFeatureSelection,
  method: "rfe",
  step: "",
};

test("RFE drafts validate step bounds and accept the blank automatic default", () => {
  assert.equal(validateFeatureSelectionDraft(rfeDraft, "classification"), "");
  assert.equal(validateFeatureSelectionDraft(rfeDraft, "regression"), "");
  assert.equal(validateFeatureSelectionDraft(rfeDraft, ""), "");
  assert.equal(validateFeatureSelectionDraft({ ...rfeDraft, step: "0.25" }, ""), "");
  assert.equal(validateFeatureSelectionDraft({ ...rfeDraft, step: "3" }, "classification"), "");
  assert.equal(validateFeatureSelectionDraft({ ...rfeDraft, step: "100" }, "classification"), "");
  assert.match(validateFeatureSelectionDraft({ ...rfeDraft, step: "0" }, "classification"), /greater than 0/);
  assert.match(validateFeatureSelectionDraft({ ...rfeDraft, step: "101" }, "regression"), /at most 100/);
  assert.match(validateFeatureSelectionDraft({ ...rfeDraft, step: "2.5" }, "regression"), /fraction below 1/);
});

test("RFE payloads include step only when the user set one", () => {
  assert.deepEqual(featureSelectionConfigFromDraft(rfeDraft, "classification"), {
    method: "rfe",
    min_features: 1,
    top_k: 20,
  });
  assert.deepEqual(featureSelectionConfigFromDraft({ ...rfeDraft, step: "0.2" }, "regression"), {
    method: "rfe",
    min_features: 1,
    top_k: 20,
    step: 0.2,
  });
});

test("RFE stays available for every resolved task and Advanced payloads carry it", () => {
  assert.equal(featureSelectionMethodForTask("rfe", "regression"), "rfe");
  assert.equal(featureSelectionMethodForTask("rfe", "classification"), "rfe");
  assert.equal(featureSelectionMethodForTask("rfe", ""), "rfe");
  assert.deepEqual(buildAdvancedAnalysisOptions({
    targetColumn: "label",
    taskType: "classification",
    featureSelection: { ...rfeDraft, step: "4" },
  }), {
    target_column: "label",
    task_type: "classification",
    feature_selection: { method: "rfe", min_features: 1, top_k: 20, step: 4 },
  });
});

const sfsDraft = {
  ...baseFeatureSelection,
  method: "sfs",
  topK: "2",
  direction: "backward",
};

test("SFS validates both tasks and serializes only top_k and direction", () => {
  assert.equal(validateFeatureSelectionDraft(sfsDraft, "classification", 6, 3), "");
  assert.equal(validateFeatureSelectionDraft(sfsDraft, "regression", 6, 3), "");
  assert.equal(validateFeatureSelectionDraft(sfsDraft, "", 6, 3), "");
  assert.deepEqual(featureSelectionConfigFromDraft(sfsDraft, "", 6, 3), {
    method: "sfs",
    top_k: 2,
    direction: "backward",
  });
  assert.match(validateFeatureSelectionDraft({ ...sfsDraft, direction: "sideways" }, "", 6, 3), /direction/i);
  assert.match(validateFeatureSelectionDraft(sfsDraft, "", 1, 3), /available source features/i);
});

test("SFS UI cost estimate matches one-step candidate and retry bounds", () => {
  assert.deepEqual(estimateSfsFitCost(6, 2, "forward", 3), {
    candidateFeatureSets: 11,
    innerFolds: 3,
    selectorRuns: 4,
    estimatedEstimatorFits: 132,
    maxEstimatorFitsWithRetries: 264,
    overBudget: false,
    nearBudget: false,
  });
  const highCost = estimateSfsFitCost(300, 2, "forward", 5);
  assert.equal(highCost.candidateFeatureSets, 599);
  assert.equal(highCost.maxEstimatorFitsWithRetries, 35_940);
  assert.equal(highCost.overBudget, true);
});

test("automatic feature-selection opt-out stays in Simple mode", () => {
  const options = buildAdvancedAnalysisOptions({
    targetColumn: "",
    taskType: "",
    featureSelection: { ...baseFeatureSelection, enabled: false, autoOptOut: true },
  });
  assert.deepEqual(options, { feature_selection_opt_out: true });
  assert.equal(analysisModeForOptions(options), "simple");
  assert.equal(analysisModeForOptions({}), "simple");
  assert.equal(analysisModeForOptions({ cv_folds: 3 }), "advanced");
  assert.equal(
    analysisModeForOptions({ feature_selection_opt_out: true, cv_folds: 3 }),
    "advanced",
  );
  // A manual selector wins over the opt-out toggle.
  const manual = buildAdvancedAnalysisOptions({
    targetColumn: "",
    taskType: "",
    featureSelection: { ...baseFeatureSelection, enabled: true, autoOptOut: true },
  });
  assert.equal(manual.feature_selection_opt_out, undefined);
  assert.equal(manual.feature_selection.method, "mutual_information");
});
