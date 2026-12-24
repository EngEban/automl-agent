import type {
  AnalysisOptions,
  CvScoring,
  FeatureSelectionConfig,
  ModelSelection,
  PreprocessingConfig,
} from "@/types/api";

export type AnalysisTaskType = "" | "classification" | "regression";

export interface FeatureSelectionDraft {
  enabled: boolean;
  method: FeatureSelectionConfig["method"];
  topK: string;
  minimum: string;
  threshold: string;
  trees: string;
  alpha: string;
  cValue: string;
  maxIter: string;
  step: string;
  direction: "forward" | "backward";
}

export const SFS_ESTIMATOR_FIT_BUDGET = 20_000;

export function estimateSfsFitCost(
  featureCount: number,
  topK: number,
  direction: "forward" | "backward",
  innerFolds: number,
) {
  if (!Number.isInteger(featureCount) || featureCount < 1 || featureCount > 300
    || !Number.isInteger(topK) || topK < 1 || topK > featureCount
    || !Number.isInteger(innerFolds) || innerFolds < 2 || innerFolds > 5) return null;
  const candidateFeatureSets = direction === "forward"
    ? (topK * (2 * featureCount - topK + 1)) / 2
    : ((featureCount * (featureCount + 1)) - (topK * (topK + 1))) / 2;
  const selectorRuns = innerFolds + 1;
  const estimatedEstimatorFits = candidateFeatureSets * innerFolds * selectorRuns;
  const maxEstimatorFitsWithRetries = estimatedEstimatorFits * 2;
  return {
    candidateFeatureSets,
    innerFolds,
    selectorRuns,
    estimatedEstimatorFits,
    maxEstimatorFitsWithRetries,
    overBudget: maxEstimatorFitsWithRetries > SFS_ESTIMATOR_FIT_BUDGET,
    nearBudget: maxEstimatorFitsWithRetries >= SFS_ESTIMATOR_FIT_BUDGET * 0.75,
  };
}

export interface TrainingControlsDraft {
  modelSelection: ModelSelection[];
  cvFolds: string;
  cvScoring: CvScoring | "";
  tuningEnabled: boolean | null;
  tuningTrials: string;
}

export interface PreprocessingDraft {
  numericImputation: "automatic" | "median" | "mean" | "most_frequent" | "constant";
  numericFillValue: string;
  numericMissingIndicator: boolean;
  categoricalImputation: "automatic" | "most_frequent" | "constant";
  categoricalFillValue: string;
  categoricalMissingIndicator: boolean;
  scaling: "automatic" | "standard" | "none";
  categoricalUnknownHandling: "automatic" | "infrequent_if_exist" | "ignore";
  rareThreshold: string;
  maxCategories: string;
}

export interface AnalysisStudioDraft {
  targetColumn: string;
  taskType: AnalysisTaskType;
  featureSelection: FeatureSelectionDraft;
  sourceFeatureCount?: number;
  sfsInnerFolds?: number;
  trainingControls?: TrainingControlsDraft;
  preprocessing?: PreprocessingDraft;
}

export function resolvedTaskType(
  taskType: AnalysisTaskType,
  sessionTaskType: string | null | undefined,
): AnalysisTaskType {
  if (taskType) return taskType;
  return sessionTaskType === "classification" || sessionTaskType === "regression" ? sessionTaskType : "";
}

export function featureSelectionMethodForTask(
  method: FeatureSelectionDraft["method"],
  taskType: AnalysisTaskType,
): FeatureSelectionDraft["method"] {
  return method === "chi2" && taskType === "regression" ? "mutual_information" : method;
}

export function validateFeatureSelectionDraft(
  draft: FeatureSelectionDraft,
  taskType: AnalysisTaskType = "",
  featureCount?: number,
  innerFolds = 5,
): string {
  if (!draft.enabled) return "";
  if (draft.method === "chi2" && taskType === "regression") {
    return "Chi-Square selection supports classification tasks only; choose another method for regression.";
  }
  if (draft.method === "sfs") {
    const topK = Number(draft.topK);
    if (!Number.isInteger(topK) || topK < 1 || topK > 300) {
      return "SFS top_k must be a whole number from 1 to 300.";
    }
    if (draft.direction !== "forward" && draft.direction !== "backward") {
      return "Choose Forward or Backward direction for Sequential Feature Selection.";
    }
    if (featureCount !== undefined) {
      if (featureCount < 1 || topK > featureCount) {
        return `SFS top_k must be between 1 and the ${featureCount} available source features.`;
      }
      const estimate = estimateSfsFitCost(featureCount, topK, draft.direction, innerFolds);
      if (estimate?.overBudget) {
        return `This SFS setup is estimated to require up to ${estimate.maxEstimatorFitsWithRetries.toLocaleString()} estimator fits, above the ${SFS_ESTIMATOR_FIT_BUDGET.toLocaleString()}-fit budget. Adjust top_k or the selection direction.`;
      }
    }
    return "";
  }

  const minimum = Number(draft.minimum);
  const topK = Number(draft.topK);
  const threshold = Number(draft.threshold);
  const trees = Number(draft.trees);
  const hasTopK = draft.method !== "variance_filter";
  const thresholdValid = draft.method === "variance_filter"
    ? Number.isFinite(threshold) && threshold >= 0 && threshold <= 1_000_000_000_000
    : draft.method === "correlation_filter"
      ? Number.isFinite(threshold) && threshold >= 0 && threshold <= 1
      : true;

  if (!Number.isInteger(minimum) || minimum < 1 || minimum > 300
    || (hasTopK && (!Number.isInteger(topK) || topK < 1 || topK > 300 || minimum > topK))
    || !thresholdValid
    || (draft.method === "extra_trees" && (!Number.isInteger(trees) || trees < 10 || trees > 200))) {
    return "Use whole feature counts from 1 to 300, keep the minimum at or below the maximum, and use a valid method threshold.";
  }

  if (draft.method === "l1_model") {
    const alpha = Number(draft.alpha);
    const cValue = Number(draft.cValue);
    const maxIter = Number(draft.maxIter);
    const alphaValid = !draft.alpha.trim() || (Number.isFinite(alpha) && alpha > 0 && alpha <= 1000);
    const cValueValid = !draft.cValue.trim() || (Number.isFinite(cValue) && cValue > 0 && cValue <= 1000);
    const maxIterValid = !draft.maxIter.trim() || (Number.isInteger(maxIter) && maxIter >= 100 && maxIter <= 20000);
    if (!alphaValid || !cValueValid || !maxIterValid) {
      return "L1 regularization values must be greater than 0 and at most 1000, and L1 iterations must be a whole number from 100 to 20000, or left blank for automatic defaults.";
    }
  }

  if (draft.method === "rfe" && draft.step.trim()) {
    const step = Number(draft.step);
    const stepValid = Number.isFinite(step) && step > 0 && step <= 100
      && (step < 1 || Number.isInteger(step));
    if (!stepValid) {
      return "RFE step must be greater than 0 and at most 100 — a fraction below 1 (for example 0.1) or a whole number of features, or left blank for the automatic default of 0.1.";
    }
  }

  return "";
}

export function featureSelectionConfigFromDraft(
  draft: FeatureSelectionDraft,
  taskType: AnalysisTaskType = "",
  featureCount?: number,
  innerFolds = 5,
): FeatureSelectionConfig | undefined {
  if (!draft.enabled) return undefined;
  const error = validateFeatureSelectionDraft(draft, taskType, featureCount, innerFolds);
  if (error) return undefined;

  if (draft.method === "sfs") {
    return { method: "sfs", top_k: Number(draft.topK), direction: draft.direction };
  }

  const threshold = Number(draft.threshold);
  const topK = Number(draft.topK);
  const minimum = Number(draft.minimum);
  const trees = Number(draft.trees);
  return {
    method: draft.method,
    min_features: minimum,
    ...(draft.method === "variance_filter" || draft.method === "correlation_filter" ? { threshold } : {}),
    ...(draft.method !== "variance_filter" ? { top_k: topK } : {}),
    ...(draft.method === "extra_trees" ? { n_estimators: trees } : {}),
    ...(draft.method === "l1_model" && taskType === "regression" && draft.alpha.trim() ? { alpha: Number(draft.alpha) } : {}),
    ...(draft.method === "l1_model" && taskType === "classification" && draft.cValue.trim() ? { C: Number(draft.cValue) } : {}),
    ...(draft.method === "l1_model" && draft.maxIter.trim() ? { max_iter: Number(draft.maxIter) } : {}),
    ...(draft.method === "rfe" && draft.step.trim() ? { step: Number(draft.step) } : {}),
  };
}

export function validateTrainingControlsDraft(draft: TrainingControlsDraft): string {
  if (new Set(draft.modelSelection).size !== draft.modelSelection.length) {
    return "Choose each registered model candidate only once, or leave automatic selection enabled.";
  }
  if (draft.cvFolds.trim()) {
    const folds = Number(draft.cvFolds);
    if (!Number.isInteger(folds) || folds < 2 || folds > 5) {
      return "Use automatic cross-validation or choose between 2 and 5 folds.";
    }
  }
  if (draft.tuningEnabled) {
    const trials = Number(draft.tuningTrials);
    if (!Number.isInteger(trials) || trials < 1 || trials > 10) {
      return "Optuna trials must be a whole number from 1 to 10.";
    }
  }
  return "";
}

export function validatePreprocessingDraft(draft: PreprocessingDraft): string {
  if (draft.numericImputation === "constant") {
    const value = Number(draft.numericFillValue);
    if (!Number.isFinite(value)) return "Enter a finite numeric fill value.";
  }
  if (draft.categoricalImputation === "constant" && !draft.categoricalFillValue.length) {
    return "Enter a categorical fill value when constant imputation is selected.";
  }
  if (draft.rareThreshold.trim()) {
    const value = Number(draft.rareThreshold);
    if (!Number.isFinite(value) || value <= 0 || value > 1) {
      return "Rare-category frequency must be greater than 0 and at most 1.";
    }
  }
  if (draft.maxCategories.trim()) {
    const value = Number(draft.maxCategories);
    if (!Number.isInteger(value) || value < 2 || value > 500) {
      return "Maximum categories must be a whole number from 2 to 500.";
    }
  }
  return "";
}

export function preprocessingConfigFromDraft(draft: PreprocessingDraft): PreprocessingConfig | undefined {
  if (validatePreprocessingDraft(draft)) return undefined;
  const config: PreprocessingConfig = {
    ...(draft.numericImputation !== "automatic" ? { numeric_imputation: draft.numericImputation } : {}),
    ...(draft.numericImputation === "constant" ? { numeric_fill_value: Number(draft.numericFillValue) } : {}),
    ...(draft.numericMissingIndicator ? { numeric_missing_indicator: true } : {}),
    ...(draft.categoricalImputation !== "automatic" ? { categorical_imputation: draft.categoricalImputation } : {}),
    ...(draft.categoricalImputation === "constant" ? { categorical_fill_value: draft.categoricalFillValue } : {}),
    ...(draft.categoricalMissingIndicator ? { categorical_missing_indicator: true } : {}),
    ...(draft.scaling !== "automatic" ? { scaling: draft.scaling } : {}),
    ...(draft.categoricalUnknownHandling !== "automatic" ? { categorical_unknown_handling: draft.categoricalUnknownHandling } : {}),
    ...(draft.rareThreshold.trim() ? { rare_threshold: Number(draft.rareThreshold) } : {}),
    ...(draft.maxCategories.trim() ? { max_categories: Number(draft.maxCategories) } : {}),
  };
  return Object.keys(config).length > 0 ? config : undefined;
}

export function preprocessingSummaryLabel(draft: PreprocessingDraft): string {
  const config = preprocessingConfigFromDraft(draft);
  if (!config) return "Automatic preprocessing";
  const parts = [
    config.numeric_imputation ? `numeric ${config.numeric_imputation}` : "numeric automatic",
    config.categorical_imputation ? `categorical ${config.categorical_imputation}` : "categorical automatic",
    config.scaling ? `scaling ${config.scaling}` : "model-aware scaling",
  ];
  if (config.numeric_missing_indicator || config.categorical_missing_indicator) parts.push("missing indicators");
  if (config.categorical_unknown_handling) parts.push(`unknowns ${config.categorical_unknown_handling}`);
  return parts.join(" · ");
}

export function buildAdvancedAnalysisOptions(draft: AnalysisStudioDraft): AnalysisOptions {
  const featureSelection = featureSelectionConfigFromDraft(
    draft.featureSelection,
    draft.taskType,
    draft.sourceFeatureCount,
    draft.sfsInnerFolds,
  );
  const controls = draft.trainingControls;
  const preprocessing = draft.preprocessing ? preprocessingConfigFromDraft(draft.preprocessing) : undefined;
  return {
    ...(draft.targetColumn ? { target_column: draft.targetColumn.trim() } : {}),
    ...(draft.taskType ? { task_type: draft.taskType } : {}),
    ...(featureSelection ? { feature_selection: featureSelection } : {}),
    ...(preprocessing ? { preprocessing } : {}),
    ...(controls && controls.modelSelection.length > 0 ? { model_selection: controls.modelSelection } : {}),
    ...(controls && controls.cvFolds.trim() ? { cv_folds: Number(controls.cvFolds) } : {}),
    ...(controls && controls.cvScoring ? { cv_scoring: controls.cvScoring } : {}),
    ...(controls && controls.tuningEnabled !== null ? { tuning_enabled: controls.tuningEnabled } : {}),
    ...(controls && controls.tuningEnabled === true ? { tuning_trials: Number(controls.tuningTrials) } : {}),
  };
}

export function buildSimpleAnalysisPrompt(draft: Pick<AnalysisStudioDraft, "targetColumn" | "taskType">): string {
  const target = draft.targetColumn.trim();
  const task = draft.taskType;
  const targetInstruction = target ? ` The target column is "${target}".` : " Ask me to choose a target if it is ambiguous.";
  const taskInstruction = task ? ` Treat this as a ${task} task.` : " Infer the task type using the validated dataset workflow.";
  return `Run a complete analysis of my dataset.${targetInstruction}${taskInstruction}`;
}

export function analysisTargetLabel(targetColumn: string): string {
  return targetColumn.trim() || "Automatic selection (must be unambiguous)";
}

export function analysisTaskLabel(taskType: AnalysisTaskType): string {
  if (taskType === "classification") return "Classification";
  if (taskType === "regression") return "Regression";
  return "Automatic Task 07 inference";
}
