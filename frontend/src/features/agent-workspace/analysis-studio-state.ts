import type {
  AnalysisOptions,
  CvScoring,
  FeatureSelectionConfig,
  ModelSelection,
  PreprocessingConfig,
} from "@/types/api";

export type AnalysisMode = "simple" | "advanced";
export type AnalysisTaskType = "" | "classification" | "regression";

export interface FeatureSelectionDraft {
  enabled: boolean;
  method: FeatureSelectionConfig["method"];
  topK: string;
  minimum: string;
  threshold: string;
  trees: string;
}

export interface TrainingControlsDraft {
  modelSelection: ModelSelection[];
  cvFolds: string;
  cvScoring: CvScoring | "";
  tuningEnabled: boolean;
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
  trainingControls?: TrainingControlsDraft;
  preprocessing?: PreprocessingDraft;
}

export function modeFromSearchParams(search: string): AnalysisMode {
  const mode = new URLSearchParams(search).get("mode");
  return mode === "advanced" ? "advanced" : "simple";
}

export function validateFeatureSelectionDraft(draft: FeatureSelectionDraft): string {
  if (!draft.enabled) return "";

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

  return "";
}

export function featureSelectionConfigFromDraft(draft: FeatureSelectionDraft): FeatureSelectionConfig | undefined {
  if (!draft.enabled) return undefined;
  const error = validateFeatureSelectionDraft(draft);
  if (error) return undefined;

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
  };
}

export function validateTrainingControlsDraft(draft: TrainingControlsDraft): string {
  if (draft.modelSelection.length > 5 || new Set(draft.modelSelection).size !== draft.modelSelection.length) {
    return "Choose up to five unique registered model candidates, or leave automatic selection enabled.";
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
  const featureSelection = featureSelectionConfigFromDraft(draft.featureSelection);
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
    ...(controls ? { tuning_enabled: controls.tuningEnabled } : {}),
    ...(controls && controls.tuningEnabled ? { tuning_trials: Number(controls.tuningTrials) } : {}),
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
  return targetColumn.trim() || "Automatic selection (the Agent will ask if ambiguous)";
}

export function analysisTaskLabel(taskType: AnalysisTaskType): string {
  if (taskType === "classification") return "Classification";
  if (taskType === "regression") return "Regression";
  return "Automatic Task 07 inference";
}
