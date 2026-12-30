import { currentLocale, intlLocale } from "../i18n/locale.ts";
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
  /** User opt-out of the Simple-mode automatic selector. */
  autoOptOut?: boolean;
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

/**
 * P3 benchmark budgets (server defaults; the server re-checks every limit
 * and its 422 response is authoritative). The baseline candidate is extra.
 */
export const BENCHMARK_MAX_CANDIDATES = 6;
export const BENCHMARK_MAX_FEATURE_COLUMNS = 300;
export const BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS = 20_000;
export const BENCHMARK_RFE_MAX_TOTAL_CYCLES = 250;
export const RFE_MAX_ELIMINATION_CYCLES_PER_FIT = 50;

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
  splitStrategy?: "" | "group" | "time";
  splitColumn?: string;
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
  options: { benchmark?: boolean } = {},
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
      if (options.benchmark) {
        // P3 budgets: per-fold fits (with convergence retries) and the
        // total across all benchmark folds, not the training-run estimate.
        const benchmarkEstimate = estimateBenchmarkSfsFits(
          featureCount, topK, draft.direction, innerFolds,
        );
        if (benchmarkEstimate?.overPerFitBudget) {
          return `This SFS candidate is estimated to require ${benchmarkEstimate.fitsPerFold.toLocaleString(intlLocale(currentLocale()))} estimator fits per fold, above the ${SFS_ESTIMATOR_FIT_BUDGET.toLocaleString(intlLocale(currentLocale()))}-fit per-fit budget with convergence retries. Reduce top_k, source features, or folds.`;
        }
        if (benchmarkEstimate?.overTotalBudget) {
          return `This SFS candidate is estimated to require ${benchmarkEstimate.totalFits.toLocaleString(intlLocale(currentLocale()))} estimator fits across ${innerFolds} benchmark folds, above the benchmark budget of ${BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS.toLocaleString(intlLocale(currentLocale()))}. Reduce top_k, source features, or folds.`;
        }
      } else {
        const estimate = estimateSfsFitCost(featureCount, topK, draft.direction, innerFolds);
        if (estimate?.overBudget) {
          return `This SFS setup is estimated to require up to ${estimate.maxEstimatorFitsWithRetries.toLocaleString(intlLocale(currentLocale()))} estimator fits, above the ${SFS_ESTIMATOR_FIT_BUDGET.toLocaleString(intlLocale(currentLocale()))}-fit budget. Adjust top_k or the selection direction.`;
        }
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
  options: { benchmark?: boolean } = {},
): FeatureSelectionConfig | undefined {
  if (!draft.enabled) return undefined;
  const error = validateFeatureSelectionDraft(draft, taskType, featureCount, innerFolds, options);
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

/**
 * Benchmark (P4 Compare Methods) candidate drafts reuse the Advanced
 * FeatureSelectionDraft shape and validation above; only the SFS budget
 * accounting differs, because a benchmark fits the selector once per CV
 * fold under the P3 budgets instead of once per training partition.
 */
export function estimateBenchmarkSfsFits(
  featureCount: number,
  topK: number,
  direction: "forward" | "backward",
  cvFolds: number,
) {
  const estimate = estimateSfsFitCost(featureCount, topK, direction, cvFolds);
  if (!estimate) return null;
  // One selector fit per benchmark fold: candidate sets × inner folds.
  const fitsPerFold = estimate.candidateFeatureSets * cvFolds;
  const totalFits = fitsPerFold * cvFolds;
  return {
    candidateFeatureSets: estimate.candidateFeatureSets,
    fitsPerFold,
    totalFits,
    overPerFitBudget: fitsPerFold * 2 > SFS_ESTIMATOR_FIT_BUDGET,
    overTotalBudget: totalFits > BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS,
    nearBudget: totalFits > BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS / 2,
  };
}

/**
 * RFE elimination-cycle estimate mirroring the P3 server simulation. The
 * server estimates from the transformed width; the studio only knows the
 * source column count, so this is an advisory estimate and the server's
 * 422 remains authoritative.
 */
export function estimateBenchmarkRfeCycles(
  featureCount: number,
  topK: number,
  step: number | null,
  cvFolds: number,
) {
  if (!Number.isInteger(featureCount) || featureCount < 1
    || !Number.isInteger(topK) || topK < 1
    || !Number.isInteger(cvFolds) || cvFolds < 2 || cvFolds > 5) return null;
  const resolvedStep = step == null || !Number.isFinite(step) || step <= 0 ? 0.1 : step;
  let remaining = Math.max(featureCount, 1);
  const target = Math.max(topK, 1);
  let cyclesPerFold = 0;
  while (remaining > target && cyclesPerFold < 10_000) {
    const remove = resolvedStep < 1
      ? Math.max(1, Math.floor(resolvedStep * remaining))
      : Math.floor(resolvedStep);
    remaining -= Math.min(remove, remaining - target);
    cyclesPerFold += 1;
  }
  const totalCycles = cyclesPerFold * cvFolds;
  return {
    cyclesPerFold,
    totalCycles,
    overPerFitCap: cyclesPerFold > RFE_MAX_ELIMINATION_CYCLES_PER_FIT,
    overTotalBudget: totalCycles > BENCHMARK_RFE_MAX_TOTAL_CYCLES,
    nearBudget: totalCycles > BENCHMARK_RFE_MAX_TOTAL_CYCLES / 2,
  };
}

export function defaultBenchmarkCandidateDraft(
  method: FeatureSelectionDraft["method"],
  manualDraft?: FeatureSelectionDraft | null,
): FeatureSelectionDraft {
  if (manualDraft?.enabled && manualDraft.method === method) {
    return { ...manualDraft, enabled: true };
  }
  return {
    enabled: true,
    method,
    topK: "20",
    minimum: "1",
    threshold: method === "variance_filter" ? "0" : "0.95",
    trees: "50",
    alpha: "",
    cValue: "",
    maxIter: "",
    step: "",
    direction: "forward",
  };
}

export function validateBenchmarkCandidates(
  drafts: FeatureSelectionDraft[],
  taskType: AnalysisTaskType,
  featureCount: number,
  cvFolds: number,
): string {
  if (drafts.length === 0) {
    return "Choose at least one selector method to compare against the baseline.";
  }
  if (drafts.length > BENCHMARK_MAX_CANDIDATES) {
    return `A benchmark compares at most ${BENCHMARK_MAX_CANDIDATES} selector configurations plus the baseline; ${drafts.length} are selected. Remove methods or split the comparison.`;
  }
  if (featureCount > BENCHMARK_MAX_FEATURE_COLUMNS) {
    return `Benchmarks are limited to ${BENCHMARK_MAX_FEATURE_COLUMNS} feature columns; this dataset has ${featureCount} source features. The server enforces this limit before queueing.`;
  }
  const seen = new Set<string>();
  for (const draft of drafts) {
    const error = validateFeatureSelectionDraft(
      { ...draft, enabled: true }, taskType, featureCount, cvFolds, { benchmark: true },
    );
    if (error) return error;
    const config = featureSelectionConfigFromDraft(
      { ...draft, enabled: true }, taskType, featureCount, cvFolds, { benchmark: true },
    );
    if (!config) return "Review the selected method settings before running the benchmark.";
    const key = JSON.stringify(config);
    if (seen.has(key)) {
      return `The ${config.method.replaceAll("_", " ")} configuration is selected twice; each configuration can be compared only once per benchmark.`;
    }
    seen.add(key);
  }
  return "";
}

/** Advisory budget warnings shown before queueing; the server re-checks. */
export function benchmarkCandidateWarnings(
  drafts: FeatureSelectionDraft[],
  featureCount: number,
  cvFolds: number,
): string[] {
  const warnings: string[] = [];
  for (const draft of drafts) {
    if (draft.method === "sfs") {
      const estimate = estimateBenchmarkSfsFits(
        featureCount, Number(draft.topK), draft.direction, cvFolds,
      );
      if (estimate?.nearBudget && !estimate.overTotalBudget) {
        warnings.push(
          `SFS uses over half the benchmark fit budget (estimated ${estimate.totalFits.toLocaleString(intlLocale(currentLocale()))} of ${BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS.toLocaleString(intlLocale(currentLocale()))} fits across ${cvFolds} folds).`,
        );
      }
    }
    if (draft.method === "rfe") {
      const estimate = estimateBenchmarkRfeCycles(
        featureCount,
        Number(draft.topK),
        draft.step.trim() ? Number(draft.step) : null,
        cvFolds,
      );
      if (estimate?.overPerFitCap || estimate?.overTotalBudget) {
        warnings.push(
          `RFE is estimated at ${estimate.cyclesPerFold} elimination cycles per fold (${estimate.totalCycles} across ${cvFolds} folds) from the ${featureCount} source columns, above the benchmark budget of ${BENCHMARK_RFE_MAX_TOTAL_CYCLES} total cycles / ${RFE_MAX_ELIMINATION_CYCLES_PER_FIT} per fit. The server estimates from the transformed width and may refuse this candidate with a 422; increase step or top_k to be safe.`,
        );
      } else if (estimate?.nearBudget) {
        warnings.push(
          `RFE is estimated at ${estimate.totalCycles} elimination cycles across ${cvFolds} folds, over half the benchmark budget of ${BENCHMARK_RFE_MAX_TOTAL_CYCLES}.`,
        );
      }
    }
  }
  return warnings;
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
  if (draft.splitStrategy && !draft.splitColumn?.trim()) {
    return draft.splitStrategy === "group"
      ? "Choose the entity (group) column for group splitting."
      : "Choose the time column for time splitting.";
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
    ...(!featureSelection && draft.featureSelection.autoOptOut
      ? { feature_selection_opt_out: true }
      : {}),
    ...(preprocessing ? { preprocessing } : {}),
    ...(controls && controls.modelSelection.length > 0 ? { model_selection: controls.modelSelection } : {}),
    ...(controls && controls.cvFolds.trim() ? { cv_folds: Number(controls.cvFolds) } : {}),
    ...(controls && controls.cvScoring ? { cv_scoring: controls.cvScoring } : {}),
    ...(controls && controls.tuningEnabled !== null ? { tuning_enabled: controls.tuningEnabled } : {}),
    ...(controls && controls.tuningEnabled === true ? { tuning_trials: Number(controls.tuningTrials) } : {}),
    ...(controls?.splitStrategy
      ? {
          split_strategy: controls.splitStrategy,
          ...(controls.splitStrategy === "group"
            ? { group_column: controls.splitColumn?.trim() }
            : { time_column: controls.splitColumn?.trim() }),
        }
      : {}),
  };
}

/** Simple mode may carry only the opt-out; any other option is Advanced. */
export function analysisModeForOptions(options: AnalysisOptions): "simple" | "advanced" {
  const keys = Object.keys(options);
  return keys.length === 0
    || (keys.length === 1 && keys[0] === "feature_selection_opt_out")
    ? "simple"
    : "advanced";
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
