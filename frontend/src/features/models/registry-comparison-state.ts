import type { ModelRegistryDetail, ModelRegistryItem } from "@/types/api";

export type RegistryEvaluationSource = "holdout" | "cross_validation";

const CLASSIFICATION_METRICS = [
  "Accuracy",
  "Precision",
  "Recall",
  "F1_Weighted",
  "F1_Macro",
] as const;
const REGRESSION_METRICS = ["MAE", "RMSE", "R2"] as const;
const IMAGE_METRICS = [
  "Accuracy",
  "Precision",
  "Recall",
  "F1_Weighted",
  "F1_Macro",
  "ROC_AUC",
  "PR_AUC",
] as const;

type JsonRecord = Record<string, unknown>;

function asRecord(value: unknown): JsonRecord | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as JsonRecord
    : null;
}

function numericMetrics(
  value: unknown,
  model: ModelRegistryDetail,
): Record<string, number> {
  const record = asRecord(value);
  if (!record) return {};
  const supported = model.modality === "image" || model.task_type === "image_classification"
    ? IMAGE_METRICS
    : model.task_type === "classification"
      ? CLASSIFICATION_METRICS
      : model.task_type === "regression"
        ? REGRESSION_METRICS
        : [];
  return Object.fromEntries(
    supported.flatMap((name) => {
      const metric = record[name];
      return typeof metric === "number" && Number.isFinite(metric)
        ? [[name, metric]]
        : [];
    }),
  );
}

export function toggleRegistryComparisonSelection(
  selected: ModelRegistryItem[],
  model: ModelRegistryItem,
): ModelRegistryItem[] {
  return selected.some((item) => item.id === model.id)
    ? selected.filter((item) => item.id !== model.id)
    : [...selected, model];
}

export function removeRegistryComparisonSelection(
  selected: ModelRegistryItem[],
  modelVersionId: string,
): ModelRegistryItem[] {
  return selected.filter((model) => model.id !== modelVersionId);
}

export function registryComparisonCompatibility(
  models: ModelRegistryItem[],
): {
  enoughModels: boolean;
  taskAndTargetMatch: boolean;
  datasetIdentityMatches: boolean;
} {
  const first = models[0];
  return {
    enoughModels: models.length >= 2,
    taskAndTargetMatch: Boolean(
      first
      && first.task_type
      && models.every(
        (model) =>
          model.modality === first.modality
          && model.task_type === first.task_type
          && (first.modality === "image"
            ? JSON.stringify(model.image_class_names ?? []) === JSON.stringify(first.image_class_names ?? [])
            : Boolean(first.target_column) && model.target_column === first.target_column),
      ),
    ),
    datasetIdentityMatches: Boolean(
      first && models.every((model) => model.session_id === first.session_id),
    ),
  };
}

export function registryEvaluationMetrics(
  model: ModelRegistryDetail,
  source: RegistryEvaluationSource,
): Record<string, number> {
  const details = asRecord(model.metrics);
  if (!details) return {};

  if (model.modality === "image" || model.task_type === "image_classification") {
    const evaluation = model.image_evaluation;
    if (!evaluation) return {};
    return numericMetrics({
      Accuracy: evaluation.accuracy,
      Precision: evaluation.macro_precision,
      Recall: evaluation.macro_recall,
      F1_Weighted: evaluation.weighted_f1,
      F1_Macro: evaluation.macro_f1,
      ROC_AUC: evaluation.roc_auc,
      PR_AUC: evaluation.pr_auc,
    }, model);
  }
  if (source === "holdout") {
    const evaluation = asRecord(details.evaluation);
    const holdoutMetrics = numericMetrics(evaluation?.metrics, model);
    return Object.keys(holdoutMetrics).length > 0
      ? holdoutMetrics
      : numericMetrics(details.final_test_metrics, model);
  }

  const candidates = Array.isArray(details.results) ? details.results : [];
  const selectedModel = candidates
    .map(asRecord)
    .find((result) => result?.model === model.model_name);
  const crossValidationMetrics = numericMetrics(selectedModel, model);
  if (Object.keys(crossValidationMetrics).length > 0) {
    return crossValidationMetrics;
  }

  const selectionMetric = details.selection_metric;
  const selectionScore = details.cv_selection_score;
  return typeof selectionMetric === "string"
    && typeof selectionScore === "number"
    && Number.isFinite(selectionScore)
    && numericMetrics({ [selectionMetric]: selectionScore }, model)[selectionMetric] !== undefined
    ? { [selectionMetric]: selectionScore }
    : {};
}

function holdoutContext(model: ModelRegistryDetail): string | null {
  if (model.modality === "image" || model.task_type === "image_classification") {
    const evaluation = model.image_evaluation;
    const config = model.image_config;
    if (!evaluation || !config) return null;
    return JSON.stringify([
      evaluation.evaluated_on,
      evaluation.sample_count,
      evaluation.class_names,
      config.dataset_fingerprint ?? null,
      config.splits ?? null,
      config.seed ?? null,
    ]);
  }
  const evaluation = asRecord(model.metrics.evaluation);
  if (
    evaluation?.available !== true
    || typeof evaluation.method !== "string"
    || typeof evaluation.test_size !== "number"
    || typeof evaluation.test_rows !== "number"
    || typeof evaluation.random_state !== "number"
  ) {
    return null;
  }
  return JSON.stringify([
    evaluation.method,
    evaluation.test_size,
    evaluation.test_rows,
    evaluation.random_state,
  ]);
}

export function registryEvaluationContextKey(
  model: ModelRegistryDetail,
  source: RegistryEvaluationSource,
): string | null {
  const holdout = holdoutContext(model);
  if (holdout === null) return null;
  if (source === "holdout" || model.modality === "image") return holdout;

  const config = asRecord(model.training_configuration);
  const controls = asRecord(config?.training_controls);
  if (
    typeof controls?.cv_folds !== "number"
    || typeof controls.cv_scoring !== "string"
  ) {
    return null;
  }
  return JSON.stringify([holdout, controls.cv_folds, controls.cv_scoring]);
}

export function registryEvaluationContextsMatch(
  models: ModelRegistryDetail[],
  source: RegistryEvaluationSource,
): boolean {
  if (
    models.length < 2
    || !models.every((model) => model.session_id === models[0].session_id)
  ) return false;
  const keys = models.map((model) => registryEvaluationContextKey(model, source));
  return keys.every((key) => key !== null) && new Set(keys).size === 1;
}

export function registryEvaluationContextLabel(
  model: ModelRegistryDetail,
  source: RegistryEvaluationSource,
): string {
  const evaluation = asRecord(model.metrics.evaluation);
  if (model.modality === "image" || model.task_type === "image_classification") {
    const imageEvaluation = model.image_evaluation;
    return imageEvaluation
      ? `${imageEvaluation.evaluated_on} split · ${imageEvaluation.sample_count} images · ${imageEvaluation.class_names.join(", ")}`
      : "Image evaluation context not recorded";
  }
  if (source === "holdout") {
    if (!evaluation) return "Holdout context not recorded";
    const parts = [
      typeof evaluation.method === "string" ? evaluation.method.replaceAll("_", " ") : null,
      typeof evaluation.test_rows === "number" ? `${evaluation.test_rows} test rows` : null,
      typeof evaluation.test_size === "number" ? `${evaluation.test_size * 100}% test split` : null,
      typeof evaluation.random_state === "number" ? `seed ${evaluation.random_state}` : null,
    ].filter((part): part is string => part !== null);
    return parts.length > 0 ? parts.join(" · ") : "Holdout context not recorded";
  }

  const config = asRecord(model.training_configuration);
  const controls = asRecord(config?.training_controls);
  const folds = controls?.cv_folds;
  const scoring = controls?.cv_scoring;
  if (typeof folds !== "number" || typeof scoring !== "string") {
    return "Cross-validation context not recorded";
  }
  return `${folds} folds · ${scoring}`;
}

export function registryMetricNames(
  models: ModelRegistryDetail[],
  source: RegistryEvaluationSource,
): string[] {
  const order = models[0]?.modality === "image"
    ? IMAGE_METRICS
    : models[0]?.task_type === "regression"
      ? REGRESSION_METRICS
      : CLASSIFICATION_METRICS;
  return order.filter((name) =>
    models.some((model) => registryEvaluationMetrics(model, source)[name] !== undefined),
  );
}

export function formatRegistryComparisonMetric(value: number | undefined): string {
  return value === undefined || !Number.isFinite(value) ? "Not recorded" : String(value);
}
