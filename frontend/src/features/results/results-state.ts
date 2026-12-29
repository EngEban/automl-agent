import { isRecord } from "../../lib/shared.ts";

export interface PerClassMetric {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface EvaluationData {
  available: boolean;
  method: string | null;
  testRows: number | null;
  metrics: Record<string, number>;
  perClass: PerClassMetric[];
  confusion: { labels: string[]; matrix: number[][] } | null;
}

export interface FeatureSelectionExecutionSummary {
  outcome: "selector_applied" | "selector_applied_after_fallback" | "baseline_policy" | "baseline_approved" | "baseline_after_selection_failures" | "baseline_better_than_selector" | "no_selection_required" | "opted_out";
  source: "simple_agent_auto_policy" | "advanced_recommendation";
  fallbackUsed: boolean;
  policyRuleId: string | null;
  policyVersion: string | null;
  parameters: Record<string, string | number | boolean>;
  datasetFingerprint: string | null;
  decisionReason: string | null;
  effectiveMethod: string | null;
  selectedFeatureCount: number | null;
  excludedFeatureCount: number | null;
  selectedOriginalFeatureNames: string[];
  featureMappingAvailable: boolean;
  attempts: Array<{
    method: string;
    status: string;
    failureReason: string | null;
  }>;
}

export type EvaluationMetricColor = "violet" | "cyan" | "blue" | "teal" | "indigo";

export interface EvaluationMetricBar {
  name: string;
  value: number;
  fraction: number;
  color: EvaluationMetricColor;
}


/** Read a persisted execution record (Simple Auto or Advanced approved
 * recommendation); P0 shadow records are ignored. */
export function readFeatureSelectionExecution(
  metrics: Record<string, unknown>,
): FeatureSelectionExecutionSummary | null {
  const execution = metrics.feature_selection_execution;
  if (!isRecord(execution) || execution.schema_version !== 1
    || (execution.source !== "simple_agent_auto_policy"
      && execution.source !== "advanced_recommendation")) return null;
  const outcomes = new Set([
    "selector_applied",
    "selector_applied_after_fallback",
    "baseline_policy",
    "baseline_approved",
    "baseline_after_selection_failures",
    "baseline_better_than_selector",
    "no_selection_required",
    "opted_out",
  ]);
  if (typeof execution.outcome !== "string" || !outcomes.has(execution.outcome)) return null;
  const policy = isRecord(execution.policy) ? execution.policy : {};
  const effective = isRecord(execution.effective) ? execution.effective : {};
  const selectedOriginalFeatureNames = Array.isArray(effective.selected_original_feature_names)
    ? effective.selected_original_feature_names.filter((name): name is string => typeof name === "string")
    : [];
  const attempts = Array.isArray(execution.attempts)
    ? execution.attempts.flatMap((attempt) => {
      if (!isRecord(attempt) || typeof attempt.method !== "string" || typeof attempt.status !== "string") return [];
      return [{
        method: attempt.method,
        status: attempt.status,
        failureReason: typeof attempt.failure_reason === "string" ? attempt.failure_reason : null,
      }];
    })
    : [];
  const rawParameters = isRecord(effective.configuration)
    ? effective.configuration
    : isRecord(policy.config) ? policy.config : {};
  const parameters = Object.fromEntries(
    Object.entries(rawParameters).filter((entry): entry is [string, string | number | boolean] =>
      typeof entry[1] === "string"
      || typeof entry[1] === "boolean"
      || (typeof entry[1] === "number" && Number.isFinite(entry[1]))),
  );
  const fingerprint = isRecord(execution.dataset_fingerprint)
    ? execution.dataset_fingerprint : {};
  return {
    outcome: execution.outcome as FeatureSelectionExecutionSummary["outcome"],
    source: execution.source as FeatureSelectionExecutionSummary["source"],
    fallbackUsed: execution.fallback_used === true
      || attempts.some((attempt) => attempt.status === "selector_failed"),
    policyRuleId: typeof policy.policy_rule_id === "string" ? policy.policy_rule_id : null,
    policyVersion: typeof policy.policy_version === "string" ? policy.policy_version : null,
    parameters,
    datasetFingerprint: typeof fingerprint.sha256 === "string" ? fingerprint.sha256 : null,
    decisionReason: typeof policy.decision_reason === "string" ? policy.decision_reason : null,
    effectiveMethod: typeof effective.method === "string" ? effective.method : null,
    selectedFeatureCount: typeof effective.selected_feature_count === "number"
      && Number.isSafeInteger(effective.selected_feature_count) && effective.selected_feature_count >= 0
      ? effective.selected_feature_count
      : null,
    excludedFeatureCount: typeof effective.excluded_feature_count === "number"
      && Number.isSafeInteger(effective.excluded_feature_count) && effective.excluded_feature_count >= 0
      ? effective.excluded_feature_count
      : null,
    selectedOriginalFeatureNames,
    featureMappingAvailable: effective.feature_mapping_available === true,
    attempts,
  };
}

export interface SessionArtifactSummary {
  id: string;
  artifact_type: string;
  run_id?: string | null;
}

export function latestArtifactsForRun<T extends SessionArtifactSummary>(
  artifacts: T[],
  runId: string | null,
): T[] {
  const byType = new Map<string, T>();
  for (const artifact of artifacts) {
    if (runId && artifact.run_id !== runId) {
      continue;
    }
    byType.set(artifact.artifact_type, artifact);
  }
  return [...byType.values()];
}

export function sessionLevelArtifactsForRun<T extends SessionArtifactSummary>(
  artifacts: T[],
  runId: string | null,
): T[] {
  if (!runId) return [];
  return unassociatedSessionArtifacts(artifacts);
}

export function unassociatedSessionArtifacts<T extends SessionArtifactSummary>(artifacts: T[]): T[] {
  return artifacts.filter((artifact) => artifact.run_id == null);
}

function finiteNumbers(value: unknown): Record<string, number> {
  if (!isRecord(value)) return {};
  return Object.fromEntries(
    Object.entries(value).filter((entry): entry is [string, number] =>
      typeof entry[1] === "number" && Number.isFinite(entry[1]),
    ),
  );
}

function readPerClass(value: unknown): PerClassMetric[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (!isRecord(item)) return [];
    const { label, precision, recall, f1, support } = item;
    if (
      (typeof label !== "string" && typeof label !== "number")
      || typeof precision !== "number" || !Number.isFinite(precision)
      || typeof recall !== "number" || !Number.isFinite(recall)
      || typeof f1 !== "number" || !Number.isFinite(f1)
      || typeof support !== "number" || !Number.isSafeInteger(support) || support < 0
    ) return [];
    return [{ label: String(label), precision, recall, f1, support }];
  });
}

function readConfusion(value: unknown): EvaluationData["confusion"] {
  if (!isRecord(value) || !Array.isArray(value.labels) || !Array.isArray(value.matrix)) {
    return null;
  }
  const labels = value.labels.map((label) =>
    typeof label === "string" || typeof label === "number" ? String(label) : null,
  );
  if (labels.length === 0 || labels.some((label) => label === null)) return null;
  if (value.matrix.length !== labels.length) return null;
  const matrix: number[][] = [];
  for (const row of value.matrix) {
    if (!Array.isArray(row) || row.length !== labels.length) return null;
    if (row.some((cell) => typeof cell !== "number" || !Number.isSafeInteger(cell) || cell < 0)) {
      return null;
    }
    matrix.push(row as number[]);
  }
  return { labels: labels as string[], matrix };
}

/** Read only backend-produced evaluation values; zero remains a real metric. */
export function readEvaluation(metrics: Record<string, unknown>): EvaluationData {
  const evaluation = isRecord(metrics.evaluation) ? metrics.evaluation : {};
  const values = finiteNumbers(evaluation.metrics);
  const fallback = finiteNumbers(metrics.final_test_metrics);
  const resultMetrics = Object.keys(values).length > 0 ? values : fallback;
  return {
    available: evaluation.available === true && Object.keys(resultMetrics).length > 0,
    method: typeof evaluation.method === "string" ? evaluation.method : null,
    testRows: typeof evaluation.test_rows === "number"
      && Number.isSafeInteger(evaluation.test_rows)
      && evaluation.test_rows >= 0
      ? evaluation.test_rows
      : null,
    metrics: resultMetrics,
    perClass: readPerClass(evaluation.per_class),
    confusion: readConfusion(evaluation.confusion_matrix),
  };
}

export function metricPresentation(taskType: string | null, metric: string, value: number) {
  const classificationScore = ["Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy"].includes(metric);
  const showClassificationBar = taskType === "classification"
    && classificationScore
    && Number.isFinite(value)
    && value >= 0
    && value <= 1;
  const guidance = taskType === "regression"
    ? ["MAE", "MSE", "RMSE"].includes(metric)
      ? "Lower is better"
      : metric === "R2"
        ? "Higher is better"
        : "Backend-reported metric"
    : null;
  return { showClassificationBar, guidance };
}

const METRIC_COLORS: Record<string, EvaluationMetricColor> = {
  Accuracy: "violet",
  Precision: "blue",
  Recall: "cyan",
  F1_Weighted: "teal",
  F1_Macro: "indigo",
  Balanced_Accuracy: "blue",
  R2: "violet",
  MAE: "cyan",
  MSE: "blue",
  RMSE: "teal",
};

function metricColor(metric: string, index: number): EvaluationMetricColor {
  const knownColor = METRIC_COLORS[metric];
  if (knownColor) return knownColor;
  const palette: EvaluationMetricColor[] = ["violet", "cyan", "blue", "teal", "indigo"];
  let hash = index;
  for (const character of metric) hash = (hash * 31 + character.charCodeAt(0)) >>> 0;
  return palette[hash % palette.length];
}

/** Build bars only from backend-reported metrics; no missing values are inferred. */
export function evaluationMetricBars(
  taskType: string | null,
  metrics: Record<string, number>,
): EvaluationMetricBar[] {
  const entries = Object.entries(metrics).filter(([, value]) => Number.isFinite(value));
  if (entries.length === 0) return [];
  const maximum = taskType === "classification"
    ? 1
    : Math.max(1, ...entries.map(([, value]) => Math.abs(value)));

  return entries.map(([name, value], index) => ({
    name,
    value,
    fraction: taskType === "classification"
      ? Math.max(0, Math.min(1, value))
      : Math.max(0, Math.min(1, Math.abs(value) / maximum)),
    color: metricColor(name, index),
  }));
}
