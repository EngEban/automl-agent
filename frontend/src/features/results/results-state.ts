export interface EvaluationData {
  available: boolean;
  method: string | null;
  testRows: number | null;
  metrics: Record<string, number>;
}

export type EvaluationMetricColor = "violet" | "cyan" | "blue" | "teal" | "indigo";

export interface EvaluationMetricBar {
  name: string;
  value: number;
  fraction: number;
  color: EvaluationMetricColor;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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
  };
}

export function metricPresentation(taskType: string | null, metric: string, value: number) {
  const classificationScore = ["Accuracy", "F1_Weighted", "F1_Macro"].includes(metric);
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
