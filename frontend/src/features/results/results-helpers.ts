import { isRecord } from "../../lib/shared.ts";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import { currentLocale, intlLocale, formatNumber } from "../i18n/locale.ts";

export interface ComparisonRow {
  model: string;
  values: Record<string, number>;
  originalIndex: number;
  // ML-16: dummy baseline reference row; never a selectable winner.
  isBaseline: boolean;
}

export const METRIC_DIRECTIONS: Record<string, "higher" | "lower"> = {
  Accuracy: "higher", F1_Weighted: "higher", F1_Macro: "higher", Balanced_Accuracy: "higher",
  ROC_AUC: "higher", PR_AUC: "higher", PR_AUC_Macro: "higher",
  Brier_Score: "lower", Log_Loss: "lower",
  Expected_Calibration_Error: "lower",
  R2: "higher", MAE: "lower", MSE: "lower", RMSE: "lower",
};

export function selectionKey(sessionId: string | null, runId: string | null, generation: number): string {
  return JSON.stringify([sessionId ?? "", runId ?? "", generation]);
}

export function agentWorkspaceHref(sessionId: string, runId?: string | null, intent?: "generate_report"): string {
  const query = new URLSearchParams({ session_id: sessionId });
  if (runId) query.set("run_id", runId);
  if (intent) query.set("intent", intent);
  return `/workspace/agent?${query.toString()}`;
}


export function recordOf(value: unknown): Record<string, unknown> {
  return isRecord(value) ? value : {};
}

export function finiteNumbers(value: unknown): Record<string, number> {
  if (!isRecord(value)) return {};
  return Object.fromEntries(
    Object.entries(value).filter((entry): entry is [string, number] =>
      typeof entry[1] === "number" && Number.isFinite(entry[1]),
    ),
  );
}

export function readComparisonRows(metrics: Record<string, unknown>): ComparisonRow[] {
  if (!Array.isArray(metrics.results)) return [];
  return metrics.results.flatMap((item, originalIndex) => {
    if (!isRecord(item) || typeof item.model !== "string") return [];
    return [{
      model: item.model,
      values: finiteNumbers(item),
      originalIndex,
      isBaseline: item.is_baseline === true,
    }];
  });
}

export function safeErrorMessage(error: unknown, resource: "session" | "run" | "models" | "artifacts"): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return "The request took too long. Check your connection and try again.";
  if (error instanceof ApiError) {
    if (error.status === 404) return resource === "run"
      ? "This run is unavailable to your account."
      : resource === "session"
        ? "This session is unavailable to your account."
        : resource === "artifacts"
          ? "Artifact information is unavailable for this session."
          : "Registered model results are unavailable for this session.";
    if (error.status >= 500) return "The service is temporarily unavailable. Please try again shortly.";
  }
  if (error instanceof ApiNetworkError) return error.message;
  return resource === "run"
    ? "The selected run could not be verified."
    : resource === "session"
      ? "Session details could not be loaded."
      : resource === "artifacts"
        ? "Available artifacts could not be loaded."
        : "Model results could not be loaded.";
}

export function isAuthorizationError(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 401);
}

export function metricLabel(metric: string): string {
  const names: Record<string, string> = {
    F1_Weighted: "F1 weighted",
    F1_Macro: "F1 macro",
    Balanced_Accuracy: "Balanced accuracy",
    ROC_AUC: "ROC AUC",
    PR_AUC: "PR AUC",
    PR_AUC_Macro: "PR AUC macro",
    Brier_Score: "Brier score",
    Log_Loss: "Log loss",
    Expected_Calibration_Error: "Expected calibration error",
    R2: "R²",
  };
  return names[metric] ?? metric.replaceAll("_", " ");
}

export function metricValueLabel(metric: string, value: number): string {
  if (["Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy"].includes(metric) && value >= 0 && value <= 1) {
    return `${(value * 100).toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 1 })}%`;
  }
  return formatNumber(currentLocale(), value, { maximumFractionDigits: 4 });
}

export function statusTone(status: string): "neutral" | "blue" | "green" | "amber" | "red" {
  if (["succeeded", "trained", "reported", "production"].includes(status)) return "green";
  if (["queued", "running", "candidate"].includes(status)) return "blue";
  if (["partially_completed", "awaiting_input", "awaiting_approval", "cancelling"].includes(status)) return "amber";
  if (["failed", "cancelled", "archived"].includes(status)) return status === "failed" ? "red" : "neutral";
  return "neutral";
}

export function commonComparisonMetrics(rows: ComparisonRow[]): string[] {
  if (rows.length === 0) return [];
  return Object.keys(rows[0].values).filter((key) =>
    key !== "model"
    && key in METRIC_DIRECTIONS
    && rows.every((row) => typeof row.values[key] === "number" && Number.isFinite(row.values[key])),
  );
}

export function sortComparisonRows(rows: ComparisonRow[], metric: string): ComparisonRow[] {
  const direction = METRIC_DIRECTIONS[metric];
  if (!direction) return rows;
  return [...rows].sort((left, right) => {
    // ML-16: the dummy baseline is a reference, not a candidate, so
    // it never takes a rank above a real model.
    if (left.isBaseline !== right.isBaseline) return left.isBaseline ? 1 : -1;
    const delta = left.values[metric] - right.values[metric];
    return (direction === "higher" ? -delta : delta) || left.originalIndex - right.originalIndex;
  });
}

