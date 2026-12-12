import type { PlaygroundResult } from "@/features/models/model-playground-state";
import type {
  PredictionHistoryBatchSummary,
  PredictionHistoryCreateInput,
  PredictionHistoryErrorCode,
  PredictionHistoryModelInput,
  PredictionHistoryModelStatus,
  PredictionHistoryOperationStatus,
  PredictionHistoryResultInput,
} from "@/features/models/prediction-history-api";

export function historyResultFromPlayground(result: PlaygroundResult): PredictionHistoryResultInput | null {
  if (result.kind === "invalid") return null;
  if (result.kind === "regression") return { prediction: result.value };
  if (!result.classProbabilities?.length) return { prediction: result.label };
  return {
    prediction: result.label,
    class_labels: result.classProbabilities.map((item) => item.label),
    probabilities: result.classProbabilities.map((item) => item.probability),
  };
}

export function buildSingleHistoryInput(
  modelVersionId: string,
  durationMs: number,
  result: PlaygroundResult | null,
  errorCode: PredictionHistoryErrorCode = "invalid_result",
): PredictionHistoryCreateInput {
  const savedResult = result ? historyResultFromPlayground(result) : null;
  if (savedResult) {
    return {
      operation_type: "single",
      status: "success",
      duration_ms: durationMs,
      models: [{ model_version_id: modelVersionId, status: "success", duration_ms: durationMs, result: savedResult }],
    };
  }
  return {
    operation_type: "single",
    status: "failed",
    duration_ms: durationMs,
    models: [{ model_version_id: modelVersionId, status: "failed", duration_ms: durationMs, error_code: errorCode }],
  };
}

export function buildComparisonHistoryInput(
  models: PredictionHistoryModelInput[],
  durationMs: number,
): PredictionHistoryCreateInput | null {
  if (!models.some((model) => model.status !== "cancelled")) return null;
  return {
    operation_type: "comparison",
    status: historyOperationStatus(models.map((model) => model.status)),
    duration_ms: durationMs,
    models,
  };
}

export function buildBatchHistoryInput(
  modelVersionId: string,
  durationMs: number,
  summary: PredictionHistoryBatchSummary,
): PredictionHistoryCreateInput {
  const status = summary.failed_rows === 0
    ? "success"
    : summary.successful_rows === 0
      ? "failed"
      : "partial";
  return {
    operation_type: "batch",
    status,
    duration_ms: durationMs,
    batch_summary: summary,
    models: [{
      model_version_id: modelVersionId,
      status: summary.successful_rows > 0 ? "success" : "failed",
      duration_ms: durationMs,
      ...(summary.successful_rows === 0 ? { error_code: "batch_rows_failed" } : {}),
    }],
  };
}

export function historyErrorCodeFrom(error: unknown): PredictionHistoryErrorCode {
  const failure = typeof error === "object" && error !== null
    ? error as { name?: unknown; status?: unknown }
    : {};
  if (failure.status === 404 || failure.status === 409) return "model_unavailable";
  if (failure.status === 422) return "invalid_input";
  return "prediction_failed";
}

export function historyOperationStatus(
  statuses: PredictionHistoryModelStatus[],
): PredictionHistoryOperationStatus {
  if (statuses.length > 0 && statuses.every((status) => status === "success")) return "success";
  if (statuses.length > 0 && statuses.every((status) => status === "failed")) return "failed";
  return "partial";
}

export function historyErrorMessage(code: PredictionHistoryErrorCode | null | undefined): string {
  switch (code) {
    case "invalid_input": return "The request did not match the model input schema.";
    case "invalid_result": return "The model did not return a valid prediction result.";
    case "model_unavailable": return "The model version or its saved artifact was unavailable.";
    case "batch_rows_failed": return "No CSV rows produced a prediction.";
    case "prediction_failed": return "The prediction request could not be completed.";
    default: return "No additional error details were saved.";
  }
}

export function historyOperationLabel(value: string): string {
  if (value === "single") return "Single Prediction";
  if (value === "comparison") return "Model Comparison";
  if (value === "batch") return "Batch CSV Prediction";
  return "Prediction";
}

export function historyStatusLabel(value: string): string {
  if (value === "success") return "Completed";
  if (value === "partial") return "Partial";
  if (value === "failed") return "Failed";
  if (value === "cancelled") return "Cancelled";
  return "Unavailable";
}
