import { apiRequest } from "@/lib/api/client";
import { assertFields, assertPage } from "@/lib/api/response-validation";

export type PredictionHistoryOperationType = "single" | "comparison" | "batch";
export type PredictionHistoryOperationStatus = "success" | "partial" | "failed";
export type PredictionHistoryModelStatus = "success" | "failed" | "cancelled";
export type PredictionHistoryErrorCode =
  | "invalid_input"
  | "invalid_result"
  | "model_unavailable"
  | "prediction_failed"
  | "batch_rows_failed";
export type PredictionHistoryScalar = string | number | boolean;

export interface PredictionHistoryResultInput {
  prediction: PredictionHistoryScalar;
  class_labels?: PredictionHistoryScalar[];
  probabilities?: number[];
}

export interface PredictionHistoryModelInput {
  model_version_id: string;
  status: PredictionHistoryModelStatus;
  duration_ms?: number;
  result?: PredictionHistoryResultInput;
  error_code?: PredictionHistoryErrorCode;
}

export interface PredictionHistoryBatchSummary {
  total_rows: number;
  successful_rows: number;
  failed_rows: number;
}

export interface PredictionHistoryCreateInput {
  operation_type: PredictionHistoryOperationType;
  status: PredictionHistoryOperationStatus;
  duration_ms?: number;
  models: PredictionHistoryModelInput[];
  batch_summary?: PredictionHistoryBatchSummary;
}

export interface PredictionHistoryModelSummary {
  model_version_id: string;
  model_name: string;
  model_version: number;
  status: PredictionHistoryModelStatus;
}

export interface PredictionHistoryModelDetail extends PredictionHistoryModelSummary {
  duration_ms: number | null;
  result: PredictionHistoryResultInput | null;
  error_code: PredictionHistoryErrorCode | null;
}

export interface PredictionHistoryItem {
  id: string;
  /** Client-reported results, not server-verified audit records. */
  source: "client_reported";
  operation_type: PredictionHistoryOperationType;
  status: PredictionHistoryOperationStatus;
  created_at: string;
  duration_ms: number | null;
  batch_summary: PredictionHistoryBatchSummary | null;
  models: PredictionHistoryModelSummary[];
}

export interface PredictionHistoryDetail extends Omit<PredictionHistoryItem, "models"> {
  models: PredictionHistoryModelDetail[];
}

export interface PredictionHistoryPage {
  items: PredictionHistoryItem[];
  page: number;
  page_size: number;
  total: number;
  total_pages: number;
  has_next: boolean;
  has_previous: boolean;
}

export interface PredictionHistoryModelFilterItem {
  model_version_id: string;
  model_name: string;
  model_version: number;
}

export interface PredictionHistoryModelFilterPage {
  items: PredictionHistoryModelFilterItem[];
  page: number;
  page_size: number;
  total: number;
  total_pages: number;
  has_next: boolean;
  has_previous: boolean;
}

export interface PredictionHistoryQuery {
  page: number;
  pageSize: number;
  operationType?: PredictionHistoryOperationType | "";
  modelVersionId?: string;
}

export function createPredictionHistory(
  token: string,
  payload: PredictionHistoryCreateInput,
): Promise<PredictionHistoryDetail> {
  return apiRequest<PredictionHistoryDetail, PredictionHistoryCreateInput>("/prediction-history", {
    method: "POST",
    token,
    body: payload,
    timeoutMs: 30_000,
    validateResponse: (value) => assertFields(value, { id: "string", models: "array" }),
  });
}

export function listPredictionHistory(
  token: string,
  query: PredictionHistoryQuery,
  signal?: AbortSignal,
): Promise<PredictionHistoryPage> {
  const parameters = new URLSearchParams({ page: String(query.page), page_size: String(query.pageSize) });
  if (query.operationType) parameters.set("operation_type", query.operationType);
  if (query.modelVersionId) parameters.set("model_version_id", query.modelVersionId);
  return apiRequest<PredictionHistoryPage>(`/prediction-history?${parameters.toString()}`, {
    token,
    signal,
    timeoutMs: 30_000,
    validateResponse: (value) => assertPage(value),
  });
}

export function listPredictionHistoryModelVersions(
  token: string,
  page: number,
  signal?: AbortSignal,
): Promise<PredictionHistoryModelFilterPage> {
  const parameters = new URLSearchParams({ page: String(page), page_size: "100" });
  return apiRequest<PredictionHistoryModelFilterPage>(`/prediction-history/model-versions?${parameters.toString()}`, {
    token,
    signal,
    timeoutMs: 30_000,
    validateResponse: (value) => assertPage(value),
  });
}

export function getPredictionHistoryDetail(
  token: string,
  historyId: string,
  signal?: AbortSignal,
): Promise<PredictionHistoryDetail> {
  return apiRequest<PredictionHistoryDetail>(`/prediction-history/${encodeURIComponent(historyId)}`, {
    token,
    signal,
    timeoutMs: 30_000,
    validateResponse: (value) => assertFields(value, { id: "string", models: "array" }),
  });
}

export function deletePredictionHistory(token: string, historyId: string): Promise<void> {
  return apiRequest<void>(`/prediction-history/${encodeURIComponent(historyId)}`, {
    method: "DELETE",
    token,
    timeoutMs: 30_000,
  });
}
