import { apiRequest } from "@/lib/api/client";
import { assertFields } from "@/lib/api/response-validation";

export interface BatchCsvPredictionRow {
  row_number: number;
  status: "success" | "error";
  prediction: string | number | boolean | null;
  probabilities: number[] | null;
  error: string | null;
}

export interface BatchCsvPredictionResponse {
  model_version_id: string;
  total_rows: number;
  successful_rows: number;
  failed_rows: number;
  input_columns: string[];
  ignored_columns: string[];
  class_labels: Array<string | number | boolean> | null;
  rows: BatchCsvPredictionRow[];
}

export function predictCsvBatch(
  token: string,
  modelVersionId: string,
  file: File,
  signal?: AbortSignal,
  onUploadProgress?: (progress: { loaded: number; total: number | null }) => void,
): Promise<BatchCsvPredictionResponse> {
  const formData = new FormData();
  formData.append("file", file, file.name);
  return apiRequest<BatchCsvPredictionResponse, FormData>(
    `/predict/${encodeURIComponent(modelVersionId)}/batch-csv`,
    {
      method: "POST",
      token,
      body: formData,
      signal,
      timeoutMs: 300_000,
      onUploadProgress,
      validateResponse: (value) => assertFields(value, { model_version_id: "string", rows: "array", input_columns: "array" }),
    },
  );
}
