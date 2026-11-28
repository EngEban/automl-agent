import { apiRequest } from "@/lib/api/client";
import type { PredictResponse } from "@/types/api";

export function predictSingleRecord(
  token: string,
  modelVersionId: string,
  record: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<PredictResponse> {
  return apiRequest<PredictResponse, { record: Record<string, unknown> }>(`/predict/${encodeURIComponent(modelVersionId)}/single`, {
    method: "POST",
    token,
    body: { record },
    signal,
    timeoutMs: 30_000,
  });
}
