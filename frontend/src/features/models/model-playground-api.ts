import { apiRequest } from "@/lib/api/client";
import type { PredictResponse } from "@/types/api";

export interface LocalExplanationContribution {
  feature_name: string;
  contribution: number;
  relative_contribution: number;
}

export interface LocalPredictionExplanation {
  supported: boolean;
  reason:
    | "unsupported_artifact"
    | "unsupported_model"
    | "unsupported_preprocessing"
    | "feature_limit"
    | "runtime_limit"
    | "resource_limit"
    | "invalid_output"
    | "explanation_failed"
    | null;
  task_type: "classification" | "regression" | null;
  prediction: string | number | boolean | null;
  score: number | null;
  baseline_score: number | null;
  score_type: "class_probability" | "regression_value" | null;
  contributions: LocalExplanationContribution[];
}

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

export function explainSinglePrediction(
  token: string,
  modelVersionId: string,
  record: Record<string, unknown>,
  prediction: string | number | boolean,
  signal?: AbortSignal,
): Promise<LocalPredictionExplanation> {
  return apiRequest<
    LocalPredictionExplanation,
    { record: Record<string, unknown>; prediction: string | number | boolean }
  >(
    `/predict/${encodeURIComponent(modelVersionId)}/explain`,
    {
      method: "POST",
      token,
      body: { record, prediction },
      signal,
      timeoutMs: 30_000,
    },
  );
}
