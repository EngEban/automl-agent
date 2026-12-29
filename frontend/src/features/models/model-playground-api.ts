import { apiRequest } from "@/lib/api/client";
import { assertArray, assertFields } from "@/lib/api/response-validation";
import type { CompositeModelDescription, CompositePrediction } from "@/types/api";
import type { AnomalyScoreResponse, DimensionalityReductionInverseResponse, DimensionalityReductionModelManifest, DimensionalityReductionTransformResponse, PredictResponse, SessionArtifact, TargetlessClusterAssignmentResponse } from "@/types/api";

export function listTargetlessArtifacts(token: string, sessionId: string, signal?: AbortSignal): Promise<SessionArtifact[]> {
  return apiRequest<SessionArtifact[]>(`/artifacts/${encodeURIComponent(sessionId)}`, { token, signal, validateResponse: (value) => assertArray(value) });
}

export function getCompositeModel(token: string, sessionId: string, runId: string, signal?: AbortSignal) {
  return apiRequest<CompositeModelDescription>(`/artifacts/${encodeURIComponent(sessionId)}/composite/${encodeURIComponent(runId)}`, { token, signal, validateResponse: (value) => assertFields(value, { run_id: "string", dr_estimator_id: "string" }) });
}

export function predictCompositeModel(token: string, sessionId: string, runId: string, records: Array<Record<string, unknown>>, signal?: AbortSignal) {
  return apiRequest<CompositePrediction, { records: Array<Record<string, unknown>> }>(
    `/artifacts/${encodeURIComponent(sessionId)}/composite/${encodeURIComponent(runId)}/predict`,
    { method: "POST", token, body: { records }, signal, timeoutMs: 60_000, validateResponse: (value) => assertFields(value, { run_id: "string", cluster_assignments: "array", coordinates: "array" }) });
}

export function assignTargetlessClusters(
  token: string,
  sessionId: string,
  artifactId: string,
  records: Array<Record<string, unknown>>,
): Promise<TargetlessClusterAssignmentResponse> {
  return apiRequest<TargetlessClusterAssignmentResponse, { records: Array<Record<string, unknown>> }>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/cluster-assignment`,
    { method: "POST", token, body: { records }, validateResponse: (value) => assertFields(value, { estimator_id: "string", records: "array" }) },
  );
}

export function scoreTargetlessAnomalies(
  token: string,
  sessionId: string,
  artifactId: string,
  records: Array<Record<string, unknown>>,
  scoreMethod: "score_samples" | "decision_function",
): Promise<AnomalyScoreResponse> {
  return apiRequest<AnomalyScoreResponse, { records: Array<Record<string, unknown>>; score_method: "score_samples" | "decision_function" }>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/anomaly-score`,
    { method: "POST", token, body: { records, score_method: scoreMethod }, timeoutMs: 60_000, validateResponse: (value) => assertFields(value, { estimator_id: "string", records: "array" }) },
  );
}

export function getDimensionalityReductionManifest(
  token: string,
  sessionId: string,
  artifactId: string,
  signal?: AbortSignal,
): Promise<DimensionalityReductionModelManifest> {
  return apiRequest<DimensionalityReductionModelManifest>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/dimensionality-reduction/manifest`,
    { token, signal, validateResponse: (value) => assertFields(value, { estimator_id: "string", input_columns: "array" }) },
  );
}

export function transformDimensionalityReduction(
  token: string,
  sessionId: string,
  artifactId: string,
  records: Array<Record<string, unknown>>,
): Promise<DimensionalityReductionTransformResponse> {
  return apiRequest<DimensionalityReductionTransformResponse, { records: Array<Record<string, unknown>> }>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/dimensionality-reduction/transform`,
    { method: "POST", token, body: { records }, timeoutMs: 60_000, validateResponse: (value) => assertFields(value, { estimator_id: "string", records: "array", output_feature_names: "array" }) },
  );
}

export function inverseTransformDimensionalityReduction(
  token: string,
  sessionId: string,
  artifactId: string,
  records: Array<Record<string, number>>,
): Promise<DimensionalityReductionInverseResponse> {
  return apiRequest<DimensionalityReductionInverseResponse, { records: Array<Record<string, number>> }>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/dimensionality-reduction/inverse-transform`,
    { method: "POST", token, body: { records }, timeoutMs: 60_000, validateResponse: (value) => assertFields(value, { estimator_id: "string", records: "array" }) },
  );
}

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
    validateResponse: (value) => assertFields(value, { predictions: "array", model_version_id: "string" }),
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
    validateResponse: (value) => assertFields(value, { supported: "boolean", contributions: "array" }),
    },
  );
}
