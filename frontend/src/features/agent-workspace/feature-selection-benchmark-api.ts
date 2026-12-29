import { apiRequest } from "@/lib/api/client";
import { payloadFingerprint, withIntentKey } from "@/lib/idempotency";
import { assertFields } from "@/lib/api/response-validation";

// FE-M3
const validateBenchmark = (value: unknown) => assertFields(value, {
  benchmark_id: "nonempty-string", session_id: "nonempty-string",
  status: "nonempty-string", cv_folds: "number",
});
import type {
  FeatureSelectionBenchmark,
  FeatureSelectionBenchmarkAdoptionResponse,
  FeatureSelectionBenchmarkListResponse,
  FeatureSelectionBenchmarkRequest,
} from "@/types/api";

/** Durable P3 benchmark endpoints (no mock data, no direct execution). */
export function createFeatureSelectionBenchmark(
  token: string,
  request: FeatureSelectionBenchmarkRequest,
): Promise<FeatureSelectionBenchmark> {
  return withIntentKey("fs-benchmark", payloadFingerprint(request), (key) =>
    apiRequest<FeatureSelectionBenchmark, FeatureSelectionBenchmarkRequest>(
      "/feature-selection/benchmarks",
      {
        method: "POST",
        token,
        body: request,
        timeoutMs: 60_000,
        headers: { "Idempotency-Key": key },
        validateResponse: validateBenchmark,
      },
    ));
}

export function listFeatureSelectionBenchmarks(
  token: string,
  sessionId: string,
  limit = 5,
  signal?: AbortSignal,
): Promise<FeatureSelectionBenchmarkListResponse> {
  const params = new URLSearchParams({
    session_id: sessionId,
    limit: String(limit),
  });
  return apiRequest<FeatureSelectionBenchmarkListResponse>(
    `/feature-selection/benchmarks?${params.toString()}`,
    {
      token, signal,
      validateResponse: (value) => assertFields(value, { benchmarks: "array" }),
    },
  );
}

export function getFeatureSelectionBenchmark(
  token: string,
  benchmarkId: string,
  signal?: AbortSignal,
): Promise<FeatureSelectionBenchmark> {
  return apiRequest<FeatureSelectionBenchmark>(
    `/feature-selection/benchmarks/${encodeURIComponent(benchmarkId)}`,
    { token, signal, validateResponse: validateBenchmark },
  );
}

export function cancelFeatureSelectionBenchmark(
  token: string,
  benchmarkId: string,
): Promise<FeatureSelectionBenchmark> {
  return apiRequest<FeatureSelectionBenchmark>(
    `/feature-selection/benchmarks/${encodeURIComponent(benchmarkId)}/cancel`,
    { method: "POST", token, validateResponse: validateBenchmark },
  );
}

/**
 * Convert a completed candidate into a pending P2 recommendation. This
 * never approves or executes the selector; approval happens in the
 * Advanced recommendation panel.
 */
export function adoptFeatureSelectionBenchmarkCandidate(
  token: string,
  benchmarkId: string,
  candidateId: string,
): Promise<FeatureSelectionBenchmarkAdoptionResponse> {
  return apiRequest<FeatureSelectionBenchmarkAdoptionResponse>(
    `/feature-selection/benchmarks/${encodeURIComponent(benchmarkId)}/candidates/${encodeURIComponent(candidateId)}/adopt`,
    {
      method: "POST", token,
      validateResponse: (value) => assertFields(value, {
        benchmark_id: "nonempty-string", candidate_id: "nonempty-string",
        recommendation: "object",
      }),
    },
  );
}
