import { apiRequest } from "@/lib/api/client";
import { payloadFingerprint, withIntentKey } from "@/lib/idempotency";
import { assertFields } from "@/lib/api/response-validation";

// FE-M3
const validateRecommendation = (value: unknown) => assertFields(value, {
  recommendation_id: "nonempty-string", decision_reason: "string",
  decision_inputs: "object", planned_fallback_chain: "array",
});
import type {
  FeatureSelectionRecommendation,
  FeatureSelectionRecommendationRequest,
} from "@/types/api";

/** Durable Advanced recommendation lifecycle endpoints (no mock data). */
export function createFeatureSelectionRecommendation(
  token: string,
  request: FeatureSelectionRecommendationRequest,
): Promise<FeatureSelectionRecommendation> {
  return withIntentKey("fs-recommendation", payloadFingerprint(request), (key) =>
    apiRequest<FeatureSelectionRecommendation, FeatureSelectionRecommendationRequest>(
      "/feature-selection/recommendation",
      {
        method: "POST",
        token,
        body: request,
        headers: { "Idempotency-Key": key },
        // Recommendation creation computes fingerprints/proposals synchronously.
        timeoutMs: 300_000,
        validateResponse: validateRecommendation,
      },
    ));
}

export function getFeatureSelectionRecommendation(
  token: string,
  recommendationId: string,
): Promise<FeatureSelectionRecommendation> {
  return apiRequest<FeatureSelectionRecommendation>(
    `/feature-selection/recommendations/${encodeURIComponent(recommendationId)}`,
    { token, validateResponse: validateRecommendation },
  );
}

export function approveFeatureSelectionRecommendation(
  token: string,
  recommendationId: string,
): Promise<FeatureSelectionRecommendation> {
  return apiRequest<FeatureSelectionRecommendation>(
    `/feature-selection/recommendations/${encodeURIComponent(recommendationId)}/approve`,
    { method: "POST", token, validateResponse: validateRecommendation },
  );
}

export function rejectFeatureSelectionRecommendation(
  token: string,
  recommendationId: string,
): Promise<FeatureSelectionRecommendation> {
  return apiRequest<FeatureSelectionRecommendation>(
    `/feature-selection/recommendations/${encodeURIComponent(recommendationId)}/reject`,
    { method: "POST", token, validateResponse: validateRecommendation },
  );
}
