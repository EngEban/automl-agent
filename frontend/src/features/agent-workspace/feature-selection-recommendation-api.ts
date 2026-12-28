import { apiRequest } from "@/lib/api/client";
import { payloadFingerprint, withIntentKey } from "@/lib/idempotency";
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
      },
    ));
}

export function getFeatureSelectionRecommendation(
  token: string,
  recommendationId: string,
): Promise<FeatureSelectionRecommendation> {
  return apiRequest<FeatureSelectionRecommendation>(
    `/feature-selection/recommendations/${encodeURIComponent(recommendationId)}`,
    { token },
  );
}

export function approveFeatureSelectionRecommendation(
  token: string,
  recommendationId: string,
): Promise<FeatureSelectionRecommendation> {
  return apiRequest<FeatureSelectionRecommendation>(
    `/feature-selection/recommendations/${encodeURIComponent(recommendationId)}/approve`,
    { method: "POST", token },
  );
}

export function rejectFeatureSelectionRecommendation(
  token: string,
  recommendationId: string,
): Promise<FeatureSelectionRecommendation> {
  return apiRequest<FeatureSelectionRecommendation>(
    `/feature-selection/recommendations/${encodeURIComponent(recommendationId)}/reject`,
    { method: "POST", token },
  );
}
