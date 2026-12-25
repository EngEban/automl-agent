import type {
  AnalysisOptions,
  FeatureSelectionConfig,
  FeatureSelectionRecommendation,
  FeatureSelectionRecommendationRequest,
} from "@/types/api";

/**
 * Pure helpers for the Advanced Feature Selection recommendation panel.
 * The recommendation request must carry exactly the training options the
 * approved plan will later be reserved against (minus the selector itself),
 * or the backend freshness check will mark it stale.
 */
export function buildRecommendationRequest(
  sessionId: string,
  options: AnalysisOptions,
  selectionRequest: FeatureSelectionRecommendationRequest["selection_request"],
): FeatureSelectionRecommendationRequest {
  const trainingOptions = { ...options };
  delete trainingOptions.feature_selection;
  delete trainingOptions.feature_selection_opt_out;
  delete trainingOptions.feature_selection_recommendation_id;
  return {
    session_id: sessionId,
    selection_request: selectionRequest,
    options: trainingOptions,
  };
}

/** Options snapshot a recommendation was requested with, for change checks. */
export function recommendationOptionsKey(options: AnalysisOptions): string {
  const request = buildRecommendationRequest("", options, { mode: "auto" });
  // Turning the opt-out on after approval contradicts the approval, so it
  // counts as a context change even though it is not sent with the request.
  return JSON.stringify({
    ...request.options,
    feature_selection_opt_out: options.feature_selection_opt_out ?? null,
  });
}

export function recommendationMatchesOptions(
  snapshotKey: string,
  options: AnalysisOptions,
): boolean {
  return snapshotKey === recommendationOptionsKey(options);
}

/**
 * Training options for an approved recommendation: the stored configuration
 * replaces any manual selector, so only the recommendation reference (plus
 * the unchanged training context) is sent.
 */
export function optionsWithApprovedRecommendation(
  options: AnalysisOptions,
  recommendationId: string,
): AnalysisOptions {
  const rest = { ...options };
  delete rest.feature_selection;
  delete rest.feature_selection_opt_out;
  return { ...rest, feature_selection_recommendation_id: recommendationId };
}

export function canApproveRecommendation(
  recommendation: FeatureSelectionRecommendation | null,
): boolean {
  return recommendation?.lifecycle_status === "pending";
}

export function canRejectRecommendation(
  recommendation: FeatureSelectionRecommendation | null,
): boolean {
  return recommendation?.lifecycle_status === "pending";
}

export function isRecommendationUsable(
  recommendation: FeatureSelectionRecommendation | null,
): boolean {
  return recommendation?.lifecycle_status === "approved";
}

export function recommendationLifecycleLabel(
  recommendation: FeatureSelectionRecommendation,
): string {
  switch (recommendation.lifecycle_status) {
    case "pending":
      return "Awaiting your approval";
    case "approved":
      return recommendation.released_at
        ? "Approved — released after a failed or cancelled run, ready to reuse"
        : "Approved — will be reserved for the next Advanced training run";
    case "reserved":
      return "Reserved for a running training run";
    case "rejected":
      return "Rejected";
    case "expired":
      return "Expired — request a new recommendation";
    case "stale":
      return "Stale — the dataset or training context changed";
    case "consumed":
      return "Used by a completed training run";
  }
}

export function shortFingerprint(
  recommendation: FeatureSelectionRecommendation,
): string {
  const fingerprint = recommendation.dataset_fingerprint;
  if (fingerprint.status !== "available" || !fingerprint.sha256) {
    return "unavailable";
  }
  return `${fingerprint.sha256.slice(0, 12)}…`;
}

export function featureSelectionConfigSummary(
  config: FeatureSelectionConfig | null,
): string {
  if (!config) return "No selector (baseline)";
  const parts = [config.method.replaceAll("_", " ")];
  if (config.top_k != null) parts.push(`top_k ${config.top_k}`);
  if (config.threshold != null) parts.push(`threshold ${config.threshold}`);
  if (config.min_features != null && config.min_features !== 1) {
    parts.push(`min_features ${config.min_features}`);
  }
  if (config.n_estimators != null) parts.push(`${config.n_estimators} trees`);
  if (config.alpha != null) parts.push(`alpha ${config.alpha}`);
  if (config.C != null) parts.push(`C ${config.C}`);
  if (config.max_iter != null) parts.push(`max_iter ${config.max_iter}`);
  if (config.step != null) parts.push(`step ${config.step}`);
  if (config.direction) parts.push(config.direction);
  return parts.join(" · ");
}

export function plannedAttemptsSummary(
  recommendation: FeatureSelectionRecommendation,
): string[] {
  return recommendation.planned_fallback_attempts.map((attempt, index) => {
    const label =
      attempt.method === "baseline"
        ? "Baseline (no selector)"
        : featureSelectionConfigSummary(attempt.configuration);
    return `${index + 1}. ${label}${attempt.policy_selected ? " (approved)" : " (fallback)"}`;
  });
}

export function recommendationExpiryLabel(
  recommendation: FeatureSelectionRecommendation,
  now: Date = new Date(),
): string | null {
  if (!recommendation.expires_at) return null;
  const expires = new Date(recommendation.expires_at);
  if (Number.isNaN(expires.getTime())) return null;
  const minutes = Math.round((expires.getTime() - now.getTime()) / 60_000);
  if (minutes <= 0) return "Expired";
  if (minutes < 60) return `Expires in ${minutes} min`;
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest ? `Expires in ${hours} h ${rest} min` : `Expires in ${hours} h`;
}
