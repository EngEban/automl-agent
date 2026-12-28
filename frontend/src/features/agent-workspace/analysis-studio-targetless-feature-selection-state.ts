import type { TargetlessFeatureSelectionConfig } from "@/types/api";

/**
 * Targetless (unsupervised) feature selection draft shared by clustering,
 * anomaly detection, dimensionality reduction, and the composite workflow.
 *
 * Only the two label-free methods exist here. Supervised methods
 * (mutual_information, univariate_test, chi2, extra_trees, l1_model, rfe,
 * sfs) are deliberately not representable, so they can never be offered or
 * sent for an unsupervised task.
 */
export type TargetlessFeatureSelectionMethod =
  | "variance_filter"
  | "correlation_filter";

export const TARGETLESS_FEATURE_SELECTION_METHODS: readonly TargetlessFeatureSelectionMethod[] = [
  "variance_filter",
  "correlation_filter",
];

export interface TargetlessFeatureSelectionDraft {
  enabled: boolean;
  method: TargetlessFeatureSelectionMethod;
  threshold: string;
  topK: string;
  minFeatures: string;
}

export const DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT: TargetlessFeatureSelectionDraft = {
  enabled: false,
  method: "variance_filter",
  threshold: "0",
  topK: "",
  minFeatures: "1",
};

export function isTargetlessFeatureSelectionMethod(
  value: unknown,
): value is TargetlessFeatureSelectionMethod {
  return value === "variance_filter" || value === "correlation_filter";
}

/**
 * Validate a runtime config object against the strict backend contract.
 * Returns the normalized config, or null when it is not executable
 * (unknown/supervised method, extra keys, out-of-range parameters).
 */
export function validateTargetlessFeatureSelectionConfig(
  value: unknown,
): TargetlessFeatureSelectionConfig | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const allowed = new Set(["method", "threshold", "top_k", "min_features"]);
  if (Object.keys(record).some((key) => !allowed.has(key))) return null;
  if (!isTargetlessFeatureSelectionMethod(record.method)) return null;
  const method = record.method;

  let threshold: number | null = null;
  if (record.threshold !== undefined && record.threshold !== null) {
    if (typeof record.threshold !== "number" || !Number.isFinite(record.threshold)) return null;
    threshold = record.threshold;
  }
  if (threshold === null) {
    threshold = method === "variance_filter" ? 0 : 0.95;
  }
  if (threshold < 0) return null;
  if (method === "correlation_filter" && threshold > 1) return null;

  let topK: number | null = null;
  if (record.top_k !== undefined && record.top_k !== null) {
    if (
      typeof record.top_k !== "number"
      || !Number.isInteger(record.top_k)
      || record.top_k < 1
      || record.top_k > 300
    ) return null;
    topK = record.top_k;
  }

  let minFeatures = 1;
  if (record.min_features !== undefined && record.min_features !== null) {
    if (
      typeof record.min_features !== "number"
      || !Number.isInteger(record.min_features)
      || record.min_features < 1
      || record.min_features > 300
    ) return null;
    minFeatures = record.min_features;
  }
  if (topK !== null && minFeatures > topK) return null;

  return {
    method,
    threshold,
    ...(topK !== null ? { top_k: topK } : {}),
    min_features: minFeatures,
  };
}

/**
 * Convert a UI draft to a request config.
 * - `null` means feature selection is disabled (omit it from the request).
 * - `undefined` means the draft is invalid and the request must not start.
 */
export function targetlessFeatureSelectionConfigFromDraft(
  draft: TargetlessFeatureSelectionDraft,
): TargetlessFeatureSelectionConfig | null | undefined {
  if (!draft.enabled) return null;
  if (!isTargetlessFeatureSelectionMethod(draft.method)) return undefined;

  const thresholdText = draft.threshold.trim();
  const threshold = thresholdText === "" ? null : Number(thresholdText);
  if (threshold !== null && !Number.isFinite(threshold)) return undefined;

  const topKText = draft.topK.trim();
  const topK = topKText === "" ? null : Number(topKText);
  if (topK !== null && !Number.isFinite(topK)) return undefined;

  const minFeaturesText = draft.minFeatures.trim();
  const minFeatures = minFeaturesText === "" ? 1 : Number(minFeaturesText);
  if (!Number.isFinite(minFeatures)) return undefined;

  return validateTargetlessFeatureSelectionConfig({
    method: draft.method,
    threshold,
    top_k: topK,
    min_features: minFeatures,
  }) ?? undefined;
}

export function targetlessFeatureSelectionSummary(
  draft: TargetlessFeatureSelectionDraft,
): string {
  if (!draft.enabled) return "Feature selection off";
  const config = targetlessFeatureSelectionConfigFromDraft(draft);
  if (!config) return "Feature selection settings are invalid";
  const method = config.method === "variance_filter" ? "Variance filter" : "Correlation filter";
  return `${method} · threshold ${config.threshold}`
    + (config.top_k ? ` · top ${config.top_k}` : "")
    + ` · at least ${config.min_features ?? 1} feature(s)`;
}
