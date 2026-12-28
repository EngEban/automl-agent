import assert from "node:assert/strict";
import test from "node:test";

import {
  buildRecommendationRequest,
  canApproveRecommendation,
  canRejectRecommendation,
  featureSelectionConfigSummary,
  isRecommendationUsable,
  optionsWithApprovedRecommendation,
  plannedAttemptsSummary,
  recommendationExpiryLabel,
  recommendationLifecycleLabel,
  recommendationMatchesOptions,
  recommendationOptionsKey,
  shortFingerprint,
} from "../src/features/agent-workspace/feature-selection-recommendation-state.ts";
import { readFeatureSelectionExecution } from "../src/features/results/results-state.ts";

const options = {
  target_column: "label",
  task_type: "classification",
  feature_selection: { method: "rfe", top_k: 5 },
  preprocessing: { scaling: "standard" },
  cv_folds: 3,
};

function recommendation(overrides = {}) {
  return {
    recommendation_id: "11111111-1111-4111-8111-111111111111",
    request_mode: "auto",
    proposed_configuration: { method: "univariate_test", top_k: 20, min_features: 1 },
    policy_version: "1",
    policy_rule_id: "R4",
    decision_reason: "Width is in the selector range.",
    estimated_transformed_width: 40,
    planned_fallback_chain: ["univariate_test", "variance_filter", "baseline"],
    planned_fallback_attempts: [
      { method: "univariate_test", configuration: { method: "univariate_test", top_k: 20 }, policy_selected: true },
      { method: "variance_filter", configuration: { method: "variance_filter", threshold: 0 }, policy_selected: false },
      { method: "baseline", configuration: null, policy_selected: false },
    ],
    dataset_fingerprint: {
      status: "available",
      algorithm: "sha256:melyron-dataframe-v1",
      sha256: "abcdef0123456789".repeat(4),
      reason: null,
      row_count: 180,
      column_count: 41,
    },
    applicability_status: "applicable",
    applicability_reason: "Compatible.",
    lifecycle_status: "pending",
    expires_at: "2026-12-25T10:00:00Z",
    released_at: null,
    release_reason: null,
    reservation_count: 0,
    ...overrides,
  };
}

test("recommendation request carries training context without the selector", () => {
  const request = buildRecommendationRequest("session-1", options, { mode: "auto" });
  assert.deepEqual(request, {
    session_id: "session-1",
    selection_request: { mode: "auto" },
    options: {
      target_column: "label",
      task_type: "classification",
      preprocessing: { scaling: "standard" },
      cv_folds: 3,
    },
  });
  const manual = buildRecommendationRequest("session-1", options, {
    mode: "manual",
    config: { method: "rfe", top_k: 5 },
  });
  assert.equal(manual.selection_request.mode, "manual");
  assert.equal("feature_selection" in manual.options, false);
});

test("approved recommendation replaces manual selector and opt-out in training options", () => {
  assert.deepEqual(
    optionsWithApprovedRecommendation(
      { ...options, feature_selection_opt_out: true },
      "rec-1",
    ),
    {
      target_column: "label",
      task_type: "classification",
      preprocessing: { scaling: "standard" },
      cv_folds: 3,
      feature_selection_recommendation_id: "rec-1",
    },
  );
});

test("options snapshot detects context and opt-out changes", () => {
  const key = recommendationOptionsKey(options);
  assert.equal(recommendationMatchesOptions(key, { ...options }), true);
  // Manual draft tweaks are not part of the approved context.
  assert.equal(
    recommendationMatchesOptions(key, {
      ...options,
      feature_selection: { method: "chi2", top_k: 3 },
    }),
    true,
  );
  assert.equal(recommendationMatchesOptions(key, { ...options, cv_folds: 5 }), false);
  assert.equal(
    recommendationMatchesOptions(key, { ...options, feature_selection_opt_out: true }),
    false,
  );
});

test("lifecycle helpers gate approve, reject, and use", () => {
  const pending = recommendation();
  assert.equal(canApproveRecommendation(pending), true);
  assert.equal(canRejectRecommendation(pending), true);
  assert.equal(isRecommendationUsable(pending), false);
  const approved = recommendation({ lifecycle_status: "approved" });
  assert.equal(canApproveRecommendation(approved), false);
  assert.equal(isRecommendationUsable(approved), true);
  for (const status of ["reserved", "rejected", "expired", "stale", "consumed"]) {
    const settled = recommendation({ lifecycle_status: status });
    assert.equal(canApproveRecommendation(settled), false, status);
    assert.equal(isRecommendationUsable(settled), false, status);
    assert.ok(recommendationLifecycleLabel(settled).length > 0, status);
  }
  const released = recommendation({
    lifecycle_status: "approved",
    released_at: "2026-12-25T09:00:00Z",
    release_reason: "training_failed",
  });
  assert.match(recommendationLifecycleLabel(released), /released/);
});

test("display summaries show method, plan, fingerprint, and expiry", () => {
  const pending = recommendation();
  assert.equal(
    featureSelectionConfigSummary(pending.proposed_configuration),
    "univariate test · top_k 20",
  );
  assert.equal(featureSelectionConfigSummary(null), "No selector (baseline)");
  assert.deepEqual(plannedAttemptsSummary(pending), [
    "1. univariate test · top_k 20 (approved)",
    "2. variance filter · threshold 0 (fallback)",
    "3. Baseline (no selector) (fallback)",
  ]);
  assert.equal(shortFingerprint(pending), "abcdef012345…");
  assert.equal(
    recommendationExpiryLabel(pending, new Date("2026-12-25T08:30:00Z")),
    "Expires in 1 h 30 min",
  );
  assert.equal(
    recommendationExpiryLabel(pending, new Date("2026-12-25T10:01:00Z")),
    "Expired",
  );
});

test("results reader accepts advanced recommendation execution with fallback", () => {
  const summary = readFeatureSelectionExecution({
    feature_selection_execution: {
      schema_version: 1,
      source: "advanced_recommendation",
      recommendation_id: "11111111-1111-4111-8111-111111111111",
      policy: {
        policy_rule_id: "R4",
        policy_version: "1",
        config: { method: "univariate_test", top_k: 20 },
        decision_reason: "Width is in the selector range.",
      },
      dataset_fingerprint: { status: "available", sha256: "abc123" },
      outcome: "selector_applied_after_fallback",
      fallback_used: true,
      effective: {
        applied: true,
        method: "variance_filter",
        configuration: { method: "variance_filter", threshold: 0 },
        selected_feature_count: 30,
        excluded_feature_count: 10,
        feature_mapping_available: false,
        selected_original_feature_names: [],
      },
      attempts: [
        { method: "univariate_test", status: "selector_failed", failure_reason: "safe" },
        { method: "variance_filter", status: "selector_applied" },
      ],
    },
  });
  assert.equal(summary.source, "advanced_recommendation");
  assert.equal(summary.outcome, "selector_applied_after_fallback");
  assert.equal(summary.fallbackUsed, true);
  assert.equal(summary.effectiveMethod, "variance_filter");
  assert.equal(summary.attempts.length, 2);
});
