import assert from "node:assert/strict";
import test from "node:test";

import {
  featureSelectionDisplay,
  playgroundBadgeLabel,
  playgroundFeatureSelectionBadges,
  truncationNote,
} from "../src/features/models/feature-selection-registry-state.ts";

function summary(overrides = {}) {
  return {
    enabled: true,
    method: "mutual_information",
    configuration: { top_k: 2, min_features: 1 },
    input_features: 5,
    retained_features: 2,
    selected: {
      rows: [
        { name: "num__alpha", source_feature: "alpha", score: 0.4, rank: 1 },
        { name: "cat__city_paris", source_feature: "city", score: 0.3, rank: 2 },
      ],
      shown: 2,
      recorded: 2,
      total: 9,
      recorded_truncated: 7,
      display_truncated: 0,
    },
    excluded: {
      rows: [
        { name: "cat__city_rome", source_feature: "city", score: 0.1, rank: 3 },
        { name: "num__beta", source_feature: "beta", score: 0.05, rank: 4 },
      ],
      shown: 2,
      recorded: 2,
      total: 2,
      recorded_truncated: 0,
      display_truncated: 0,
    },
    original_feature_mapping: {
      available: true,
      mapping_method: "fitted_transformer_spans_and_metadata",
      rows: [],
      shown: 0,
      total: 4,
      display_truncated: 4,
      uncertainties: [],
    },
    ...overrides,
  };
}

test("applied selector display carries source, fallback and benchmark", () => {
  const display = featureSelectionDisplay({
    metrics: {
      feature_selection: summary(),
      feature_selection_execution: {
        source: "advanced_recommendation",
        outcome: "selector_applied_after_fallback",
        fallback_used: true,
        policy: { policy_version: "1", decision_reason: "Approved." },
        attempts: [
          { attempt: 1, method: "chi2", status: "selector_failed" },
          { attempt: 2, method: "mutual_information", status: "selector_applied" },
        ],
        benchmark_provenance: {
          benchmark_id: "bench-1",
          benchmark_fingerprint: "b".repeat(64),
          rank: 1,
        },
      },
    },
    training_configuration: {},
  });
  assert.equal(display.statusLabel, "Selector applied: mutual_information");
  assert.equal(display.sourceLabel, "Advanced approved recommendation");
  assert.equal(display.execution.benchmark_provenance.benchmark_id, "bench-1");
  assert.equal(display.summary.selected.recorded_truncated, 7);
});

test("opt-out, shadow-only and unrecorded states are explicit", () => {
  const optedOut = featureSelectionDisplay({
    metrics: {
      feature_selection: { enabled: false },
      feature_selection_execution: {
        source: "simple_agent_auto_policy",
        outcome: "opted_out",
        opt_out: { reason: "Turned off." },
      },
    },
  });
  assert.match(optedOut.statusLabel, /opted out/);

  const shadowOnly = featureSelectionDisplay({
    metrics: {
      feature_selection: { enabled: false },
      feature_selection_shadow: {
        applied: false,
        status: "resolved",
        proposed_method: "variance_filter",
        policy_version: "1",
      },
    },
  });
  assert.equal(shadowOnly.statusLabel, "Not applied: baseline trained");
  assert.equal(shadowOnly.shadow.proposed_method, "variance_filter");

  const unrecorded = featureSelectionDisplay({ metrics: {} });
  assert.match(unrecorded.statusLabel, /not recorded/);
});

test("truncation is announced, never silent", () => {
  const display = featureSelectionDisplay({
    metrics: { feature_selection: summary() },
  });
  const note = truncationNote(display.summary.selected);
  assert.match(note, /Showing 2 of 9/);
  assert.match(note, /7 truncated when recorded/);
  assert.equal(truncationNote(display.summary.excluded), null);
});

test("playground badges distinguish selected, partial and excluded sources", () => {
  const display = featureSelectionDisplay({
    metrics: { feature_selection: summary() },
  });
  const badges = playgroundFeatureSelectionBadges(display);
  assert.equal(badges.get("alpha"), "selected");
  assert.equal(badges.get("city"), "partially_selected");
  assert.equal(badges.get("beta"), "excluded");
  assert.equal(badges.has("gamma"), false);
  assert.equal(playgroundBadgeLabel("excluded"), "Excluded by feature selection");
});

test("SFS selection order parses without inventing ranks", () => {
  const display = featureSelectionDisplay({
    metrics: {
      feature_selection: summary({
        method: "sfs",
        importance_scores_available: false,
        selection_order: [
          { step: 1, action: "added", feature: "alpha" },
          { step: 2, action: "added", feature: "city" },
        ],
        selected: {
          rows: [{ name: "alpha", source_feature: "alpha" }],
          shown: 1, recorded: 1, total: 1,
          recorded_truncated: 0, display_truncated: 0,
        },
      }),
    },
  });
  assert.equal(display.summary.selection_order.length, 2);
  assert.equal(display.summary.selected.rows[0].rank, undefined);
  assert.equal(display.summary.importance_scores_available, false);
});
