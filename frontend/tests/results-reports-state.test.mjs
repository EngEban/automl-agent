import assert from "node:assert/strict";
import test from "node:test";

import {
  evaluationMetricBars,
  latestArtifactsForRun,
  sessionLevelArtifactsForRun,
  unassociatedSessionArtifacts,
  metricPresentation,
  readEvaluation,
  readFeatureSelectionExecution,
} from "../src/features/results/results-state.ts";
import {
  availableReportFormats,
  GENERATE_REPORT_PROMPT,
  hasHtmlSignature,
  hasPdfSignature,
  reportGenerationState,
} from "../src/features/reports/report-state.ts";

test("evaluation keeps zero values, rejects malformed metrics, and distinguishes unavailable data", () => {
  const evaluation = readEvaluation({
    evaluation: {
      available: true,
      method: "stratified_holdout",
      test_rows: 0,
      metrics: { Accuracy: 0, F1_Weighted: 0.81234, broken: "0.5", infinite: Infinity, missing: null },
    },
    final_test_metrics: { MAE: 99 },
  });

  assert.equal(evaluation.available, true);
  assert.equal(evaluation.testRows, 0);
  assert.deepEqual(evaluation.metrics, { Accuracy: 0, F1_Weighted: 0.81234 });
  assert.deepEqual(readEvaluation({ evaluation: { available: true, metrics: { RMSE: NaN } } }), {
    available: false,
    method: null,
    testRows: null,
    metrics: {},
    perClass: [],
    confusion: null,
  });
});

test("evaluation parses per-class metrics and confusion matrix, rejecting malformed shapes", () => {
  const evaluation = readEvaluation({
    evaluation: {
      available: true,
      metrics: { Accuracy: 0.5 },
      per_class: [
        { label: "a", precision: 1 / 3, recall: 0.5, f1: 0.4, support: 2 },
        { label: 7, precision: 0, recall: 0, f1: 0, support: 0 },
        { label: "broken", precision: "high", recall: 0, f1: 0, support: 1 },
      ],
      confusion_matrix: { labels: ["a", "b"], matrix: [[1, 1], [2, 0]] },
    },
  });
  assert.deepEqual(evaluation.perClass.map((row) => row.label), ["a", "7"]);
  assert.deepEqual(evaluation.confusion, { labels: ["a", "b"], matrix: [[1, 1], [2, 0]] });
  const malformed = readEvaluation({
    evaluation: {
      available: true,
      metrics: { Accuracy: 0.5 },
      confusion_matrix: { labels: ["a", "b"], matrix: [[1]] },
    },
  });
  assert.equal(malformed.confusion, null);
});

test("metric presentation respects the stored task type for classification and regression", () => {
  assert.deepEqual(metricPresentation("classification", "Accuracy", 0), {
    showClassificationBar: true,
    guidance: null,
  });
  assert.deepEqual(metricPresentation("regression", "Accuracy", 0.9), {
    showClassificationBar: false,
    guidance: "Backend-reported metric",
  });
  assert.deepEqual(metricPresentation("regression", "RMSE", 0), {
    showClassificationBar: false,
    guidance: "Lower is better",
  });
  assert.deepEqual(metricPresentation("regression", "R2", -0.25), {
    showClassificationBar: false,
    guidance: "Higher is better",
  });
  assert.equal(metricPresentation(null, "Accuracy", 0.5).showClassificationBar, false);
});

test("metric visualization contains exactly the reported values with stable distinct classification colors", () => {
  const bars = evaluationMetricBars("classification", {
    Accuracy: 0,
    Precision: 0.75,
    Recall: 1,
    F1_Weighted: 0.5,
  });

  assert.deepEqual(bars.map((bar) => bar.name), ["Accuracy", "Precision", "Recall", "F1_Weighted"]);
  assert.deepEqual(bars.map((bar) => bar.fraction), [0, 0.75, 1, 0.5]);
  assert.equal(new Set(bars.map((bar) => bar.color)).size, 4);
  assert.deepEqual(evaluationMetricBars("classification", { Accuracy: 0 }).map((bar) => bar.value), [0]);
  assert.deepEqual(evaluationMetricBars("classification", {}).map((bar) => bar.value), []);
});

test("regression metric bars show relative magnitude without inventing a direction", () => {
  const bars = evaluationMetricBars("regression", { MAE: 2, RMSE: -4, R2: 0.25 });
  assert.deepEqual(bars.map((bar) => bar.fraction), [0.5, 1, 0.0625]);
});

test("automatic feature selection summary reports the final applied selector and fallback history", () => {
  const summary = readFeatureSelectionExecution({
    feature_selection_execution: {
      schema_version: 1,
      source: "simple_agent_auto_policy",
      policy: { policy_rule_id: "R4", policy_version: "1", config: { method: "variance_filter", threshold: 0 }, decision_reason: "Width is in the selector range." },
      dataset_fingerprint: { status: "available", sha256: "abc123" },
      outcome: "selector_applied",
      effective: {
        applied: true,
        method: "variance_filter",
        selected_feature_count: 18,
        excluded_feature_count: 22,
        feature_mapping_available: true,
        selected_original_feature_names: ["signal", 7, "category"],
      },
      attempts: [
        { method: "univariate_test", status: "selector_failed", failure_reason: "Safe failure summary." },
        { method: "variance_filter", status: "selector_applied" },
      ],
    },
  });

  assert.deepEqual(summary, {
    outcome: "selector_applied",
    source: "simple_agent_auto_policy",
    fallbackUsed: true,
    policyRuleId: "R4",
    policyVersion: "1",
    parameters: { method: "variance_filter", threshold: 0 },
    datasetFingerprint: "abc123",
    decisionReason: "Width is in the selector range.",
    effectiveMethod: "variance_filter",
    selectedFeatureCount: 18,
    excludedFeatureCount: 22,
    selectedOriginalFeatureNames: ["signal", "category"],
    featureMappingAvailable: true,
    attempts: [
      { method: "univariate_test", status: "selector_failed", failureReason: "Safe failure summary." },
      { method: "variance_filter", status: "selector_applied", failureReason: null },
    ],
  });
});

test("automatic feature selection summary distinguishes baseline decisions and failed-selector fallback", () => {
  const baseline = readFeatureSelectionExecution({
    feature_selection_execution: {
      schema_version: 1,
      source: "simple_agent_auto_policy",
      policy: { policy_rule_id: "R1", decision_reason: "At most 25 features." },
      outcome: "no_selection_required",
      effective: { applied: false, method: null },
      attempts: [{ method: "baseline", status: "baseline_used" }],
    },
  });
  const failed = readFeatureSelectionExecution({
    feature_selection_execution: {
      schema_version: 1,
      source: "simple_agent_auto_policy",
      outcome: "baseline_after_selection_failures",
      effective: { applied: false },
      attempts: [{ method: "univariate_test", status: "selector_failed" }],
    },
  });

  assert.equal(baseline?.outcome, "no_selection_required");
  assert.equal(baseline?.decisionReason, "At most 25 features.");
  assert.equal(failed?.outcome, "baseline_after_selection_failures");
  assert.equal(failed?.attempts[0]?.failureReason, null);
});

test("opted-out automatic selection is reported as the user's decision", () => {
  const summary = readFeatureSelectionExecution({
    feature_selection_execution: {
      schema_version: 1,
      source: "simple_agent_auto_policy",
      policy: { policy_version: "1", decision_reason: "Not applied because the user opted out." },
      outcome: "opted_out",
      effective: { applied: false, method: null, excluded_feature_count: 0 },
      attempts: [],
    },
  });
  assert.equal(summary?.outcome, "opted_out");
  assert.equal(summary?.excludedFeatureCount, 0);
  assert.equal(summary?.policyVersion, "1");
});

test("legacy, shadow, and malformed selection policy metadata is ignored", () => {
  assert.equal(readFeatureSelectionExecution({}), null);
  assert.equal(readFeatureSelectionExecution({ feature_selection_shadow: { policy_rule_id: "R4" } }), null);
  assert.equal(readFeatureSelectionExecution({
    feature_selection_execution: { schema_version: 1, source: "simple_agent_shadow_policy", outcome: "selector_applied" },
  }), null);
  assert.equal(readFeatureSelectionExecution({
    feature_selection_execution: { schema_version: 1, source: "simple_agent_auto_policy", outcome: "invented" },
  }), null);
});

test("all artifacts are isolated to the selected run and session mode keeps latest per type", () => {
  const artifacts = [
    { id: "notebook-old", artifact_type: "notebook", run_id: "run-old" },
    { id: "report-old", artifact_type: "report", run_id: "run-old" },
    { id: "cleaned-old", artifact_type: "cleaned_data", run_id: "run-old" },
    { id: "notebook-new", artifact_type: "notebook", run_id: "run-new" },
    { id: "report-new", artifact_type: "report", run_id: "run-new" },
    { id: "legacy-cleaned", artifact_type: "cleaned_data" },
  ];

  assert.deepEqual(
    latestArtifactsForRun(artifacts, "run-old"),
    [artifacts[0], artifacts[1], artifacts[2]],
  );
  assert.deepEqual(
    latestArtifactsForRun(artifacts, null),
    [artifacts[3], artifacts[4], artifacts[5]],
  );
  assert.deepEqual(
    latestArtifactsForRun([artifacts[5]], "run-old"),
    [],
  );
});

test("unassociated artifacts stay separate from the selected run", () => {
  const artifacts = [
    { id: "run-report", artifact_type: "report", run_id: "run-one" },
    { id: "legacy-report", artifact_type: "report", run_id: null },
    { id: "legacy-cleaned", artifact_type: "cleaned_data" },
    { id: "other-run-notebook", artifact_type: "notebook", run_id: "run-two" },
  ];

  assert.deepEqual(
    sessionLevelArtifactsForRun(artifacts, "run-one"),
    [artifacts[1], artifacts[2]],
  );
  assert.deepEqual(sessionLevelArtifactsForRun(artifacts, null), []);
  assert.deepEqual(unassociatedSessionArtifacts(artifacts), [artifacts[1], artifacts[2]]);
});

test("report formats are allowlisted and report progress follows the latest persisted event", async () => {
  assert.deepEqual(availableReportFormats(["pdf", "exe", "html", "pdf", null]), ["pdf", "html"]);
  assert.equal(availableReportFormats("pdf").length, 0);
  assert.equal(reportGenerationState([
    { event_type: "report.completed", sequence: 8 },
    { event_type: "report.started", sequence: 5 },
  ]), "completed");
  assert.equal(reportGenerationState([{ event_type: "report.failed", sequence: 3 }]), "failed");
  assert.equal(reportGenerationState([{ event_type: "training.completed", sequence: 3 }]), null);
  assert.match(GENERATE_REPORT_PROMPT, /report/i);
  assert.equal(await hasPdfSignature(new Blob(["%PDF-1.7"])), true);
  assert.equal(await hasPdfSignature(new Blob(["<html>"])), false);
  assert.equal(await hasHtmlSignature(new Blob(["\uFEFF  <!doctype html><html>"])), true);
  assert.equal(await hasHtmlSignature(new Blob(["not a report"])), false);
});
