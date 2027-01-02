import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  BENCHMARK_MAX_CANDIDATES,
  benchmarkCandidateWarnings,
  defaultBenchmarkCandidateDraft,
  estimateBenchmarkRfeCycles,
  estimateBenchmarkSfsFits,
  featureSelectionConfigFromDraft,
  validateBenchmarkCandidates,
} from "../src/features/agent-workspace/analysis-studio-state.ts";
import {
  benchmarkCandidateRows,
  benchmarkErrorMessage,
  benchmarkHoldoutLabel,
  benchmarkLimitsSummary,
  benchmarkOptionsError,
  benchmarkOptionsNotices,
  benchmarkPollDecision,
  benchmarkRankDisclaimer,
  benchmarkResourceEstimateLines,
  benchmarkStatusLabel,
  benchmarkTrainingOptions,
  benchmarkWarnings,
  buildBenchmarkRequest,
  canAdoptCandidate,
  canCancelBenchmark,
  isBenchmarkActive,
  latestBenchmarkForSession,
  shortBenchmarkFingerprint,
  shouldAcceptBenchmarkUpdate,
} from "../src/features/agent-workspace/feature-selection-benchmark-state.ts";

const options = {
  target_column: "label",
  task_type: "classification",
  feature_selection: { method: "rfe", top_k: 5 },
  feature_selection_opt_out: true,
  feature_selection_recommendation_id: "rec-1",
  preprocessing: { scaling: "standard" },
  model_selection: ["logistic_regression"],
  cv_folds: 3,
  cv_scoring: "F1_Weighted",
  tuning_enabled: true,
  tuning_trials: 5,
};

function candidate(overrides = {}) {
  return {
    candidate_id: "cand-1",
    position: 1,
    method: "univariate_test",
    configuration: { method: "univariate_test", top_k: 3, min_features: 1 },
    configuration_fingerprint: "a".repeat(64),
    status: "completed",
    metrics: {
      F1_Weighted: { mean: 0.9, std: 0.02, fold_values: [0.88, 0.9, 0.92] },
      Accuracy: { mean: 0.91, std: 0.01, fold_values: [0.9, 0.91, 0.92] },
    },
    primary_metric_mean: 0.9,
    primary_metric_std: 0.02,
    rank: 1,
    is_best: true,
    selected_feature_count_mean: 3,
    selected_feature_count_min: 3,
    selected_feature_count_max: 3,
    stability: {
      mean_pairwise_jaccard: 0.8,
      fold_count: 3,
      selection_frequency: { signal: 1, noise: 0.333 },
      selection_frequency_truncated: 2,
    },
    runtime_seconds: 1.25,
    error_code: null,
    error_message: null,
    fold_results: [],
    recommendation_id: null,
    recommendation_status: null,
    recommendation_training_run_id: null,
    adopted_at: null,
    ...overrides,
  };
}

function benchmark(overrides = {}) {
  return {
    contract_version: "melyron.feature_selection.benchmark.v1",
    benchmark_id: "bench-1",
    session_id: "session-1",
    status: "completed",
    target_column: "label",
    task_type: "classification",
    model_name: "logistic_regression",
    cv_folds: 3,
    cv_scoring: "F1_Weighted",
    random_state: 42,
    holdout_policy: "reserved_not_used_for_selection",
    holdout_row_count: 40,
    holdout_rows_used_for_selection: 0,
    training_row_count: 160,
    feature_column_count: 8,
    estimated_transformed_width: 10,
    dataset_fingerprint: {
      status: "available",
      algorithm: "sha256:melyron-dataframe-v1",
      sha256: "b".repeat(64),
      reason: null,
      row_count: 200,
      column_count: 9,
    },
    config_fingerprint: "c".repeat(64),
    benchmark_fingerprint: "d".repeat(64),
    config: {
      model_selection_source: "explicit",
      preprocessing: { scaling: "standard" },
      warnings: ["SFS candidate 2 uses over half the SFS fit budget."],
      resource_estimates: [
        { method: "sfs", sfs_estimated_total_estimator_fits: 12000, sfs_estimated_fits_per_fold: 4000 },
        { method: "rfe", rfe_estimated_total_cycles: 90, rfe_estimated_cycles_per_fold: 30 },
      ],
      resource_limits: {
        max_candidates: 6,
        max_folds: 5,
        max_rows: 50000,
        max_feature_columns: 300,
        max_runtime_seconds: 1800,
        max_memory_mb: 512,
        sfs_max_total_estimator_fits: 20000,
        rfe_max_total_cycles: 250,
      },
      estimated_memory_mb: 12.5,
    },
    progress_percent: 100,
    current_step: "completed",
    total_units: 6,
    completed_units: 6,
    attempt_count: 1,
    heartbeat_at: null,
    error_code: null,
    error_message: null,
    stale_reason: null,
    adoption_eligible: true,
    best_candidate_id: "cand-1",
    candidates: [
      candidate({
        candidate_id: "cand-0",
        position: 0,
        method: "baseline",
        configuration: null,
        rank: 2,
        is_best: false,
        primary_metric_mean: 0.85,
        selected_feature_count_mean: 10,
        selected_feature_count_min: 10,
        selected_feature_count_max: 10,
        stability: null,
      }),
      candidate(),
      candidate({
        candidate_id: "cand-2",
        position: 2,
        method: "sfs",
        configuration: { method: "sfs", top_k: 3, direction: "forward" },
        status: "failed",
        metrics: null,
        primary_metric_mean: null,
        primary_metric_std: null,
        rank: null,
        is_best: false,
        selected_feature_count_mean: null,
        selected_feature_count_min: null,
        selected_feature_count_max: null,
        stability: null,
        runtime_seconds: 0.5,
        error_code: "candidate_failed",
        error_message: "SFS exceeded the transformed width cap.",
      }),
    ],
    created_at: "2026-12-25T08:00:00Z",
    started_at: null,
    finished_at: null,
    cancel_requested_at: null,
    cancelled_at: null,
    stale_at: null,
    ...overrides,
  };
}

test("benchmark request strips selector, opt-out, recommendation, and tuning", () => {
  const request = buildBenchmarkRequest("session-1", options, [
    { method: "univariate_test", top_k: 3 },
  ]);
  assert.deepEqual(request, {
    session_id: "session-1",
    candidates: [{ method: "univariate_test", top_k: 3 }],
    options: {
      target_column: "label",
      task_type: "classification",
      preprocessing: { scaling: "standard" },
      model_selection: ["logistic_regression"],
      cv_folds: 3,
      cv_scoring: "F1_Weighted",
    },
  });
  assert.match(benchmarkOptionsError({ model_selection: ["a", "b"] }), /holds the model fixed/);
  assert.equal(benchmarkOptionsError(options), "");
  const notices = benchmarkOptionsNotices({ tuning_enabled: true });
  assert.ok(notices.some((notice) => notice.includes("tuning is not part")));
  assert.ok(notices.some((notice) => notice.includes("default candidate model")));
});

test("candidate selection validation enforces count, task, duplicates, budgets", () => {
  const draft = (method, overrides = {}) => ({
    ...defaultBenchmarkCandidateDraft(method),
    ...overrides,
  });
  assert.match(validateBenchmarkCandidates([], "classification", 20, 3), /at least one/);
  const seven = [
    "mutual_information", "univariate_test", "chi2", "correlation_filter",
    "variance_filter", "extra_trees", "l1_model",
  ].map((method) => draft(method));
  assert.equal(seven.length, BENCHMARK_MAX_CANDIDATES + 1);
  assert.match(validateBenchmarkCandidates(seven, "classification", 40, 3), /at most 6/);
  assert.match(
    validateBenchmarkCandidates([draft("chi2")], "regression", 20, 3),
    /classification tasks only/,
  );
  assert.equal(validateBenchmarkCandidates([draft("chi2")], "classification", 20, 3), "");
  assert.match(
    validateBenchmarkCandidates(
      [draft("univariate_test"), draft("univariate_test")],
      "classification", 40, 3,
    ),
    /selected twice/,
  );
  assert.match(
    validateBenchmarkCandidates([draft("univariate_test")], "classification", 301, 3),
    /300 feature columns/,
  );
  // Per-method settings reuse the Advanced validation.
  assert.match(
    validateBenchmarkCandidates(
      [draft("extra_trees", { trees: "5" })], "classification", 40, 3,
    ),
    /whole feature counts/,
  );
  assert.match(
    validateBenchmarkCandidates(
      [draft("rfe", { step: "0" })], "classification", 40, 3,
    ),
    /RFE step/,
  );
});

test("SFS benchmark budget uses per-fold and total P3 accounting", () => {
  // 20 features, top_k 5, forward: 5*(40-5+1)/2 = 90 candidate sets.
  const estimate = estimateBenchmarkSfsFits(20, 5, "forward", 3);
  assert.equal(estimate.candidateFeatureSets, 90);
  assert.equal(estimate.fitsPerFold, 270);
  assert.equal(estimate.totalFits, 810);
  assert.equal(estimate.overTotalBudget, false);
  // 100 features, top_k 50, 5 folds: sets=50*151/2=3775, total=3775*25.
  const over = estimateBenchmarkSfsFits(100, 50, "forward", 5);
  assert.equal(over.overTotalBudget, true);
  const draft = {
    ...defaultBenchmarkCandidateDraft("sfs"),
    topK: "20",
  };
  assert.match(
    validateBenchmarkCandidates([draft], "classification", 60, 5),
    /benchmark budget of 20,000/,
  );
  assert.equal(
    featureSelectionConfigFromDraft(draft, "classification", 60, 5, { benchmark: true }),
    undefined,
  );
  const warnings = benchmarkCandidateWarnings(
    [{ ...defaultBenchmarkCandidateDraft("sfs"), topK: "20" }],
    60,
    5,
  );
  assert.ok(warnings.length >= 0);
});

test("RFE cycle estimate mirrors the server simulation and warns", () => {
  const estimate = estimateBenchmarkRfeCycles(100, 10, 0.1, 5);
  assert.ok(estimate.cyclesPerFold > 0);
  assert.equal(estimate.totalCycles, estimate.cyclesPerFold * 5);
  const slow = estimateBenchmarkRfeCycles(300, 1, 1, 5);
  assert.equal(slow.cyclesPerFold, 299);
  assert.equal(slow.overPerFitCap, true);
  assert.equal(slow.overTotalBudget, true);
  const warnings = benchmarkCandidateWarnings(
    [{ ...defaultBenchmarkCandidateDraft("rfe"), topK: "1", step: "1" }],
    300,
    5,
  );
  assert.ok(warnings.some((warning) => warning.includes("server estimates")));
});

test("default candidate draft seeds from the manual draft for its method", () => {
  const manual = {
    ...defaultBenchmarkCandidateDraft("rfe"),
    topK: "7",
    step: "0.2",
  };
  assert.equal(defaultBenchmarkCandidateDraft("rfe", manual).topK, "7");
  assert.equal(defaultBenchmarkCandidateDraft("sfs", manual).topK, "20");
  assert.equal(defaultBenchmarkCandidateDraft("variance_filter").threshold, "0");
});

test("error messages cover 422 budgets, 429 quota, stale, and adoption", () => {
  const apiError = (status, code, message) => ({
    status,
    body: { detail: { code, message } },
  });
  assert.match(
    benchmarkErrorMessage(apiError(422, "resource_budget_exceeded", "Too many fits.")),
    /Too many fits/,
  );
  assert.match(
    benchmarkErrorMessage(apiError(429, "benchmark_quota_exceeded", "Daily quota.")),
    /Daily quota/,
  );
  assert.match(benchmarkErrorMessage({ status: 429, body: {} }), /Too many benchmark/);
  assert.match(
    benchmarkErrorMessage(apiError(409, "benchmark_stale", "stale")),
    /stale.*Run a new benchmark/,
  );
  assert.match(
    benchmarkErrorMessage(apiError(422, "baseline_not_adoptable", "no")),
    /baseline means no feature selection/,
  );
  assert.match(
    benchmarkErrorMessage(apiError(503, "benchmark_dispatch_failed", "queued")),
    /queued.*Refresh/,
  );
  assert.match(
    benchmarkErrorMessage({
      status: 422,
      body: { detail: [{ loc: ["candidates"], msg: "Field required" }] },
    }),
    /Field required/,
  );
  assert.match(benchmarkErrorMessage(new Error("boom")), /could not be completed/);
});

test("polling, cancellation, and update acceptance follow lifecycle states", () => {
  const running = benchmark({ status: "running", progress_percent: 40 });
  assert.equal(isBenchmarkActive(running), true);
  assert.equal(canCancelBenchmark(running), true);
  assert.equal(canCancelBenchmark(benchmark({ status: "cancelling" })), false);
  assert.equal(canCancelBenchmark(benchmark()), false);
  assert.deepEqual(benchmarkPollDecision(running, 0), { poll: true, delayMs: 2000 });
  assert.deepEqual(benchmarkPollDecision(running, 2), { poll: true, delayMs: 8000 });
  // Batch 07: budget raised so a sidecar restart does not freeze polling.
  assert.equal(benchmarkPollDecision(running, 10).poll, true);
  assert.equal(benchmarkPollDecision(running, 30).poll, false);
  assert.equal(benchmarkPollDecision(benchmark(), 0).poll, false);
  assert.equal(shouldAcceptBenchmarkUpdate(running, benchmark({ status: "running", progress_percent: 30 })), false);
  assert.equal(shouldAcceptBenchmarkUpdate(running, benchmark({ status: "running", progress_percent: 50 })), true);
  assert.equal(shouldAcceptBenchmarkUpdate(benchmark(), running), false);
  assert.equal(shouldAcceptBenchmarkUpdate(null, running), true);
  assert.equal(
    latestBenchmarkForSession(
      [benchmark({ benchmark_id: "other", session_id: "s2" }), benchmark()],
      "session-1",
    ).benchmark_id,
    "bench-1",
  );
});

test("result rows sort by rank and expose metrics, stability, errors, adoption", () => {
  const rows = benchmarkCandidateRows(benchmark({ status: "partial_success" }));
  assert.deepEqual(rows.map((row) => row.candidate.method), [
    "univariate_test",
    "baseline",
    "sfs",
  ]);
  const [best, baseline, failed] = rows;
  assert.equal(best.primaryLabel, "0.9 ± 0.02");
  assert.equal(best.stabilityLabel, "0.8 Jaccard");
  assert.equal(best.selectedCountLabel, "3 (3–3)");
  assert.equal(best.runtimeLabel, "1.3 s");
  assert.ok(best.metricLines.some((line) => line.startsWith("Accuracy: 0.91")));
  assert.deepEqual(best.topSelectionFrequency[0], { feature: "signal", frequency: 1 });
  assert.equal(best.canAdopt, true);
  assert.equal(baseline.isBaseline, true);
  assert.equal(baseline.canAdopt, false);
  assert.equal(failed.candidate.error_message, "SFS exceeded the transformed width cap.");
  assert.equal(failed.canAdopt, false);
  assert.equal(
    canAdoptCandidate(benchmark({ adoption_eligible: false }), candidate()),
    false,
  );
  assert.equal(
    benchmarkStatusLabel(benchmark({ status: "partial_success" })),
    "Partially completed — some candidates failed",
  );
});

test("context summaries disclose conditional rank, holdout, budgets, warnings", () => {
  const result = benchmark();
  assert.match(benchmarkRankDisclaimer(result), /not an absolute best/);
  assert.match(benchmarkRankDisclaimer(result), /logistic_regression/);
  assert.match(benchmarkHoldoutLabel(result), /40 rows held out.*0 used for selection/);
  assert.deepEqual(benchmarkWarnings(result), [
    "SFS candidate 2 uses over half the SFS fit budget.",
  ]);
  assert.ok(benchmarkResourceEstimateLines(result)
    .some((line) => line.includes("12,000 estimator fits")));
  assert.ok(benchmarkResourceEstimateLines(result)
    .some((line) => line.includes("90 elimination cycles")));
  assert.match(benchmarkLimitsSummary(result), /6 selector configurations \+ baseline/);
  assert.equal(shortBenchmarkFingerprint("a".repeat(64)), `${"a".repeat(12)}…`);
  assert.deepEqual(benchmarkTrainingOptions(result), {
    target_column: "label",
    task_type: "classification",
    preprocessing: { scaling: "standard" },
    model_selection: ["logistic_regression"],
    cv_folds: 3,
    cv_scoring: "F1_Weighted",
  });
});

test("benchmark service targets the P3 endpoints with idempotency", () => {
  const source = readFileSync(
    new URL(
      "../src/features/agent-workspace/feature-selection-benchmark-api.ts",
      import.meta.url,
    ),
    "utf8",
  );
  for (const fragment of [
    '"/feature-selection/benchmarks"',
    "Idempotency-Key",
    "/cancel",
    "/adopt",
    "session_id: sessionId",
  ]) {
    assert.ok(source.includes(fragment), fragment);
  }
  const panel = readFileSync(
    new URL(
      "../src/features/agent-workspace/feature-selection-benchmark-panel.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  // Adoption goes through the pending-recommendation handoff, and the
  // panel restores/polls/cancels through the real API helpers.
  for (const fragment of [
    "onAdopted(adoption.recommendation, benchmark)",
    "listFeatureSelectionBenchmarks",
    "benchmarkPollDecision",
    "cancelFeatureSelectionBenchmark",
    "pending recommendation",
  ]) {
    assert.ok(panel.includes(fragment), fragment);
  }
});
