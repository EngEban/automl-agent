import { currentLocale, intlLocale } from "../i18n/locale.ts";
import type {
  AnalysisOptions,
  CvScoring,
  FeatureSelectionBenchmark,
  FeatureSelectionBenchmarkCandidate,
  FeatureSelectionBenchmarkRequest,
  FeatureSelectionConfig,
  FeatureSelectionMethod,
} from "@/types/api";

/**
 * Pure helpers for the Advanced Compare Methods (P4) panel. The panel talks
 * to the real P3 benchmark API; nothing here fabricates results. A benchmark
 * never trains a production model: adopting a candidate only creates a
 * pending P2 recommendation that still needs explicit approval.
 */

export const BENCHMARK_METHODS: Array<{
  method: FeatureSelectionMethod;
  label: string;
}> = [
  { method: "mutual_information", label: "Mutual information" },
  { method: "univariate_test", label: "ANOVA / F-regression" },
  { method: "chi2", label: "Chi-Square (classification only)" },
  { method: "correlation_filter", label: "Correlation filter" },
  { method: "variance_filter", label: "Variance filter" },
  { method: "extra_trees", label: "Extra Trees importance" },
  { method: "l1_model", label: "L1 model coefficients" },
  { method: "rfe", label: "Recursive Feature Elimination (RFE)" },
  { method: "sfs", label: "Sequential Feature Selection (SFS)" },
];

export function benchmarkMethodLabel(method: string): string {
  if (method === "baseline") return "Baseline (no selector)";
  return BENCHMARK_METHODS.find((entry) => entry.method === method)?.label
    ?? method.replaceAll("_", " ");
}

/** Why the current Advanced options cannot start a benchmark, if any. */
export function benchmarkOptionsError(options: AnalysisOptions): string {
  if (options.model_selection && options.model_selection.length > 1) {
    return "A benchmark holds the model fixed: choose exactly one candidate model in Model selection, or leave automatic selection to use the server's default model. The comparison is then conditional on that one model.";
  }
  return "";
}

/**
 * Benchmark request from the current Advanced options. The manual selector,
 * opt-out, recommendation reference, and tuning never enter a benchmark:
 * compared configurations are explicit candidates, the baseline represents
 * no selection, and the model is fixed (no tuning search).
 */
export function buildBenchmarkRequest(
  sessionId: string,
  options: AnalysisOptions,
  candidates: FeatureSelectionConfig[],
): FeatureSelectionBenchmarkRequest {
  const shared = { ...options };
  delete shared.feature_selection;
  delete shared.feature_selection_opt_out;
  delete shared.feature_selection_recommendation_id;
  delete shared.tuning_enabled;
  delete shared.tuning_trials;
  return { session_id: sessionId, candidates, options: shared };
}

/** Notices for Advanced settings a benchmark deliberately does not carry. */
export function benchmarkOptionsNotices(options: AnalysisOptions): string[] {
  const notices: string[] = [];
  if (options.feature_selection) {
    notices.push(
      "Your manual selector above is not automatically a benchmark candidate; tick its method to compare that configuration (its settings seed the candidate).",
    );
  }
  if (options.tuning_enabled || options.tuning_trials != null) {
    notices.push(
      "Hyperparameter tuning is not part of a benchmark: every candidate uses the same fixed model settings.",
    );
  }
  if (!options.model_selection?.length) {
    notices.push(
      "No single model is selected, so the server benchmarks with its first default candidate model and records it in the results.",
    );
  }
  if (options.cv_folds == null || options.cv_scoring == null) {
    notices.push(
      "Automatic folds/scoring are resolved by the server and recorded in the results; every candidate shares the same folds and metric.",
    );
  }
  return notices;
}

interface ApiErrorLike {
  status?: unknown;
  body?: unknown;
}

function errorDetail(error: unknown): { code: string | null; message: string | null } {
  const body = (error as ApiErrorLike | null)?.body as
    | { detail?: unknown }
    | null
    | undefined;
  const detail = body?.detail;
  if (typeof detail === "string" && detail) return { code: null, message: detail };
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const record = detail as { code?: unknown; message?: unknown };
    return {
      code: typeof record.code === "string" ? record.code : null,
      message: typeof record.message === "string" ? record.message : null,
    };
  }
  if (Array.isArray(detail)) {
    // FastAPI request-validation errors: [{loc, msg, type}, ...]
    const first = detail.find(
      (entry) => entry && typeof entry === "object"
        && typeof (entry as { msg?: unknown }).msg === "string",
    ) as { msg: string } | undefined;
    if (first) return { code: null, message: first.msg };
  }
  return { code: null, message: null };
}

/** Clear, actionable message for benchmark API failures (422/429/stale/...). */
export function benchmarkErrorMessage(error: unknown): string {
  const status = (error as ApiErrorLike | null)?.status;
  const { code, message } = errorDetail(error);
  switch (code) {
    case "benchmark_stale":
      return "This benchmark is stale: the dataset or benchmark policy changed since it ran, so its candidates can no longer be adopted. Run a new benchmark.";
    case "benchmark_quota_exceeded":
      return message
        ?? "Benchmark quota reached. Wait for the active benchmark to finish or cancel it, then try again.";
    case "resource_budget_exceeded":
    case "candidate_not_applicable":
    case "duplicate_candidate":
    case "benchmark_configuration_invalid":
    case "target_required":
    case "dataset_fingerprint_unavailable":
      return message ?? "The benchmark configuration was refused by the server budget and applicability checks.";
    case "baseline_not_adoptable":
      return "The baseline means no feature selection, so there is no selector configuration to approve. Train without a selector, or adopt a selector candidate.";
    case "candidate_not_adoptable":
    case "benchmark_not_adoptable":
      return message ?? "Only completed candidates of a finished benchmark can be adopted.";
    case "adoption_failed":
      return message ?? "The candidate could not be converted into a recommendation.";
    case "benchmark_dispatch_failed":
      return "The benchmark was saved as queued but could not be dispatched. Use Refresh to reload it; repeating the same request safely re-dispatches it.";
    case "invalid_transition":
      return message ?? "The benchmark already reached a final state.";
    case "benchmark_not_found":
    case "candidate_not_found":
      return "This benchmark is no longer available to this account.";
    default:
      break;
  }
  if (status === 429) {
    return "Too many benchmark requests. Wait a minute and try again.";
  }
  if (status === 422) {
    return message ?? "Some benchmark details are invalid. Review the selected methods and settings.";
  }
  if (status === 409) {
    return message ?? "The request conflicts with the current dataset or benchmark state.";
  }
  if (status === 404) return "The dataset or benchmark could not be found.";
  if (status === 503) {
    return "The benchmark service is temporarily unavailable. The benchmark stays queued; use Refresh to reload it.";
  }
  if (message) return message;
  return "The benchmark request could not be completed. Try again.";
}

export function isBenchmarkActive(
  benchmark: FeatureSelectionBenchmark | null,
): boolean {
  return benchmark?.status === "queued"
    || benchmark?.status === "running"
    || benchmark?.status === "cancelling";
}

export const BENCHMARK_POLL_INTERVAL_MS = 2_000;
// Batch 07: 30 failures at the 15s backoff cap ≈ 7 minutes, so a
// sidecar restart does not permanently freeze a live benchmark.
export const BENCHMARK_POLL_MAX_ERRORS = 30;

/**
 * Polling decision for live benchmark status: poll while active, back off
 * on transient errors, and stop after repeated failures so the user can
 * refresh manually instead of hammering the API.
 */
export function benchmarkPollDecision(
  benchmark: FeatureSelectionBenchmark | null,
  consecutiveErrors: number,
): { poll: boolean; delayMs: number } {
  if (!isBenchmarkActive(benchmark)) return { poll: false, delayMs: 0 };
  if (consecutiveErrors >= BENCHMARK_POLL_MAX_ERRORS) {
    return { poll: false, delayMs: 0 };
  }
  const delayMs = consecutiveErrors === 0
    ? BENCHMARK_POLL_INTERVAL_MS
    : Math.min(BENCHMARK_POLL_INTERVAL_MS * 2 ** consecutiveErrors, 15_000);
  return { poll: true, delayMs };
}

/** Ignore out-of-order poll responses for the same benchmark. */
export function shouldAcceptBenchmarkUpdate(
  current: FeatureSelectionBenchmark | null,
  next: FeatureSelectionBenchmark,
): boolean {
  if (!current || current.benchmark_id !== next.benchmark_id) return true;
  if (!isBenchmarkActive(current)) return false;
  if (next.progress_percent < current.progress_percent
    && isBenchmarkActive(next)) return false;
  return true;
}

export function canCancelBenchmark(
  benchmark: FeatureSelectionBenchmark | null,
): boolean {
  return benchmark?.status === "queued" || benchmark?.status === "running";
}

export function canAdoptCandidate(
  benchmark: FeatureSelectionBenchmark | null,
  candidate: FeatureSelectionBenchmarkCandidate,
): boolean {
  return Boolean(
    benchmark?.adoption_eligible
    && candidate.method !== "baseline"
    && candidate.status === "completed",
  );
}

/** Latest benchmark for a session from the newest-first list response. */
export function latestBenchmarkForSession(
  benchmarks: FeatureSelectionBenchmark[],
  sessionId: string,
): FeatureSelectionBenchmark | null {
  return benchmarks.find((benchmark) => benchmark.session_id === sessionId) ?? null;
}

export function benchmarkStatusLabel(
  benchmark: FeatureSelectionBenchmark,
): string {
  switch (benchmark.status) {
    case "queued":
      return "Queued";
    case "running":
      return "Running";
    case "cancelling":
      return "Cancelling…";
    case "completed":
      return "Completed";
    case "partial_success":
      return "Partially completed — some candidates failed";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Cancelled";
    case "stale":
      return "Stale — dataset or policy changed";
  }
}

export function shortBenchmarkFingerprint(fingerprint: string | null): string {
  if (!fingerprint) return "unavailable";
  return fingerprint.length > 12 ? `${fingerprint.slice(0, 12)}…` : fingerprint;
}

export function formatBenchmarkNumber(value: number | null, digits = 4): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return value.toLocaleString(intlLocale(currentLocale()), {
    minimumFractionDigits: 0,
    maximumFractionDigits: digits,
  });
}

export function formatBenchmarkRuntime(seconds: number | null): string {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes} min ${Math.round(seconds % 60)} s`;
}

/** Rank is conditional on the recorded model/folds/scoring, never absolute. */
export function benchmarkRankDisclaimer(
  benchmark: FeatureSelectionBenchmark,
): string {
  const source = benchmark.config.model_selection_source === "explicit"
    ? "the model you selected"
    : "the server's default model";
  return `Ranks compare candidates only under ${source} (${benchmark.model_name}), ${benchmark.cv_folds} shared CV folds scored by ${benchmark.cv_scoring} on the training partition. Rank 1 is not an absolute best method; a different model, fold count, or metric can change the order.`;
}

export function benchmarkHoldoutLabel(
  benchmark: FeatureSelectionBenchmark,
): string {
  return `Holdout reserved: ${benchmark.holdout_row_count.toLocaleString(intlLocale(currentLocale()))} rows held out before benchmarking, ${benchmark.holdout_rows_used_for_selection} used for selection. Candidates are compared on the ${benchmark.training_row_count.toLocaleString(intlLocale(currentLocale()))} training rows only.`;
}

export function benchmarkWarnings(
  benchmark: FeatureSelectionBenchmark,
): string[] {
  return (benchmark.config.warnings ?? []).filter(
    (warning) => typeof warning === "string" && warning.length > 0,
  );
}

export function benchmarkResourceEstimateLines(
  benchmark: FeatureSelectionBenchmark,
): string[] {
  const lines: string[] = [];
  for (const estimate of benchmark.config.resource_estimates ?? []) {
    if (estimate.sfs_estimated_total_estimator_fits != null) {
      lines.push(
        `SFS estimate: ${estimate.sfs_estimated_total_estimator_fits.toLocaleString(intlLocale(currentLocale()))} estimator fits across all folds (${(estimate.sfs_estimated_fits_per_fold ?? 0).toLocaleString(intlLocale(currentLocale()))} per fold).`,
      );
    }
    if (estimate.rfe_estimated_total_cycles != null) {
      lines.push(
        `RFE estimate: ${estimate.rfe_estimated_total_cycles} elimination cycles across all folds (${estimate.rfe_estimated_cycles_per_fold ?? 0} per fold).`,
      );
    }
  }
  if (benchmark.config.estimated_memory_mb != null) {
    lines.push(
      `Estimated dense memory: ${formatBenchmarkNumber(benchmark.config.estimated_memory_mb, 1)} MB.`,
    );
  }
  return lines;
}

export function benchmarkLimitsSummary(
  benchmark: FeatureSelectionBenchmark,
): string | null {
  const limits = benchmark.config.resource_limits;
  if (!limits) return null;
  const parts: string[] = [];
  if (limits.max_candidates != null) {
    parts.push(`${limits.max_candidates} selector configurations + baseline`);
  }
  if (limits.max_folds != null) parts.push(`${limits.max_folds} folds`);
  if (limits.max_rows != null) parts.push(`${limits.max_rows.toLocaleString(intlLocale(currentLocale()))} rows`);
  if (limits.max_feature_columns != null) {
    parts.push(`${limits.max_feature_columns} feature columns`);
  }
  if (limits.sfs_max_total_estimator_fits != null) {
    parts.push(`SFS ${limits.sfs_max_total_estimator_fits.toLocaleString(intlLocale(currentLocale()))} fits`);
  }
  if (limits.rfe_max_total_cycles != null) {
    parts.push(`RFE ${limits.rfe_max_total_cycles} cycles`);
  }
  if (limits.max_runtime_seconds != null) {
    parts.push(`${limits.max_runtime_seconds.toLocaleString(intlLocale(currentLocale()))} s runtime per attempt`);
  }
  return parts.length ? `Server budgets: ${parts.join(" · ")}.` : null;
}

export interface BenchmarkCandidateRow {
  candidate: FeatureSelectionBenchmarkCandidate;
  methodLabel: string;
  isBaseline: boolean;
  primaryLabel: string;
  stabilityLabel: string;
  selectedCountLabel: string;
  runtimeLabel: string;
  metricLines: string[];
  topSelectionFrequency: Array<{ feature: string; frequency: number }>;
  canAdopt: boolean;
  adoptedLabel: string | null;
}

export function benchmarkCandidateRows(
  benchmark: FeatureSelectionBenchmark,
): BenchmarkCandidateRow[] {
  const sorted = [...benchmark.candidates].sort((a, b) => {
    const rankA = a.rank ?? Number.MAX_SAFE_INTEGER;
    const rankB = b.rank ?? Number.MAX_SAFE_INTEGER;
    return rankA - rankB || a.position - b.position;
  });
  return sorted.map((candidate) => {
    const metricLines = Object.entries(candidate.metrics ?? {}).map(
      ([name, summary]) => `${name}: ${formatBenchmarkNumber(summary.mean)} ± ${formatBenchmarkNumber(summary.std)} (folds: ${summary.fold_values.map((value) => formatBenchmarkNumber(value)).join(", ")})`,
    );
    const topSelectionFrequency = Object.entries(
      candidate.stability?.selection_frequency ?? {},
    )
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 10)
      .map(([feature, frequency]) => ({ feature, frequency }));
    return {
      candidate,
      methodLabel: benchmarkMethodLabel(candidate.method),
      isBaseline: candidate.method === "baseline",
      primaryLabel: candidate.primary_metric_mean == null
        ? "—"
        : `${formatBenchmarkNumber(candidate.primary_metric_mean)} ± ${formatBenchmarkNumber(candidate.primary_metric_std)}`,
      stabilityLabel: candidate.stability
        ? `${formatBenchmarkNumber(candidate.stability.mean_pairwise_jaccard, 3)} Jaccard`
        : "—",
      selectedCountLabel: candidate.selected_feature_count_mean == null
        ? "—"
        : `${formatBenchmarkNumber(candidate.selected_feature_count_mean, 1)} (${candidate.selected_feature_count_min ?? "—"}–${candidate.selected_feature_count_max ?? "—"})`,
      runtimeLabel: formatBenchmarkRuntime(candidate.runtime_seconds),
      metricLines,
      topSelectionFrequency,
      canAdopt: canAdoptCandidate(benchmark, candidate),
      adoptedLabel: candidate.recommendation_id
        ? `Recommendation ${candidate.recommendation_status ?? "created"}`
        : null,
    };
  });
}

/**
 * Exact training context an adopted candidate's recommendation is bound to
 * (the benchmark's resolved model/folds/scoring/preprocessing). Training
 * with these options keeps the P2 freshness check aligned with the stored
 * recommendation; the panel discloses this before approval.
 */
export function benchmarkTrainingOptions(
  benchmark: FeatureSelectionBenchmark,
): AnalysisOptions {
  const preprocessing = benchmark.config.preprocessing;
  return {
    target_column: benchmark.target_column,
    task_type: benchmark.task_type,
    ...(preprocessing && Object.keys(preprocessing).length > 0
      ? { preprocessing }
      : {}),
    model_selection: [benchmark.model_name],
    cv_folds: benchmark.cv_folds,
    cv_scoring: benchmark.cv_scoring as CvScoring,
  };
}

export function benchmarkTrainingContextSummary(
  benchmark: FeatureSelectionBenchmark,
): string {
  return `Training will use the benchmark context: model ${benchmark.model_name}, ${benchmark.cv_folds} CV folds scored by ${benchmark.cv_scoring}, target ${benchmark.target_column} (${benchmark.task_type}), and the benchmarked preprocessing. Changing other Advanced settings does not change this approved context; detach the recommendation to train with different settings.`;
}
