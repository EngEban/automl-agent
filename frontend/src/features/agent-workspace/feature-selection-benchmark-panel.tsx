"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { DataTable } from "@/components/ui/data-table";
import { CheckboxField } from "@/components/ui/form-controls";
import type {
  AnalysisOptions,
  FeatureSelectionBenchmark,
  FeatureSelectionMethod,
  FeatureSelectionRecommendation,
} from "@/types/api";
import {
  BENCHMARK_MAX_CANDIDATES,
  BENCHMARK_RFE_MAX_TOTAL_CYCLES,
  BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS,
  benchmarkCandidateWarnings,
  defaultBenchmarkCandidateDraft,
  estimateBenchmarkRfeCycles,
  estimateBenchmarkSfsFits,
  featureSelectionConfigFromDraft,
  validateBenchmarkCandidates,
  type AnalysisTaskType,
  type FeatureSelectionDraft,
} from "./analysis-studio-state";
import {
  adoptFeatureSelectionBenchmarkCandidate,
  cancelFeatureSelectionBenchmark,
  createFeatureSelectionBenchmark,
  getFeatureSelectionBenchmark,
  listFeatureSelectionBenchmarks,
} from "./feature-selection-benchmark-api";
import {
  BENCHMARK_METHODS,
  BENCHMARK_POLL_MAX_ERRORS,
  benchmarkCandidateRows,
  benchmarkErrorMessage,
  benchmarkHoldoutLabel,
  benchmarkLimitsSummary,
  benchmarkMethodLabel,
  benchmarkOptionsError,
  benchmarkOptionsNotices,
  benchmarkPollDecision,
  benchmarkRankDisclaimer,
  benchmarkResourceEstimateLines,
  benchmarkStatusLabel,
  benchmarkWarnings,
  buildBenchmarkRequest,
  canCancelBenchmark,
  formatBenchmarkRuntime,
  isBenchmarkActive,
  latestBenchmarkForSession,
  shortBenchmarkFingerprint,
  shouldAcceptBenchmarkUpdate,
} from "./feature-selection-benchmark-state";
import { FeatureSelectionDraftFields } from "./feature-selection-draft-fields";
import { featureSelectionConfigSummary } from "./feature-selection-recommendation-state";

interface BenchmarkPanelProps {
  sessionId: string | null;
  accessToken: string | null;
  /** Current Advanced training options the benchmark context derives from. */
  options: AnalysisOptions;
  taskType: AnalysisTaskType;
  sourceFeatureCount: number;
  /** Selected CV folds, or the studio default used for budget estimates. */
  cvFolds: number;
  manualDraft: FeatureSelectionDraft;
  disabled: boolean;
  /** Hand the pending P2 recommendation to the recommendation panel. */
  onAdopted: (
    recommendation: FeatureSelectionRecommendation,
    benchmark: FeatureSelectionBenchmark,
  ) => void;
}

const DEFAULT_METHODS: FeatureSelectionMethod[] = [
  "mutual_information",
  "univariate_test",
  "correlation_filter",
];

/**
 * Compare Methods inside the existing Advanced Feature selection section.
 * Runs the real P3 benchmark (server-added baseline, shared model /
 * preprocessing / folds / scoring, reserved holdout), polls live status,
 * restores the latest benchmark for the dataset after reload, and adopts a
 * candidate only as a pending P2 recommendation — never direct execution.
 * This differs from the Datasets preview, which shows selector agreement
 * only, without CV model performance, persistence, or adoption.
 */
export function FeatureSelectionBenchmarkPanel({
  sessionId,
  accessToken,
  options,
  taskType,
  sourceFeatureCount,
  cvFolds,
  manualDraft,
  disabled,
  onAdopted,
}: BenchmarkPanelProps) {
  const [selected, setSelected] = useState<FeatureSelectionMethod[]>(DEFAULT_METHODS);
  const [drafts, setDrafts] = useState<
    Partial<Record<FeatureSelectionMethod, FeatureSelectionDraft>>
  >({});
  const [benchmark, setBenchmark] = useState<FeatureSelectionBenchmark | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [pollErrors, setPollErrors] = useState(0);
  const [restoring, setRestoring] = useState(false);
  const restoredFor = useRef("");
  const benchmarkRef = useRef<FeatureSelectionBenchmark | null>(null);
  useEffect(() => {
    benchmarkRef.current = benchmark;
  }, [benchmark]);

  function draftFor(method: FeatureSelectionMethod): FeatureSelectionDraft {
    return drafts[method] ?? defaultBenchmarkCandidateDraft(method, manualDraft);
  }

  const selectedDrafts = selected.map((method) => draftFor(method));
  const validationError = benchmarkOptionsError(options)
    || validateBenchmarkCandidates(selectedDrafts, taskType, sourceFeatureCount, cvFolds);
  const warnings = benchmarkCandidateWarnings(selectedDrafts, sourceFeatureCount, cvFolds);
  const optionNotices = benchmarkOptionsNotices(options);
  const active = isBenchmarkActive(benchmark);

  function accept(next: FeatureSelectionBenchmark) {
    if (shouldAcceptBenchmarkUpdate(benchmarkRef.current, next)) {
      setBenchmark(next);
    }
  }

  // Restore the latest benchmark for this dataset after reload/navigation.
  useEffect(() => {
    if (!sessionId || !accessToken) return;
    const key = `${sessionId}:${accessToken}`;
    if (restoredFor.current === key) return;
    restoredFor.current = key;
    const controller = new AbortController();
    setRestoring(true);
    listFeatureSelectionBenchmarks(accessToken, sessionId, 5, controller.signal)
      .then(async (response) => {
        const latest = latestBenchmarkForSession(response.benchmarks, sessionId);
        if (!latest || controller.signal.aborted) return;
        const detail = await getFeatureSelectionBenchmark(
          accessToken, latest.benchmark_id, controller.signal,
        );
        if (!controller.signal.aborted) accept(detail);
      })
      .catch(() => {
        // No restored benchmark to show; running a new one stays available.
      })
      .finally(() => {
        if (!controller.signal.aborted) setRestoring(false);
      });
    return () => controller.abort();
  }, [sessionId, accessToken]);

  // Live status polling while queued/running/cancelling, with backoff.
  useEffect(() => {
    if (!accessToken || !benchmark || !active) return;
    const decision = benchmarkPollDecision(benchmark, pollErrors);
    if (!decision.poll) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      getFeatureSelectionBenchmark(accessToken, benchmark.benchmark_id, controller.signal)
        .then((next) => {
          if (controller.signal.aborted) return;
          accept(next);
          setPollErrors(0);
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setPollErrors((current) => current + 1);
          }
        });
    }, decision.delayMs);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [accessToken, benchmark, active, pollErrors]);

  async function runBenchmark() {
    if (!sessionId || !accessToken || busy || validationError) return;
    const candidates = selectedDrafts
      .map((draft) => featureSelectionConfigFromDraft(
        draft, taskType, sourceFeatureCount, cvFolds, { benchmark: true },
      ))
      .filter((config) => config != null);
    if (candidates.length !== selectedDrafts.length) {
      setError("Review the selected method settings before running the benchmark.");
      return;
    }
    setBusy("run");
    setError("");
    setNotice("");
    setPollErrors(0);
    try {
      const created = await createFeatureSelectionBenchmark(
        accessToken,
        buildBenchmarkRequest(sessionId, options, candidates),
      );
      setBenchmark(created);
      setNotice(
        "Benchmark queued. The server added a baseline (no selector) candidate; every candidate shares the same model, preprocessing, CV folds, and scoring.",
      );
    } catch (caught) {
      setError(benchmarkErrorMessage(caught));
      // A dispatch failure leaves a queued benchmark behind; reload it so
      // its live status (and cancellation) stays reachable.
      try {
        const response = await listFeatureSelectionBenchmarks(accessToken, sessionId, 5);
        const latest = latestBenchmarkForSession(response.benchmarks, sessionId);
        if (latest) {
          accept(await getFeatureSelectionBenchmark(accessToken, latest.benchmark_id));
        }
      } catch {
        // Keep the original error.
      }
    } finally {
      setBusy("");
    }
  }

  async function refresh() {
    if (!accessToken || !benchmark || busy) return;
    setBusy("refresh");
    setError("");
    try {
      accept(await getFeatureSelectionBenchmark(accessToken, benchmark.benchmark_id));
      setPollErrors(0);
    } catch (caught) {
      setError(benchmarkErrorMessage(caught));
    } finally {
      setBusy("");
    }
  }

  async function cancel() {
    if (!accessToken || !benchmark || busy) return;
    setBusy("cancel");
    setError("");
    try {
      accept(await cancelFeatureSelectionBenchmark(accessToken, benchmark.benchmark_id));
      setNotice("Cancellation requested. Running work stops cooperatively between folds; partial fold evidence is retained.");
    } catch (caught) {
      setError(benchmarkErrorMessage(caught));
      void refresh();
    } finally {
      setBusy("");
    }
  }

  async function adopt(candidateId: string) {
    if (!accessToken || !benchmark || busy) return;
    setBusy(`adopt:${candidateId}`);
    setError("");
    try {
      const adoption = await adoptFeatureSelectionBenchmarkCandidate(
        accessToken, benchmark.benchmark_id, candidateId,
      );
      onAdopted(adoption.recommendation, benchmark);
      setNotice(
        "Candidate converted into a pending recommendation below. Nothing is approved or executed yet — review and approve it in the Advanced recommendation panel.",
      );
      try {
        accept(await getFeatureSelectionBenchmark(accessToken, benchmark.benchmark_id));
      } catch {
        // The adoption succeeded; candidate link refreshes on next reload.
      }
    } catch (caught) {
      setError(benchmarkErrorMessage(caught));
      void refresh();
    } finally {
      setBusy("");
    }
  }

  const rows = benchmark ? benchmarkCandidateRows(benchmark) : [];
  const limitsSummary = benchmark ? benchmarkLimitsSummary(benchmark) : null;

  return (
    <div className="analysis-studio-benchmark">
      <p className="analysis-studio-subheading">Compare methods (benchmark)</p>
      <p className="analysis-studio-note">
        Compare selector configurations with real cross-validated model
        performance inside Advanced. The server always adds a baseline (no
        selector) candidate and holds the model, preprocessing, CV folds,
        and scoring fixed; the holdout stays reserved and is never used to
        pick a winner. This is not the Datasets preview, which only shows
        selector agreement without model performance, persistence, or
        adoption. Adopting a candidate creates a pending recommendation
        below — it never trains or applies a selector directly.
      </p>

      <fieldset className="analysis-studio-benchmark-methods">
        <legend>
          Methods to compare ({selected.length} of up to {BENCHMARK_MAX_CANDIDATES}
          {" "}selector configurations, plus the server-added baseline)
        </legend>
        {BENCHMARK_METHODS.map(({ method, label }) => {
          const checked = selected.includes(method);
          const chi2Blocked = method === "chi2" && taskType === "regression";
          return (
            <CheckboxField
              key={method}
              label={label}
              hint={chi2Blocked ? "Unavailable for regression tasks." : undefined}
              checked={checked}
              disabled={disabled || active || Boolean(busy)
                || (!checked && (chi2Blocked || selected.length >= BENCHMARK_MAX_CANDIDATES))}
              onChange={(event) => {
                setSelected((current) => event.currentTarget.checked
                  ? [...current, method]
                  : current.filter((item) => item !== method));
              }}
            />
          );
        })}
      </fieldset>

      {selected.map((method) => {
        const draft = draftFor(method);
        const sfsEstimate = method === "sfs"
          ? estimateBenchmarkSfsFits(sourceFeatureCount, Number(draft.topK), draft.direction, cvFolds)
          : null;
        const rfeEstimate = method === "rfe"
          ? estimateBenchmarkRfeCycles(
            sourceFeatureCount,
            Number(draft.topK),
            draft.step.trim() ? Number(draft.step) : null,
            cvFolds,
          )
          : null;
        return (
          <div key={method} className="analysis-studio-benchmark-candidate">
            <p className="analysis-studio-benchmark-candidate-title">
              {benchmarkMethodLabel(method)}
            </p>
            <FeatureSelectionDraftFields
              draft={draft}
              selectedTask={taskType}
              disabled={disabled || active || Boolean(busy)}
              onChange={(change) => setDrafts((current) => ({
                ...current,
                [method]: { ...draftFor(method), ...change },
              }))}
              sfsNote={sfsEstimate ? (
                <p
                  className={sfsEstimate.overTotalBudget || sfsEstimate.overPerFitBudget
                    ? "analysis-studio-inline-error"
                    : "analysis-studio-note"}
                  role={sfsEstimate.nearBudget ? "alert" : undefined}
                >
                  Estimated SFS benchmark work: {sfsEstimate.fitsPerFold.toLocaleString(intlLocale(currentLocale()))} fits
                  per fold, {sfsEstimate.totalFits.toLocaleString(intlLocale(currentLocale()))} across {cvFolds} folds.
                  Benchmark budget: {BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS.toLocaleString(intlLocale(currentLocale()))} fits.
                  {sfsEstimate.overTotalBudget || sfsEstimate.overPerFitBudget
                    ? " This exceeds the budget and cannot be submitted."
                    : sfsEstimate.nearBudget ? " This is close to the fit budget." : ""}
                </p>
              ) : (
                <p className="analysis-studio-inline-error" role="alert">
                  Choose a valid top_k from 1 through the {sourceFeatureCount} available
                  source features to estimate SFS benchmark cost.
                </p>
              )}
            />
            {method === "l1_model" && taskType === "" && (
              <p className="analysis-studio-note">
                The task type is not resolved yet, so the L1 regularization
                parameter stays on its automatic default (alpha for
                regression, C for classification).
              </p>
            )}
            {rfeEstimate && (
              <p className="analysis-studio-note">
                Estimated RFE work from source columns: {rfeEstimate.cyclesPerFold} elimination
                cycles per fold, {rfeEstimate.totalCycles} across {cvFolds} folds
                (benchmark budget {BENCHMARK_RFE_MAX_TOTAL_CYCLES} total cycles; the server
                estimates from the transformed width and re-checks before queueing).
              </p>
            )}
          </div>
        );
      })}

      {optionNotices.map((item) => (
        <p key={item} className="analysis-studio-note">{item}</p>
      ))}
      {warnings.map((warning) => (
        <p key={warning} className="analysis-studio-benchmark-warning" role="alert">{warning}</p>
      ))}
      {validationError && (
        <p className="analysis-studio-inline-error" role="alert">{validationError}</p>
      )}
      {error && <p className="analysis-studio-inline-error" role="alert">{error}</p>}
      {notice && <p className="analysis-studio-note" role="status">{notice}</p>}
      {restoring && !benchmark && (
        <p className="analysis-studio-note">Loading the latest benchmark for this dataset…</p>
      )}
      {pollErrors > 0 && active && (
        <p className="analysis-studio-note" role="status">
          {pollErrors >= BENCHMARK_POLL_MAX_ERRORS
            ? "Live status updates stopped after repeated connection problems. The benchmark itself was not cancelled; reopen this dataset to check its current status."
            : `Live status updates are retrying after a connection problem (${pollErrors} failed ${pollErrors === 1 ? "attempt" : "attempts"}).`}
        </p>
      )}

      <div className="analysis-studio-recommendation-actions">
        <Button
          type="button"
          disabled={disabled || Boolean(busy) || active || Boolean(validationError)
            || !sessionId || !accessToken}
          onClick={() => { void runBenchmark(); }}
        >
          {busy === "run" ? "Queueing…" : active ? "Benchmark running…" : "Run benchmark"}
        </Button>
        {benchmark && (
          <Button
            type="button"
            variant="outline"
            disabled={Boolean(busy) || !accessToken}
            onClick={() => { void refresh(); }}
          >
            {busy === "refresh" ? "Refreshing…" : "Refresh status"}
          </Button>
        )}
        {canCancelBenchmark(benchmark) && (
          <Button
            type="button"
            variant="outline"
            disabled={Boolean(busy) || !accessToken}
            onClick={() => { void cancel(); }}
          >
            {busy === "cancel" ? "Cancelling…" : "Cancel benchmark"}
          </Button>
        )}
      </div>

      {benchmark && (
        <div className="analysis-studio-benchmark-results">
          <div className="analysis-studio-benchmark-status">
            <strong>{benchmarkStatusLabel(benchmark)}</strong>
            <span>
              {benchmark.progress_percent}% · {benchmark.completed_units}/{benchmark.total_units} fold units
              {benchmark.current_step ? ` · ${benchmark.current_step.replaceAll("_", " ")}` : ""}
              {benchmark.attempt_count > 1 ? ` · attempt ${benchmark.attempt_count}` : ""}
            </span>
          </div>
          <div
            className="analysis-studio-benchmark-progress"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={benchmark.progress_percent}
            aria-label="Benchmark progress"
          >
            <span style={{ width: `${benchmark.progress_percent}%` }} />
          </div>
          {benchmark.status === "partial_success" && (
            <p className="analysis-studio-benchmark-warning" role="alert">
              Some candidates failed and are shown with their errors below.
              Completed candidates remain comparable and adoptable.
            </p>
          )}
          {benchmark.status === "stale" && (
            <p className="analysis-studio-inline-error" role="alert">
              This benchmark is stale{benchmark.stale_reason
                ? ` (${benchmark.stale_reason.replaceAll("_", " ")})`
                : ""}: results stay readable for inspection but cannot be
              adopted. Run a new benchmark.
            </p>
          )}
          {(benchmark.status === "failed" || benchmark.status === "cancelled")
            && benchmark.error_message && (
            <p className="analysis-studio-inline-error" role="alert">
              {benchmark.error_message}
            </p>
          )}
          <dl className="execution-plan-settings">
            <div>
              <dt>Model</dt>
              <dd>
                {benchmark.model_name}
                {benchmark.config.model_selection_source === "explicit"
                  ? " (selected by you)"
                  : " (server default candidate)"}
                {` · ${benchmark.cv_folds} CV folds · scored by ${benchmark.cv_scoring}`}
              </dd>
            </div>
            <div>
              <dt>Target</dt>
              <dd>{benchmark.target_column} ({benchmark.task_type})</dd>
            </div>
            <div>
              <dt>Rows</dt>
              <dd>{benchmarkHoldoutLabel(benchmark)}</dd>
            </div>
            <div>
              <dt>Features</dt>
              <dd>
                {benchmark.feature_column_count} source feature columns
                {benchmark.estimated_transformed_width != null
                  ? ` · estimated transformed width ${benchmark.estimated_transformed_width}`
                  : ""}
              </dd>
            </div>
            <div>
              <dt>Fingerprints</dt>
              <dd>
                dataset {shortBenchmarkFingerprint(benchmark.dataset_fingerprint.sha256)}
                {" · "}config {shortBenchmarkFingerprint(benchmark.config_fingerprint)}
                {" · "}benchmark {shortBenchmarkFingerprint(benchmark.benchmark_fingerprint)}
              </dd>
            </div>
            {benchmark.heartbeat_at && active && (
              <div>
                <dt>Last heartbeat</dt>
                <dd>{new Date(benchmark.heartbeat_at).toLocaleString(intlLocale(currentLocale()))}</dd>
              </div>
            )}
          </dl>
          <p className="analysis-studio-note">{benchmarkRankDisclaimer(benchmark)}</p>
          {limitsSummary && <p className="analysis-studio-note">{limitsSummary}</p>}
          {benchmarkResourceEstimateLines(benchmark).map((line) => (
            <p key={line} className="analysis-studio-note">{line}</p>
          ))}
          {benchmarkWarnings(benchmark).map((warning) => (
            <p key={warning} className="analysis-studio-benchmark-warning" role="alert">
              {warning}
            </p>
          ))}

          <DataTable
            className="analysis-studio-benchmark-table"
            aria-label="Benchmark candidate comparison"
          >
            <thead>
              <tr>
                <th>Rank</th>
                <th>Method</th>
                <th>Status</th>
                <th>{benchmark.cv_scoring} mean ± std</th>
                <th>Stability</th>
                <th>Features mean (min–max)</th>
                <th>Runtime</th>
                <th>Training</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.candidate.candidate_id} aria-selected={row.candidate.is_best}>
                  <td>{row.candidate.rank ?? "—"}{row.candidate.is_best ? " (top)" : ""}</td>
                  <td>
                    {row.methodLabel}
                    <small>{featureSelectionConfigSummary(row.candidate.configuration)}</small>
                  </td>
                  <td>{row.candidate.status.replaceAll("_", " ")}</td>
                  <td>{row.primaryLabel}</td>
                  <td>{row.stabilityLabel}</td>
                  <td>{row.selectedCountLabel}</td>
                  <td>{row.runtimeLabel}</td>
                  <td>
                    {row.isBaseline ? (
                      <span>Baseline — nothing to adopt</span>
                    ) : row.canAdopt ? (
                      <Button
                        type="button"
                        variant="outline"
                        size="compact"
                        disabled={disabled || Boolean(busy) || !accessToken}
                        onClick={() => { void adopt(row.candidate.candidate_id); }}
                      >
                        {busy === `adopt:${row.candidate.candidate_id}`
                          ? "Adopting…"
                          : row.adoptedLabel
                            ? "Adopt again for approval"
                            : "Adopt for training approval"}
                      </Button>
                    ) : (
                      <span>{row.adoptedLabel ?? "Not adoptable"}</span>
                    )}
                    {row.adoptedLabel && row.canAdopt && (
                      <small>{row.adoptedLabel}</small>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </DataTable>

          {rows.map((row) => (
            <details key={`detail-${row.candidate.candidate_id}`} className="analysis-studio-benchmark-detail">
              <summary>
                {row.methodLabel} details
                {row.candidate.error_message ? " — failed" : ""}
              </summary>
              <div>
                <p className="analysis-studio-note">
                  Configuration: {featureSelectionConfigSummary(row.candidate.configuration)}
                  {" · "}configuration fingerprint{" "}
                  {shortBenchmarkFingerprint(row.candidate.configuration_fingerprint)}
                </p>
                {row.candidate.error_message && (
                  <p className="analysis-studio-inline-error" role="alert">
                    {row.candidate.error_code ? `${row.candidate.error_code}: ` : ""}
                    {row.candidate.error_message}
                  </p>
                )}
                {row.metricLines.map((line) => (
                  <p key={line} className="analysis-studio-note">{line}</p>
                ))}
                {row.topSelectionFrequency.length > 0 && (
                  <p className="analysis-studio-note">
                    Most frequently selected across folds:{" "}
                    {row.topSelectionFrequency
                      .map((entry) => `${entry.feature} (${Math.round(entry.frequency * 100)}%)`)
                      .join(", ")}
                    {row.candidate.stability
                      && row.candidate.stability.selection_frequency_truncated > 0
                      ? ` · ${row.candidate.stability.selection_frequency_truncated} more features truncated`
                      : ""}
                  </p>
                )}
                {row.candidate.fold_results.map((fold) => (
                  <p key={fold.fold_index} className="analysis-studio-note">
                    Fold {fold.fold_index}: {fold.status}
                    {` · ${fold.selected_feature_count} selected features`}
                    {fold.selected_features_truncated > 0
                      ? ` (${fold.selected_features_truncated} names truncated)`
                      : ""}
                    {` · train ${fold.train_row_count} / validation ${fold.validation_row_count} rows`}
                    {` · ${formatBenchmarkRuntime(fold.runtime_seconds)}`}
                    {fold.error_message ? ` · ${fold.error_message}` : ""}
                  </p>
                ))}
              </div>
            </details>
          ))}
        </div>
      )}
    </div>
  );
}
