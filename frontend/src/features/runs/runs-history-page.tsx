"use client";
import { intlLocale } from "@/features/i18n/locale";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Activity, ChevronLeft, ChevronRight, RefreshCw, Search } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { ACTIVE_RUN_STATUSES, formatRunDuration, runDurationMilliseconds, runStatusPresentation } from "@/features/agent-workspace/run-state";
import { listRunHistory, rerunRun, retryQueuedRun } from "@/features/runs/runs-history-api";
import { downloadDimensionalityReductionResults, downloadSessionArtifactById } from "@/features/results/results-api";
import {
  compositeHistoryNavigation,
  buildRunsHistoryQuery,
  dimensionalityReductionNavigation,
  isCurrentRunsHistoryRequest,
  reconcileRunsHistoryPage,
  runHistoryNavigation,
  runHistoryResultLinks,
  runsHistoryFailureState,
  runsHistoryContentState,
  runHistoryRowPresentation,
  type RunsHistoryFilters,
  type RunsHistoryLoadState,
} from "@/features/runs/runs-history-state";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import type { RunHistoryItem, RunHistoryPage } from "@/types/api";
import styles from "./runs-history-page.module.css";
import { currentLocale, formatDate } from "../i18n/locale.ts";

const PAGE_SIZE = 25;

interface HistoryRequestResult {
  key: string;
  state: "ready" | "cancelled" | "error";
  data?: RunHistoryPage;
  error?: string;
}

const STATUS_OPTIONS = [
  { label: "All statuses", value: "" },
  { label: "Queued", value: "queued" },
  { label: "Running", value: "running" },
  { label: "Cancellation requested", value: "cancelling" },
  { label: "Awaiting input", value: "awaiting_input" },
  { label: "Awaiting approval", value: "awaiting_approval" },
  { label: "Completed", value: "succeeded" },
  { label: "Partially completed", value: "partially_completed" },
  { label: "Failed", value: "failed" },
  { label: "Cancelled", value: "cancelled" },
];

const SORT_OPTIONS = [
  { label: "Newest created", value: "created_at:desc" },
  { label: "Oldest created", value: "created_at:asc" },
  { label: "Recently updated", value: "updated_at:desc" },
  { label: "Least recently updated", value: "updated_at:asc" },
];

const TASK_OPTIONS = [
  { label: "All tasks", value: "" },
  { label: "Classification", value: "classification" },
  { label: "Regression", value: "regression" },
  { label: "Clustering", value: "clustering" },
  { label: "Anomaly detection", value: "anomaly_detection" },
  { label: "Dimensionality reduction", value: "dimensionality_reduction" },
  { label: "Reduction + Clustering", value: "targetless_composition" },
];

function historyErrorMessage(error: unknown): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return "The request took too long. Check your connection and try again.";
  if (error instanceof ApiError && error.status === 422) return "These history filters were not accepted. Adjust them and try again.";
  if (error instanceof ApiError && error.status >= 500) return "The service is temporarily unavailable. Please try again shortly.";
  if (error instanceof ApiNetworkError) return error.message;
  return "Run history could not be loaded. Please try again.";
}

function dateTimeLabel(value: string): string {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime())
    ? "Date unavailable"
    : formatDate(currentLocale(), parsed, { dateStyle: "medium", timeStyle: "short" });
}

function rerunErrorMessage(error: unknown): string {
  if (error instanceof ApiError && error.status === 404) return "This run is no longer available. Refresh the run list.";
  if (error instanceof ApiError && error.status === 409) return "This run cannot be rerun now. Refresh history and check the dataset session status.";
  if (error instanceof ApiError && error.status === 422) return "The saved settings are no longer reusable. Start a new analysis from the Agent workspace.";
  if (error instanceof ApiError && error.status >= 500) return "The service could not start this run. Retry to safely check the same request.";
  if (error instanceof ApiNetworkError || error instanceof ApiTimeoutError) return "The response was interrupted. Retry to safely check the same request.";
  return "The run could not be started. Refresh history and try again.";
}

function HistorySkeleton() {
  return (
    <div className="runs-history-skeleton" role="status" aria-label="Loading run history">
      {Array.from({ length: 6 }, (_, index) => <Skeleton key={index} />)}
    </div>
  );
}

function RunRow({ run, accessToken, onUnauthorized }: { run: RunHistoryItem; accessToken: string | null; onUnauthorized: () => void }) {
  const router = useRouter();
  const [isRerunning, setIsRerunning] = useState(false);
  const [isRetryingDispatch, setIsRetryingDispatch] = useState(false);
  const [dispatchNotice, setDispatchNotice] = useState("");
  const [rerunError, setRerunError] = useState("");
  const [downloadError, setDownloadError] = useState("");
  const [downloading, setDownloading] = useState(false);
  const idempotencyKey = useRef<string | null>(null);
  const presentation = runHistoryRowPresentation(run, runStatusPresentation, ACTIVE_RUN_STATUSES);
  const navigation = runHistoryNavigation(run);
  const progress = presentation.progress;
  const duration = runDurationMilliseconds(run.started_at, run.finished_at);
  const results = runHistoryResultLinks(run);
  const dr = run.dimensionality_reduction_summary;
  const composition = run.composition_summary?.run_id === run.id && run.composition_summary.session_id === run.session_id
    ? run.composition_summary : null;
  const compositeLinks = composition ? compositeHistoryNavigation(run) : null;
  const drLinks = run.task_type === "dimensionality_reduction"
    ? dimensionalityReductionNavigation(run.session_id, run.id, dr?.model_artifact_id) : null;

  const downloadDr = async (kind: "report" | "notebook" | "csv") => {
    if (!accessToken || !dr || downloading) return;
    const id = kind === "report" ? dr.report_artifact_id : kind === "notebook" ? dr.notebook_artifact_id : dr.result_artifact_id;
    if (!id) return;
    setDownloading(true);
    setDownloadError("");
    try {
      const file = kind === "csv"
        ? await downloadDimensionalityReductionResults(accessToken, run.session_id, id)
        : await downloadSessionArtifactById(accessToken, run.session_id, id);
      const url = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = file.filename ?? `dimensionality_reduction_${kind}`;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      if (error instanceof ApiError && (error.status === 401)) onUnauthorized();
      else setDownloadError(error instanceof ApiError ? error.message : "This artifact could not be downloaded.");
    } finally {
      setDownloading(false);
    }
  };

  const startRerun = async () => {
    if (!accessToken || isRerunning) return;
    setIsRerunning(true);
    setRerunError("");
    idempotencyKey.current ??= `rerun-${run.id}-${crypto.randomUUID()}`;
    try {
      const accepted = await rerunRun(accessToken, run.id, idempotencyKey.current);
      idempotencyKey.current = null;
      router.push(`/workspace/agent?session_id=${encodeURIComponent(run.session_id)}&run_id=${encodeURIComponent(accepted.run_id)}`);
    } catch (error) {
      if (error instanceof ApiError && (error.status === 401)) {
        onUnauthorized();
        return;
      }
      setRerunError(rerunErrorMessage(error));
    } finally {
      setIsRerunning(false);
    }
  };

  return (
    <tr>
      <th scope="row">
        <span className="runs-history-dataset">{run.dataset_name}</span>
        <small className="runs-history-current-stage">{composition ? "Composite · Reduction + Clustering" : run.operation_kind === "targetless" ? `Unsupervised · ${run.task_type === "dimensionality_reduction" ? "Dimensionality Reduction" : run.task_type === "anomaly_detection" ? "Anomaly Detection" : "Clustering"}` : run.operation_kind === "agent_targetless" ? `Agent · ${run.task_type === "dimensionality_reduction" ? "Dimensionality Reduction" : run.task_type === "anomaly_detection" ? "Anomaly Detection" : "Clustering"}` : run.operation_kind === "image_classification" ? "Image classification" : run.operation_kind === "standard_automl" ? "Standard AutoML" : "Agent run"}{run.estimator_id ? ` · ${run.estimator_id}` : ""}</small>
        {composition && <details><summary>Composite stages</summary>
          <p>Original features · {composition.original_feature_count} · Prepared · {composition.prepared_dimensions?.columns ?? "Unavailable"} · Components · {composition.component_count ?? "Unavailable"} · Fitted rows · {composition.fitted_row_count ?? "Unavailable"}</p>
          {composition.stages.map((stage) => <p key={stage.stage}>{stage.estimator_id} · {stage.status}
            <br />Model <code>{stage.artifacts.model_artifact_id ?? "Unavailable"}</code>
            <br />Result <code>{stage.artifacts.result_artifact_id ?? "Unavailable"}</code></p>)}
          <p>{Object.entries(composition.cluster_summary).map(([name, value]) => `${name}: ${value}`).join(" · ")}</p>
          {composition.warnings.map((warning, index) => <p key={index}>{warning}</p>)}
          <p>Report · {composition.report_artifact_id ?? "Unavailable"} · Notebook · {composition.notebook_artifact_id ?? "Unavailable"}</p>
        </details>}
        <code className="runs-history-id" title={run.id}>{presentation.runIdLabel}</code>
        {run.provider_attributions?.map((attribution) => (
          <small className="runs-history-provider" key={`${attribution.resolved_at}-${attribution.profile_id ?? attribution.provider_id}`}>
            Provider · {attribution.profile_name || attribution.provider_name} · {attribution.model_identifier}
          </small>
        ))}
      </th>
      <td data-label="Status">
        <Badge tone={presentation.statusTone}>{presentation.statusLabel}</Badge>
        {run.error_summary && <small className="runs-history-error-summary">{run.error_summary}</small>}
        {run.task_type === "anomaly_detection" && run.anomaly_summary && <small className="runs-history-current-stage">{typeof run.anomaly_summary.detected_anomaly_count === "number" ? `${run.anomaly_summary.detected_anomaly_count.toLocaleString(intlLocale(currentLocale()))} anomalous` : "Anomaly run"}{typeof run.anomaly_summary.anomaly_percentage === "number" ? ` · ${run.anomaly_summary.anomaly_percentage.toFixed(2)}%` : ""}</small>}
        {dr && <small className="runs-history-current-stage">{dr.estimator_name} · {dr.fitted_row_count.toLocaleString(intlLocale(currentLocale()))} rows · {dr.raw_selected_feature_count} raw features · {dr.prepared_feature_count} prepared · {dr.output_component_count} components</small>}
        {dr && <details><summary>Reduction details</summary>
          <p>Components: {dr.output_component_names.join(", ") || "Unavailable"}</p>
          <p>Model: <code>{dr.model_artifact_id ?? "Unavailable"}</code></p>
          <p>Result: <code>{dr.result_artifact_id ?? "Unavailable"}</code></p>
          <p>Report · {dr.report_artifact_id ? "Registered" : "Unavailable"} · Notebook · {dr.notebook_artifact_id ? "Registered" : "Unavailable"}</p>
          {dr.warnings.length > 0 && <ul>{dr.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul>}
          <pre>{JSON.stringify({ diagnostics: dr.diagnostics, resources: dr.resource_usage }, null, 2)}</pre>
        </details>}
      </td>
      <td data-label="Progress">
        {progress !== null ? (
          <div className="runs-history-progress">
            <progress value={progress} max={100} aria-label={`${progress}% complete`} />
            <span>{progress}%</span>
          </div>
        ) : "—"}
        {run.current_step && <small className="runs-history-current-stage">Stage · {run.current_step.replaceAll("_", " ")}</small>}
      </td>
      <td data-label="Task type">{run.task_type === "image_classification" ? "Image classification" : run.task_type === "dimensionality_reduction" ? "Dimensionality reduction" : presentation.taskType || "—"}</td>
      <td data-label="Target">{presentation.targetColumn || "—"}</td>
      <td data-label="Created"><time dateTime={run.created_at}>{dateTimeLabel(run.created_at)}</time></td>
      <td data-label="Started">{run.started_at ? <time dateTime={run.started_at}>{dateTimeLabel(run.started_at)}</time> : "—"}</td>
      <td data-label="Finished">{run.finished_at ? <time dateTime={run.finished_at}>{dateTimeLabel(run.finished_at)}</time> : "—"}</td>
      <td data-label="Duration">{formatRunDuration(duration)}</td>
      <td data-label="Last updated"><time dateTime={run.updated_at}>{dateTimeLabel(run.updated_at)}</time></td>
      <td data-label="Open">
        <div className="runs-history-row-actions">
          <Link className="button button-ghost" href={navigation.monitorHref} aria-label={`View activity for run ${run.id}`}>Run details</Link>
          {results.map((result) => <Link className="button button-ghost" href={result.href} key={result.href}>{result.label}</Link>)}
          {composition && compositeLinks && <>
            {composition.stages[0]?.artifacts_available && <Link className="button button-ghost" href={compositeLinks.drHref}>Reduction stage</Link>}
            {composition.stages[1]?.artifacts_available && <Link className="button button-ghost" href={compositeLinks.clusteringHref}>Clustering stage</Link>}
            {composition.status === "completed" && <Link className="button button-ghost" href={compositeLinks.visualizationHref}>Visualization</Link>}
            {composition.prediction_available && !run.session_archived && <Link className="button button-ghost" href={compositeLinks.playgroundHref}>Playground</Link>}
            {(composition.report_artifact_id || composition.notebook_artifact_id) && <Link className="button button-ghost" href={compositeLinks.reportsHref}>Reports and notebooks</Link>}
          </>}
          {drLinks && dr && <>
            <Link className="button button-ghost" href={drLinks.visualizationHref}>Visualization Lab</Link>
            {drLinks.playgroundHref && <Link className="button button-ghost" href={drLinks.playgroundHref}>Playground</Link>}
            {(["report", "notebook", "csv"] as const).filter((kind) => kind === "report" ? dr.report_artifact_id : kind === "notebook" ? dr.notebook_artifact_id : dr.result_artifact_id).map((kind) => <Button key={kind} type="button" variant="ghost" disabled={downloading || !accessToken} onClick={() => void downloadDr(kind)}>Download {kind.toUpperCase()}</Button>)}
          </>}
          {run.status === "queued" && (
            <Button type="button" variant="outline" loading={isRetryingDispatch} disabled={!accessToken}
              onClick={() => void (async () => {
                if (!accessToken || isRetryingDispatch) return;
                setIsRetryingDispatch(true);
                setDispatchNotice("");
                setRerunError("");
                try {
                  const result = await retryQueuedRun(accessToken, run.id);
                  setDispatchNotice(`Dispatch retried (${result.dispatch_retry}); the run is queued again.`);
                } catch (error) {
                  if (error instanceof ApiError && error.status === 401) onUnauthorized();
                  else if (error instanceof ApiError && error.status === 409) {
                    setRerunError("This run can no longer be redelivered (a worker already claimed it or it left the queue). Refresh to see its current state.");
                  } else {
                    setRerunError(error instanceof ApiError ? error.message : "Dispatch retry failed.");
                  }
                } finally {
                  setIsRetryingDispatch(false);
                }
              })()}>
              Retry dispatch
            </Button>
          )}
          {run.can_rerun && <Button type="button" variant="outline" loading={isRerunning} disabled={!accessToken} onClick={() => void startRerun()}>Run again</Button>}
        </div>
        {dispatchNotice && <span role="status">{dispatchNotice}</span>}
        {rerunError && <span className="runs-history-rerun-error" role="alert">{rerunError}</span>}
        {downloadError && <span className="runs-history-rerun-error" role="alert">{downloadError}</span>}
      </td>
    </tr>
  );
}

export function RunsHistoryPage() {
  const { accessToken, user, logout } = useAuth();
  const [filters, setFilters] = useState<RunsHistoryFilters>({
    status: "",
    dateFrom: "",
    dateTo: "",
    search: "",
    sortBy: "created_at",
    sortOrder: "desc",
  });
  const [searchDraft, setSearchDraft] = useState("");
  const [page, setPage] = useState(1);
  const [reloadGeneration, setReloadGeneration] = useState(0);
  const [requestResult, setRequestResult] = useState<HistoryRequestResult | null>(null);
  const requestGeneration = useRef(0);
  const invalidDateRange = Boolean(filters.dateFrom && filters.dateTo && filters.dateFrom > filters.dateTo);
  const query = useMemo(() => ({ page, pageSize: PAGE_SIZE, ...filters }), [filters, page]);
  const requestKey = `${user?.id ?? ""}:${reloadGeneration}:${buildRunsHistoryQuery(query)}`;
  const currentResult = requestResult?.key === requestKey ? requestResult : null;
  const data = currentResult?.state === "ready" ? currentResult.data ?? null : null;
  const loadState: RunsHistoryLoadState = invalidDateRange
    ? "error"
    : currentResult === null
      ? "loading"
      : currentResult.state === "error"
        ? "error"
        : "ready";
  const loadError = invalidDateRange
    ? "The start date must be on or before the end date."
    : currentResult?.state === "error"
      ? currentResult.error ?? "Run history could not be loaded. Please try again."
      : "";

  useEffect(() => {
    if (!accessToken || invalidDateRange) return;
    const requestId = ++requestGeneration.current;
    let active = true;
    const controller = new AbortController();
    listRunHistory(accessToken, query, controller.signal)
      .then((response) => {
        if (!isCurrentRunsHistoryRequest(active, requestId, requestGeneration.current)) return;
        const validPage = reconcileRunsHistoryPage(page, response.total_pages);
        if (validPage !== page) {
          setPage(validPage);
          return;
        }
        setRequestResult({ key: requestKey, state: "ready", data: response });
      })
      .catch((error: unknown) => {
        if (!isCurrentRunsHistoryRequest(active, requestId, requestGeneration.current)) return;
        if (isApiCancelled(error)) {
          setRequestResult({ key: requestKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          logout();
          return;
        }
        const failure = runsHistoryFailureState(error, isApiCancelled, historyErrorMessage);
        setRequestResult({ key: requestKey, state: failure.state, error: failure.message });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [accessToken, invalidDateRange, logout, page, query, requestKey]);

  const hasActiveFilters = Boolean(
    filters.status || filters.taskType || filters.dateFrom || filters.dateTo || filters.search,
  );
  const contentState = runsHistoryContentState(loadState, Boolean(data?.items.length));
  const updateFilter = useCallback(<Key extends keyof RunsHistoryFilters>(key: Key, value: RunsHistoryFilters[Key]) => {
    setFilters((current) => ({ ...current, [key]: value }));
    setPage(1);
  }, []);

  const pageCount = Math.max(1, data?.total_pages ?? 1);
  const pageDescription = useMemo(() => {
    if (!data || data.total === 0) return "No saved runs";
    const first = (data.page - 1) * data.page_size + 1;
    const last = Math.min(data.page * data.page_size, data.total);
    return `Showing ${first}–${last} of ${data.total.toLocaleString(intlLocale(currentLocale()))} runs`;
  }, [data]);

  const applySearch = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    updateFilter("search", searchDraft.trim());
  };

  const clearFilters = () => {
    setSearchDraft("");
    setFilters({ status: "", dateFrom: "", dateTo: "", search: "", sortBy: "created_at", sortOrder: "desc" });
    setPage(1);
  };

  const applySort = (value: string) => {
    const [sortBy, sortOrder] = value.split(":");
    if ((sortBy === "created_at" || sortBy === "updated_at") && (sortOrder === "asc" || sortOrder === "desc")) {
      setFilters((current) => ({ ...current, sortBy, sortOrder }));
      setPage(1);
    }
  };

  return (
    <AppShell
      title="Runs History"
      eyebrow="ANALYSIS LIBRARY"
      description="Review persisted run status and progress. Run details identify the selected run; model records, artifacts, and reports are scoped to its dataset session."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Runs" }]}
      activeItem="Runs"
      homeHref="/workspace"
      actions={<Button type="button" variant="outline" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} disabled={loadState === "loading"} onClick={() => setReloadGeneration((value) => value + 1)}>Refresh runs</Button>}
    >
      <div className={`runs-history-page ${styles.page}`}>
        <div className="runs-history-status-filter" role="group" aria-label="Filter runs by status">
          {STATUS_OPTIONS.map((option) => (
            <button
              type="button"
              key={option.value || "all"}
              className="runs-history-status-option"
              aria-pressed={filters.status === option.value}
              onClick={() => updateFilter("status", option.value)}
            >
              {option.label}
            </button>
          ))}
        </div>
        <Card className="runs-history-toolbar">
          <form className="runs-history-search" onSubmit={applySearch}>
            <TextInput
              label="Search runs"
              type="search"
              value={searchDraft}
              maxLength={100}
              onChange={(event) => setSearchDraft(event.currentTarget.value)}
              placeholder="Dataset name or run ID"
            />
            <Button type="submit" leadingIcon={<Search size={14} aria-hidden="true" />}>Search</Button>
          </form>
          <div className="runs-history-filters">
            <SelectField label="Task type" value={filters.taskType ?? ""} options={TASK_OPTIONS} onChange={(event) => updateFilter("taskType", event.currentTarget.value)} />
            <TextInput label="Created from (local date)" type="date" value={filters.dateFrom} onChange={(event) => updateFilter("dateFrom", event.currentTarget.value)} />
            <TextInput label="Created through (local date)" type="date" value={filters.dateTo} onChange={(event) => updateFilter("dateTo", event.currentTarget.value)} />
            <SelectField
              label="Sort runs"
              value={`${filters.sortBy}:${filters.sortOrder}`}
              options={SORT_OPTIONS}
              onChange={(event) => applySort(event.currentTarget.value)}
            />
            {hasActiveFilters && <Button type="button" variant="ghost" onClick={clearFilters}>Clear filters</Button>}
          </div>
        </Card>

        {loadError && (
          <div className="runs-history-error-row">
            <Alert tone="error" title="Run history unavailable">{loadError}</Alert>
            <Button type="button" variant="outline" onClick={() => setReloadGeneration((value) => value + 1)}>Try again</Button>
          </div>
        )}

        <section className="runs-history-section" aria-labelledby="runs-history-heading">
          <div className="runs-history-section-heading">
            <div><span className="section-overline">YOUR ANALYSES</span><h2 id="runs-history-heading">All runs</h2></div>
            {loadState === "ready" && <span className="runs-history-count" aria-live="polite">{pageDescription}</span>}
          </div>
          <Card className="runs-history-table-card">
            {contentState === "loading" ? <HistorySkeleton /> : contentState === "error" ? (
              <EmptyState title="Run history could not be shown" description="Retry the request after checking the filters or your connection." />
            ) : contentState === "empty" ? (
              currentResult?.state === "cancelled" ? (
                <EmptyState title="History request cancelled" description="Refresh the run list to load your saved history." action={<Button type="button" variant="outline" onClick={() => setReloadGeneration((value) => value + 1)}>Refresh runs</Button>} />
              ) : hasActiveFilters ? (
                <EmptyState title="No runs match these filters" description="Change the status, date range, or search text and try again." action={<Button type="button" variant="outline" onClick={clearFilters}>Clear filters</Button>} />
              ) : (
                <EmptyState title="No analysis runs yet" description="Choose one of your datasets and start an analysis to see it here." action={<Link className="button button-primary" href="/workspace/datasets">View datasets</Link>} />
              )
            ) : (
              <div className="runs-history-table-scroll">
                <table className="runs-history-table">
                  <thead><tr>
                    <th scope="col">Dataset / run</th><th scope="col">Status</th><th scope="col">Progress</th>
                    <th scope="col">Task type</th><th scope="col">Target</th><th scope="col">Created</th>
                    <th scope="col">Started</th><th scope="col">Finished</th><th scope="col">Duration</th>
                    <th scope="col">Last updated</th><th scope="col">Open</th>
                  </tr></thead>
                  <tbody>{data?.items.map((run) => <RunRow key={run.id} run={run} accessToken={accessToken} onUnauthorized={logout} />)}</tbody>
                </table>
              </div>
            )}
          </Card>
        </section>

        {loadState === "ready" && data && data.total > 0 && (
          <nav className="runs-history-pagination" aria-label="Run history pages">
            <Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={!data.has_previous} onClick={() => setPage((current) => Math.max(1, current - 1))}>Previous</Button>
            <span aria-live="polite">Page {data.page} of {pageCount}</span>
            <Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={!data.has_next} onClick={() => setPage((current) => current + 1)}>Next</Button>
          </nav>
        )}

        <p className="runs-history-note"><Activity size={13} aria-hidden="true" /> Status and progress come from persisted run records.</p>
      </div>
    </AppShell>
  );
}
