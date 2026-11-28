"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import Link from "next/link";
import { Activity, ChevronLeft, ChevronRight, RefreshCw, Search } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { ACTIVE_RUN_STATUSES, runStatusPresentation } from "@/features/agent-workspace/run-state";
import { listRunHistory } from "@/features/runs/runs-history-api";
import {
  buildRunsHistoryQuery,
  isCurrentRunsHistoryRequest,
  reconcileRunsHistoryPage,
  runHistoryNavigation,
  runsHistoryFailureState,
  runsHistoryContentState,
  runHistoryRowPresentation,
  type RunsHistoryFilters,
  type RunsHistoryLoadState,
} from "@/features/runs/runs-history-state";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import type { RunHistoryItem, RunHistoryPage } from "@/types/api";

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
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(parsed);
}

function HistorySkeleton() {
  return (
    <div className="runs-history-skeleton" role="status" aria-label="Loading run history">
      {Array.from({ length: 6 }, (_, index) => <Skeleton key={index} />)}
    </div>
  );
}

function RunRow({ run }: { run: RunHistoryItem }) {
  const presentation = runHistoryRowPresentation(run, runStatusPresentation, ACTIVE_RUN_STATUSES);
  const navigation = runHistoryNavigation(run);
  const progress = presentation.progress;

  return (
    <tr>
      <th scope="row">
        <span className="runs-history-dataset">{run.dataset_name}</span>
        <code className="runs-history-id" title={run.id}>{presentation.runIdLabel}</code>
      </th>
      <td><Badge tone={presentation.statusTone}>{presentation.statusLabel}</Badge></td>
      <td>
        {progress !== null ? (
          <div className="runs-history-progress">
            <progress value={progress} max={100} aria-label={`${progress}% complete`} />
            <span>{progress}%</span>
          </div>
        ) : "—"}
      </td>
      <td>{presentation.taskType || "—"}</td>
      <td>{presentation.targetColumn || "—"}</td>
      <td><time dateTime={run.created_at}>{dateTimeLabel(run.created_at)}</time></td>
      <td><time dateTime={run.updated_at}>{dateTimeLabel(run.updated_at)}</time></td>
      <td>
        <div className="runs-history-row-actions">
          <Link className="button button-ghost" href={navigation.resultsHref} aria-label={`View details for run ${run.id}`}>Run details</Link>
          <Link className="button button-ghost" href={navigation.reportsHref} aria-label={`View session reports for ${run.dataset_name}`}>Session reports</Link>
        </div>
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
        if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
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
    filters.status || filters.dateFrom || filters.dateTo || filters.search,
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
    return `Showing ${first}–${last} of ${data.total.toLocaleString()} runs`;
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
      statusLabel="Private workspace"
      actions={<Button type="button" variant="outline" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} disabled={loadState === "loading"} onClick={() => setReloadGeneration((value) => value + 1)}>Refresh runs</Button>}
    >
      <div className="runs-history-page">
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
            <SelectField label="Status" value={filters.status} options={STATUS_OPTIONS} onChange={(event) => updateFilter("status", event.currentTarget.value)} />
            <TextInput label="Created from (UTC date)" type="date" value={filters.dateFrom} onChange={(event) => updateFilter("dateFrom", event.currentTarget.value)} />
            <TextInput label="Created through (UTC date)" type="date" value={filters.dateTo} onChange={(event) => updateFilter("dateTo", event.currentTarget.value)} />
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
                    <th scope="col">Last updated</th><th scope="col">Open</th>
                  </tr></thead>
                  <tbody>{data?.items.map((run) => <RunRow key={run.id} run={run} />)}</tbody>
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
