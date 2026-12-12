import type { RunHistoryItem } from "../../types/api";

export type RunsHistoryLoadState = "loading" | "ready" | "error";
export type RunsHistoryContentState = RunsHistoryLoadState | "empty";
export type RunsHistorySortBy = "created_at" | "updated_at";
export type RunsHistorySortOrder = "asc" | "desc";

export interface RunsHistoryFilters {
  status: string;
  dateFrom: string;
  dateTo: string;
  search: string;
  sortBy: RunsHistorySortBy;
  sortOrder: RunsHistorySortOrder;
}

export interface RunsHistoryQuery extends RunsHistoryFilters {
  page: number;
  pageSize: number;
}

export function buildRunsHistoryQuery(query: RunsHistoryQuery): string {
  const params = new URLSearchParams({
    page: String(query.page),
    page_size: String(query.pageSize),
    sort_by: query.sortBy,
    sort_order: query.sortOrder,
  });
  if (query.status) params.set("status", query.status);
  if (query.dateFrom) params.set("date_from", query.dateFrom);
  if (query.dateTo) params.set("date_to", query.dateTo);
  if (query.search.trim()) params.set("search", query.search.trim());
  return params.toString();
}

export function runsHistoryContentState(
  state: RunsHistoryLoadState,
  hasItems: boolean,
): RunsHistoryContentState {
  if (state === "loading" || state === "error") return state;
  return hasItems ? "ready" : "empty";
}

export function isCurrentRunsHistoryRequest(
  active: boolean,
  requestGeneration: number,
  currentGeneration: number,
): boolean {
  return active && requestGeneration === currentGeneration;
}

export function shortRunId(runId: string): string {
  return runId.slice(0, 8);
}

export function runHistoryRowPresentation(
  run: RunHistoryItem,
  presentStatus: (status: string) => { label: string; tone: "success" | "warning" | "error" | "info" | "neutral" },
  activeStatuses: ReadonlySet<string>,
): {
  runIdLabel: string;
  statusLabel: string;
  statusTone: "neutral" | "blue" | "green" | "amber" | "red";
  progress: number | null;
  taskType: string | null;
  targetColumn: string | null;
  currentStep: string | null;
  errorSummary: string | null;
  canRerun: boolean;
} {
  const presentation = presentStatus(run.status);
  const statusTone = presentation.tone === "info"
    ? "blue"
    : presentation.tone === "success"
      ? "green"
      : presentation.tone === "warning"
        ? "amber"
        : presentation.tone === "error"
          ? "red"
          : "neutral";
  const progress = activeStatuses.has(run.status)
    && Number.isFinite(run.progress_percent)
    && Number.isInteger(run.progress_percent)
    && run.progress_percent >= 0
    && run.progress_percent <= 100
    ? run.progress_percent
    : null;
  return {
    runIdLabel: shortRunId(run.id),
    statusLabel: presentation.label,
    statusTone,
    progress,
    taskType: run.task_type,
    targetColumn: run.target_column,
    currentStep: run.current_step ?? null,
    errorSummary: run.error_summary ?? null,
    canRerun: run.can_rerun === true,
  };
}

export function runHistoryResultLinks(run: RunHistoryItem): Array<{ label: string; href: string }> {
  return run.user_response?.results.filter((result) =>
    (result.href.startsWith("/workspace/results?") || result.href.startsWith("/workspace/reports?"))
    && !result.href.startsWith("//")
    && !result.href.includes("\\")
    && !/[\r\n]/.test(result.href),
  ) ?? [];
}

export function reconcileRunsHistoryPage(page: number, totalPages: number): number {
  return Math.min(Math.max(page, 1), Math.max(totalPages, 1));
}

export function runsHistoryFailureState(
  error: unknown,
  isCancelled: (error: unknown) => boolean,
  formatError: (error: unknown) => string,
): { state: "ready" | "error"; message: string } {
  if (isCancelled(error)) return { state: "ready", message: "" };
  return { state: "error", message: formatError(error) };
}

export function runHistoryNavigation(run: { id: string; session_id: string }): {
  resultsHref: string;
  monitorHref: string;
} {
  const resultQuery = new URLSearchParams({
    session_id: run.session_id,
    run_id: run.id,
  });
  return {
    resultsHref: `/workspace/results?${resultQuery.toString()}`,
    monitorHref: `/workspace/agent?${resultQuery.toString()}`,
  };
}

