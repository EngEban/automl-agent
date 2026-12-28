import type { RunHistoryItem } from "../../types/api";

export type RunsHistoryLoadState = "loading" | "ready" | "error";
export type RunsHistoryContentState = RunsHistoryLoadState | "empty";
export type RunsHistorySortBy = "created_at" | "updated_at";
export type RunsHistorySortOrder = "asc" | "desc";

export interface RunsHistoryFilters {
  status: string;
  taskType?: string;
  dateFrom: string;
  dateTo: string;
  search: string;
  sortBy: RunsHistorySortBy;
  sortOrder: RunsHistorySortOrder;
}

export interface RunsHistoryQuery extends RunsHistoryFilters {
  page: number;
  pageSize: number;
  hasTargetlessModel?: boolean;
  runId?: string;
  sessionId?: string;
}

export function buildRunsHistoryQuery(query: RunsHistoryQuery): string {
  const params = new URLSearchParams({
    page: String(query.page),
    page_size: String(query.pageSize),
    sort_by: query.sortBy,
    sort_order: query.sortOrder,
  });
  if (query.status) params.set("status", query.status);
  if (query.taskType) params.set("task_type", query.taskType);
  if (query.hasTargetlessModel) params.set("has_targetless_model", "true");
  if (query.runId) params.set("run_id", query.runId);
  if (query.sessionId) params.set("session_id", query.sessionId);
  if (query.dateFrom) params.set("date_from", query.dateFrom);
  if (query.dateTo) params.set("date_to", query.dateTo);
  if (query.dateFrom || query.dateTo) {
    // Local calendar days, not UTC (CR4-28).
    params.set("tz_offset_minutes", String(-new Date().getTimezoneOffset()));
  }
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
  const links = run.user_response?.results.filter((result) =>
    (result.href.startsWith("/workspace/results?") || result.href.startsWith("/workspace/reports?"))
    && !result.href.startsWith("//")
    && !result.href.includes("\\")
    && !/[\r\n]/.test(result.href),
  ) ?? [];
  if (run.task_type === "targetless_composition") {
    const href = runHistoryNavigation(run).resultsHref;
    return links.some((item) => item.href === href) ? links : [...links, { label: "Composite results", href }];
  }
  if (run.task_type === "dimensionality_reduction" && ["targetless", "agent_targetless"].includes(run.operation_kind ?? "")) {
    const href = runHistoryNavigation(run).resultsHref;
    return links.some((item) => item.href === href) ? links : [...links, { label: "Dimensionality reduction results", href }];
  }
  if (["targetless", "agent_targetless"].includes(run.operation_kind ?? "") && !links.some((item) => item.href.includes(encodeURIComponent(run.id)))) {
    return [...links, { label: run.task_type === "anomaly_detection" ? "Anomaly detection results" : "Clustering results", href: runHistoryNavigation(run).resultsHref }];
  }
  return links;
}

export function compositeHistoryNavigation(run: { id: string; session_id: string }) {
  const { resultsHref } = runHistoryNavigation(run);
  const query = new URLSearchParams({ session_id: run.session_id, run_id: run.id });
  const playground = new URLSearchParams({ composite_session_id: run.session_id, composite_run_id: run.id });
  return {
    resultsHref,
    visualizationHref: `${resultsHref}#dimensionality-reduction-visualization`,
    drHref: `${resultsHref}#composite-dr`,
    clusteringHref: `${resultsHref}#composite-clustering`,
    playgroundHref: `/workspace/playground?${playground}`,
    reportsHref: `/workspace/reports?${query}`,
  };
}

export function dimensionalityReductionNavigation(sessionId: string, runId: string, modelId?: string | null, inverse = false) {
  const results = new URLSearchParams({ session_id: sessionId, run_id: runId });
  const playground = modelId ? new URLSearchParams({ dr_session_id: sessionId, dr_model_id: modelId }) : null;
  if (playground && inverse) playground.set("dr_mode", "inverse_transform");
  return {
    resultsHref: `/workspace/results?${results.toString()}`,
    visualizationHref: `/workspace/results?${results.toString()}#dimensionality-reduction-visualization`,
    playgroundHref: playground ? `/workspace/playground?${playground.toString()}` : null,
  };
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

