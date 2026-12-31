import type { ModelRegistryItem } from "@/types/api";

export type ModelRegistrySortBy = "created_at" | "model_name" | "version";
export type ModelRegistrySortOrder = "asc" | "desc";
export type ModelRegistryLoadState = "loading" | "ready" | "error" | "cancelled";
export type ModelRegistryContentState = "loading" | "ready" | "empty" | "error" | "cancelled";
export type ModelLifecycleAction = "promote" | "archive" | "restore";

export interface ModelRegistryQuery {
  page: number;
  pageSize: number;
  search: string;
  taskType: "" | "classification" | "regression" | "image_classification";
  modality?: "" | "tabular" | "image";
  runId?: string;
  sessionId?: string;
  activeOnly?: boolean;
  sortBy: ModelRegistrySortBy;
  sortOrder: ModelRegistrySortOrder;
}

export interface ModelExperimentGroup {
  experimentId: string;
  experimentName: string | null;
  models: ModelRegistryItem[];
}

export function buildModelRegistryQuery(query: ModelRegistryQuery): string {
  const params = new URLSearchParams({
    page: String(query.page),
    page_size: String(query.pageSize),
    sort_by: query.sortBy,
    sort_order: query.sortOrder,
  });
  if (query.search.trim()) params.set("search", query.search.trim());
  if (query.taskType) params.set("task_type", query.taskType);
  if (query.modality) params.set("modality", query.modality);
  if (query.runId) params.set("run_id", query.runId);
  if (query.sessionId) params.set("session_id", query.sessionId);
  if (query.activeOnly) params.set("active_only", "true");
  return params.toString();
}

export function groupModelVersionsByExperiment(items: ModelRegistryItem[]): ModelExperimentGroup[] {
  const groups = new Map<string, ModelExperimentGroup>();
  for (const item of items) {
    let group = groups.get(item.experiment_id);
    if (!group) {
      group = {
        experimentId: item.experiment_id,
        experimentName: item.experiment_name,
        models: [],
      };
      groups.set(item.experiment_id, group);
    }
    group.models.push(item);
  }
  return [...groups.values()].map((group) => ({
    ...group,
    models: [...group.models].sort((left, right) => right.version - left.version || left.id.localeCompare(right.id)),
  }));
}

export function modelRegistryContentState(
  state: ModelRegistryLoadState,
  hasItems: boolean,
): ModelRegistryContentState {
  if (state === "loading") return hasItems ? "ready" : "loading";
  if (state === "cancelled") return hasItems ? "ready" : "cancelled";
  if (state === "error") return "error";
  return hasItems ? "ready" : "empty";
}

export function isCurrentModelRegistryRequest(
  active: boolean,
  requestGeneration: number,
  currentGeneration: number,
): boolean {
  return active && requestGeneration === currentGeneration;
}

export function reconcileModelRegistryPage(page: number, totalPages: number): number {
  return Math.min(Math.max(page, 1), Math.max(totalPages, 1));
}

export function modelVersionDetailHref(modelVersionId: string): string {
  // Query-param route: works in the desktop static export, where
  // arbitrary [modelVersionId] segments cannot be generated.
  return `/workspace/models/detail?id=${encodeURIComponent(modelVersionId)}`;
}

export function modelResultsHref(model: Pick<ModelRegistryItem, "session_id" | "run_id">): string {
  const query = new URLSearchParams({ session_id: model.session_id, run_id: model.run_id });
  return `/workspace/results?${query.toString()}`;
}

export function modelRegistryFailureMessage(error: unknown, options: { detail?: boolean } = {}): string {
  const failure = typeof error === "object" && error !== null
    ? error as { name?: unknown; status?: unknown; message?: unknown }
    : {};
  if (failure.name === "ApiCancelledError") return "";
  if (failure.name === "ApiTimeoutError") return "The request took too long. Check your connection and try again.";
  if (failure.name === "ApiNetworkError" && typeof failure.message === "string") return failure.message;
  if (options.detail && failure.name === "ApiError" && failure.status === 404) {
    return "This model version could not be found in your registry.";
  }
  if (failure.name === "ApiError" && failure.status === 422) {
    return "These model registry filters were not accepted. Adjust them and try again.";
  }
  if (failure.name === "ApiError" && typeof failure.status === "number" && failure.status >= 500) {
    return "The service is temporarily unavailable. Please try again shortly.";
  }
  return options.detail
    ? "Model version details could not be loaded. Please try again."
    : "The model registry could not be loaded. Please try again.";
}

export function modelMetricSummary(metrics: Record<string, unknown>): string {
  const score = metrics.best_score;
  const label = typeof metrics.metric === "string" ? metrics.metric : null;
  if (typeof score === "number" && Number.isFinite(score)) {
    return `${label ?? "Recorded score"}: ${score.toPrecision(4)}`;
  }
  return "No summary metric recorded";
}

export function modelArtifactLabel(available: boolean): string {
  return available ? "Artifact available" : "Artifact unavailable";
}

export function modelLifecycleStatusLabel(status: string): string {
  if (status === "production") return "Promoted";
  if (status === "archived") return "Archived";
  return "Candidate";
}

export function modelLifecycleStatusTone(status: string): "green" | "amber" | "neutral" {
  if (status === "production") return "green";
  if (status === "archived") return "amber";
  return "neutral";
}

export function modelLifecycleActions(status: string): ModelLifecycleAction[] {
  if (status === "production") return ["archive"];
  if (status === "archived") return ["restore"];
  return ["promote", "archive"];
}

export function hasRecordedMetadata(values: Record<string, unknown> | null | undefined): boolean {
  return Boolean(values && Object.keys(values).length > 0);
}
