import { apiDownloadFile, apiRequest } from "@/lib/api/client";
import { assertArray, assertFields, assertPage } from "@/lib/api/response-validation";
import { listModelRegistry } from "@/features/models/model-registry-api";
import type { AnomalyResultsPage, AnomalyVisualizationResponse, ClusteringVisualizationResponse, DimensionalityReductionResultsPage, DimensionalityReductionSummary, DimensionalityReductionVisualization, RegisteredModelVersion, SessionArtifact, TargetlessFittedRowsPage } from "@/types/api";

export type DownloadableArtifactType = "report" | "report_html" | "notebook" | "cleaned_data";

const artifactDownloadPaths: Record<DownloadableArtifactType, string> = {
  report: "report",
  report_html: "report-html",
  notebook: "notebook",
  cleaned_data: "cleaned-dataset",
};

export function listSessionModelVersions(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<RegisteredModelVersion[]> {
  return apiRequest<RegisteredModelVersion[]>(
    `/predict/models/${encodeURIComponent(sessionId)}`,
    { token, signal, validateResponse: (value) => assertArray(value) },
  );
}

export async function listRunModelVersions(
  token: string,
  runId: string,
  signal?: AbortSignal,
): Promise<{ models: RegisteredModelVersion[]; hasMore: boolean }> {
  const page = await listModelRegistry(token, {
    page: 1,
    pageSize: 100,
    search: "",
    taskType: "",
    sortBy: "created_at",
    sortOrder: "desc",
    runId,
  }, signal);
  return {
    models: page.items.map((item) => ({
      id: item.id,
      model_name: item.model_name ?? "Unnamed model",
      version: item.version,
      metrics: item.metrics,
      status: item.lifecycle_status,
      run_id: item.run_id,
      experiment_id: item.experiment_id,
      experiment_name: item.experiment_name,
      task_type: item.task_type,
      target_column: item.target_column,
    })),
    hasMore: page.has_more,
  };
}

export function listSessionArtifacts(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionArtifact[]> {
  return apiRequest<SessionArtifact[]>(`/artifacts/${encodeURIComponent(sessionId)}`, { token, signal, validateResponse: (value) => assertArray(value) });
}

export function downloadSessionArtifact(
  token: string,
  sessionId: string,
  artifactType: DownloadableArtifactType,
  signal?: AbortSignal,
  runId?: string,
){
  const query = runId
    ? `?run_id=${encodeURIComponent(runId)}`
    : "";
  return apiDownloadFile(
    `/artifacts/${encodeURIComponent(sessionId)}/${artifactDownloadPaths[artifactType]}${query}`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export function downloadSessionArtifactById(
  token: string,
  sessionId: string,
  artifactId: string,
  signal?: AbortSignal,
  format?: "pdf" | "html",
) {
  const query = format ? `?format=${encodeURIComponent(format)}` : "";
  return apiDownloadFile(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/download${query}`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export type NotebookEnvironment = "download" | "colab" | "kaggle";

export function exportPortableNotebook(
  token: string,
  sessionId: string,
  runId: string,
  environment: NotebookEnvironment,
  signal?: AbortSignal,
) {
  const query = new URLSearchParams({ environment });
  return apiDownloadFile(
    `/artifacts/${encodeURIComponent(sessionId)}/runs/${encodeURIComponent(runId)}/notebook/export?${query.toString()}`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export function getTargetlessFittedRows(
  token: string,
  sessionId: string,
  artifactId: string,
  offset: number,
  signal?: AbortSignal,
): Promise<TargetlessFittedRowsPage> {
  const query = new URLSearchParams({ offset: String(offset), limit: "100" });
  return apiRequest<TargetlessFittedRowsPage>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/fitted-rows?${query.toString()}`,
    { token, signal, validateResponse: (value) => assertPage(value) },
  );
}

export function getAnomalyResults(
  token: string,
  sessionId: string,
  artifactId: string,
  offset: number,
  label: "all" | "inlier" | "anomaly",
  order: "source_order" | "most_anomalous",
  signal?: AbortSignal,
): Promise<AnomalyResultsPage> {
  const query = new URLSearchParams({ offset: String(offset), limit: "100", label, order });
  return apiRequest<AnomalyResultsPage>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/anomaly-results?${query.toString()}`,
    { token, signal, validateResponse: (value) => assertPage(value) },
  );
}

export function downloadAnomalyResults(token: string, sessionId: string, artifactId: string, signal?: AbortSignal) {
  return apiDownloadFile(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/anomaly-results/download`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export function getDimensionalityReductionSummary(
  token: string,
  sessionId: string,
  artifactId: string,
  signal?: AbortSignal,
): Promise<DimensionalityReductionSummary> {
  return apiRequest<DimensionalityReductionSummary>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/dimensionality-reduction`,
    { token, signal, validateResponse: (value) => assertFields(value, { estimator_id: "string", component_count: "number", output_feature_names: "array" }) },
  );
}

export function getDimensionalityReductionResults(
  token: string,
  sessionId: string,
  artifactId: string,
  offset: number,
  componentOffset: number,
  signal?: AbortSignal,
): Promise<DimensionalityReductionResultsPage> {
  const query = new URLSearchParams({
    offset: String(offset),
    limit: "100",
    component_offset: String(componentOffset),
    component_limit: "12",
  });
  return apiRequest<DimensionalityReductionResultsPage>(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/dimensionality-reduction/preview?${query.toString()}`,
    { token, signal, validateResponse: (value) => assertPage(value) },
  );
}

export function downloadDimensionalityReductionResults(
  token: string,
  sessionId: string,
  artifactId: string,
  signal?: AbortSignal,
) {
  return apiDownloadFile(
    `/artifacts/${encodeURIComponent(sessionId)}/artifact/${encodeURIComponent(artifactId)}/dimensionality-reduction/export.csv`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export function getClusteringVisualization(
  token: string,
  sessionId: string,
  runId: string,
  x: string,
  y: string,
  signal?: AbortSignal,
): Promise<ClusteringVisualizationResponse> {
  const query = new URLSearchParams({ run_id: runId, x, y, limit: "1500" });
  return apiRequest<ClusteringVisualizationResponse>(
    `/visualizations/${encodeURIComponent(sessionId)}/clustering?${query.toString()}`,
    { token, signal, validateResponse: (value) => assertFields(value, { session_id: "string", data: "array", features: "array", centers: "array" }) },
  );
}

export function getDimensionalityReductionVisualization(
  token: string, sessionId: string, runId: string, x: number, y: number | null, signal?: AbortSignal,
): Promise<DimensionalityReductionVisualization> {
  const query = new URLSearchParams({ run_id: runId, x: String(x), limit: "1500" });
  if (y !== null) query.set("y", String(y));
  return apiRequest<DimensionalityReductionVisualization>(
    `/visualizations/${encodeURIComponent(sessionId)}/dimensionality-reduction?${query.toString()}`,
    { token, signal, validateResponse: (value) => assertFields(value, { session_id: "string", data: "array", component_names: "array", x_index: "number", diagnostics: "object" }) },
  );
}

export function getCompositeVisualization(token: string, sessionId: string, runId: string, x: number, y: number | null, signal?: AbortSignal) {
  const query = new URLSearchParams({ run_id: runId, x: String(x), limit: "1500" });
  if (y !== null) query.set("y", String(y));
  return apiRequest<CompositeVisualization>(`/visualizations/${encodeURIComponent(sessionId)}/composite?${query}`, { token, signal, validateResponse: (value) => assertFields(value, { session_id: "string", data: "array", component_names: "array", clustering_result_artifact_id: "string" }) });
}

export function getAnomalyVisualization(
  token: string,
  sessionId: string,
  runId: string,
  x?: string,
  y?: string,
  signal?: AbortSignal,
): Promise<AnomalyVisualizationResponse> {
  const query = new URLSearchParams({ run_id: runId, limit: "1500" });
  if (x) query.set("x", x);
  if (y) query.set("y", y);
  return apiRequest<AnomalyVisualizationResponse>(
    `/visualizations/${encodeURIComponent(sessionId)}/anomaly?${query.toString()}`,
    { token, signal, validateResponse: (value) => assertFields(value, { session_id: "string", data: "array", features: "array", top_anomalies: "array" }) },
  );
}
import type { CompositeVisualization } from "@/types/api";
