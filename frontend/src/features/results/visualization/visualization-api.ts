import { apiRequest } from "@/lib/api/client";
import type { VisualizationQuery, VisualizationResponse } from "./visualization-types";

export function getVisualization(
  token: string,
  sessionId: string,
  query: VisualizationQuery,
  signal?: AbortSignal,
): Promise<VisualizationResponse> {
  const params = new URLSearchParams({ chart: query.chart });
  if (query.x) params.set("x", query.x);
  if (query.y) params.set("y", query.y);
  if (query.group) params.set("group", query.group);
  if (query.bins) params.set("bins", String(query.bins));
  if (query.limit) params.set("limit", String(query.limit));
  if (query.runId) params.set("run_id", query.runId);
  return apiRequest<VisualizationResponse>(
    `/visualizations/${encodeURIComponent(sessionId)}?${params.toString()}`,
    { token, signal },
  );
}
