import { apiRequest } from "@/lib/api/client";
import { assertFields } from "@/lib/api/response-validation";
import { visualizationQueryParams } from "./visualization-state";
import type { VisualizationQuery, VisualizationResponse } from "./visualization-types";

export function getVisualization(
  token: string,
  sessionId: string,
  query: VisualizationQuery,
  signal?: AbortSignal,
): Promise<VisualizationResponse> {
  const params = visualizationQueryParams(query);
  return apiRequest<VisualizationResponse>(
    `/visualizations/${encodeURIComponent(sessionId)}?${params.toString()}`,
    { token, signal, validateResponse: (value) => assertFields(value, { session_id: "string", data: "array", columns: "array", available_charts: "array" }) },
  );
}
