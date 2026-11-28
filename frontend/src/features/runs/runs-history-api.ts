import { apiRequest } from "@/lib/api/client";
import type { RunHistoryPage } from "@/types/api";
import { buildRunsHistoryQuery, type RunsHistoryQuery } from "@/features/runs/runs-history-state";

export function listRunHistory(
  token: string,
  query: RunsHistoryQuery,
  signal?: AbortSignal,
): Promise<RunHistoryPage> {
  return apiRequest<RunHistoryPage>(`/runs?${buildRunsHistoryQuery(query)}`, { token, signal });
}
