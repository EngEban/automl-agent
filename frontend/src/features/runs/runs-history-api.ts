import { apiRequest } from "@/lib/api/client";
import type { ChatAcceptedResponse, RunHistoryPage } from "@/types/api";
import { buildRunsHistoryQuery, type RunsHistoryQuery } from "@/features/runs/runs-history-state";

export function listRunHistory(
  token: string,
  query: RunsHistoryQuery,
  signal?: AbortSignal,
): Promise<RunHistoryPage> {
  return apiRequest<RunHistoryPage>(`/runs?${buildRunsHistoryQuery(query)}`, { token, signal });
}

export function rerunRun(
  token: string,
  runId: string,
  idempotencyKey: string,
): Promise<ChatAcceptedResponse> {
  return apiRequest<ChatAcceptedResponse>(`/runs/${encodeURIComponent(runId)}/rerun`, {
    method: "POST",
    token,
    headers: { "Idempotency-Key": idempotencyKey },
  });
}
