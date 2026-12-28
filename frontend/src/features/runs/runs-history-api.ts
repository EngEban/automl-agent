import { apiRequest } from "@/lib/api/client";
import type { ChatAcceptedResponse, RunHistoryPage } from "@/types/api";
import { buildRunsHistoryQuery, type RunsHistoryQuery } from "@/features/runs/runs-history-state";
import { assertPage, assertRecord } from "@/lib/api/response-validation";

export function listRunHistory(
  token: string,
  query: RunsHistoryQuery,
  signal?: AbortSignal,
): Promise<RunHistoryPage> {
  return apiRequest<RunHistoryPage>(`/runs?${buildRunsHistoryQuery(query)}`, {
    token, signal, validateResponse: (value) => assertPage(value),
  });
}

/** CR4-17: redeliver a queued run no worker has claimed yet. */
export function retryQueuedRun(
  token: string,
  runId: string,
): Promise<{ run_id: string; status: string; dispatch_retry: number }> {
  return apiRequest(`/runs/${encodeURIComponent(runId)}/retry`, {
    method: "POST",
    token,
    timeoutMs: 60_000,
    validateResponse: (value) => assertRecord(value),
  });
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
