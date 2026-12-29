import { apiRequest } from "@/lib/api/client";
import type { ChatAcceptedResponse, RunHistoryPage } from "@/types/api";
import { buildRunsHistoryQuery, type RunsHistoryQuery } from "@/features/runs/runs-history-state";
import { assertFields, assertPageItems } from "@/lib/api/response-validation";

export function listRunHistory(
  token: string,
  query: RunsHistoryQuery,
  signal?: AbortSignal,
): Promise<RunHistoryPage> {
  return apiRequest<RunHistoryPage>(`/runs?${buildRunsHistoryQuery(query)}`, {
    token,
    signal,
    validateResponse: (value) => assertPageItems(value, {
      id: "nonempty-string", session_id: "string", dataset_name: "string",
      status: "string", progress_percent: "number",
      created_at: "string", updated_at: "string", can_rerun: "boolean",
    }),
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
    validateResponse: (value) => assertFields(value, {
      run_id: "nonempty-string", status: "string", dispatch_retry: "number",
    }),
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
    // FRESH-F3: rerun accepted-response shape.
    validateResponse: (value) => assertFields(value, {
      run_id: "nonempty-string", status: "string", status_url: "string",
    }),
  });
}
