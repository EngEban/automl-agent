import { apiRequest } from "@/lib/api/client";
import type { UploadProgress } from "@/lib/api/upload-transport";
import { uploadTimeoutMs } from "@/features/dashboard/upload-operation";
import { assertFields, assertItemsFields, assertNestedItemsFields } from "@/lib/api/response-validation";
import type { DashboardSession, DashboardSummary, SessionDetails, SessionListItem } from "@/types/api";

const SESSION_PAGE_SIZE = 50;

export function listRecentSessions(token: string): Promise<SessionListItem[]> {
  return apiRequest<SessionListItem[]>(`/sessions?limit=${SESSION_PAGE_SIZE}&offset=0`, {
    token,
    validateResponse: (value) => assertItemsFields(value, {
      id: "nonempty-string", name: "string", status: "string", created_at: "string",
    }),
  });
}

export function getDashboardSummary(token: string): Promise<DashboardSummary> {
  return apiRequest<DashboardSummary>("/dashboard/summary?activity_limit=10", {
    token,
    validateResponse: (value) => assertNestedItemsFields(value, {
      datasets_total: "number",
      runs_total: "number",
      runs_completed: "number",
      runs_failed: "number",
      runs_active: "number",
      models_total: "number",
      activity: "array",
      recent_runs: "array",
    }, {
      activity: { id: "nonempty-string", kind: "string", title: "string", created_at: "string" },
      recent_runs: {
        id: "nonempty-string", session_id: "string", session_name: "string",
        status: "string", progress_percent: "number", created_at: "string",
      },
    }),
  });
}

export interface DashboardData {
  sessions: DashboardSession[] | null;
  summary: DashboardSummary | null;
  /** First failure when exactly one half loaded (FRESH-F12). */
  partialError: unknown;
}

export async function loadDashboard(token: string): Promise<DashboardData> {
  // FRESH-F12: allSettled so one failing half (e.g. summary) does
  // not blank the half that loaded. Both failing rethrows the
  // first error so the page keeps its full-error state.
  const [sessions, summary] = await Promise.allSettled([
    listDashboardSessions(token),
    getDashboardSummary(token),
  ]);
  if (sessions.status === "rejected" && summary.status === "rejected") {
    throw sessions.reason;
  }
  return {
    sessions: sessions.status === "fulfilled" ? sessions.value : null,
    summary: summary.status === "fulfilled" ? summary.value : null,
    partialError: sessions.status === "rejected"
      ? sessions.reason
      : summary.status === "rejected"
        ? summary.reason
        : null,
  };
}

export async function listDashboardSessions(token: string): Promise<DashboardSession[]> {
  // CR4-15: the list payload carries updated_at + dataset counts;
  // no per-session detail fan-out.
  return listRecentSessions(token);
}

export function uploadDatasetSession(
  token: string,
  values: {
    name: string;
    file: File;
    targetColumn: string;
    idempotencyKey: string;
    signal?: AbortSignal;
    onProgress?: (progress: UploadProgress) => void;
  },
): Promise<SessionDetails> {
  const body = new FormData();
  body.set("name", values.name);
  body.set("file", values.file);
  if (values.targetColumn.trim()) body.set("target_column", values.targetColumn.trim());

  return apiRequest<SessionDetails, FormData>("/sessions/upload", {
    method: "POST",
    token,
    body,
    signal: values.signal,
    headers: { "Idempotency-Key": values.idempotencyKey },
    timeoutMs: uploadTimeoutMs(values.file.size),
    onUploadProgress: values.onProgress,
    // FRESH-F3: dataset upload response shape.
    validateResponse: (value) => assertFields(value, {
      id: "nonempty-string", name: "string", status: "string",
      source_type: "string", dataset_meta: "object",
    }),
  });
}
