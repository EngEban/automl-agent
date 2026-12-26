import { apiRequest } from "@/lib/api/client";
import type { UploadProgress } from "@/lib/api/upload-transport";
import { uploadTimeoutMs } from "@/features/dashboard/upload-operation";
import { assertArray, assertFields } from "@/lib/api/response-validation";
import type { DashboardSession, DashboardSummary, SessionDetails, SessionListItem } from "@/types/api";

const SESSION_PAGE_SIZE = 50;

export function listRecentSessions(token: string): Promise<SessionListItem[]> {
  return apiRequest<SessionListItem[]>(`/sessions?limit=${SESSION_PAGE_SIZE}&offset=0`, {
    token, validateResponse: (value) => assertArray(value),
  });
}

export function getDashboardSummary(token: string): Promise<DashboardSummary> {
  return apiRequest<DashboardSummary>("/dashboard/summary?activity_limit=10", {
    token,
    validateResponse: (value) => assertFields(value, {
      datasets_total: "number",
      runs_total: "number",
      models_total: "number",
      activity: "array",
      recent_runs: "array",
    }),
  });
}

export interface DashboardData {
  sessions: DashboardSession[];
  summary: DashboardSummary;
}

export async function loadDashboard(token: string): Promise<DashboardData> {
  const [sessions, summary] = await Promise.all([
    listDashboardSessions(token),
    getDashboardSummary(token),
  ]);
  return { sessions, summary };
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
  });
}
