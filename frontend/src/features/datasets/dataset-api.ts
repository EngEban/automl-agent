import { apiRequest } from "@/lib/api/client";
import type { SessionDeleteResult, SessionDetails } from "@/types/api";

export interface SessionImportFields {
  name: string;
  target_column?: string;
}

export function createSessionFromUrl(
  token: string,
  values: SessionImportFields & { url: string },
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails, typeof values>("/sessions", {
    method: "POST",
    token,
    body: values,
    signal,
    timeoutMs: 300_000,
  });
}

export function createSessionFromKaggle(
  token: string,
  values: SessionImportFields & { kaggle_ref: string },
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails, typeof values>("/sessions/kaggle", {
    method: "POST",
    token,
    body: values,
    signal,
    timeoutMs: 300_000,
  });
}

export function renameDatasetSession(
  token: string,
  sessionId: string,
  name: string,
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails, { name: string }>(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    token,
    body: { name },
    signal,
  });
}

export function deleteDatasetSession(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionDeleteResult> {
  return apiRequest<SessionDeleteResult>(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
    token,
    signal,
  });
}
