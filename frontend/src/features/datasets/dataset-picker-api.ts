import { apiRequest } from "@/lib/api/client";
import { assertArray, assertFields } from "@/lib/api/response-validation";
import type { SessionListItem, SessionRecentDismissalResult } from "@/types/api";

export function listDatasetRecents(
  token: string,
  signal?: AbortSignal,
): Promise<SessionListItem[]> {
  return apiRequest<SessionListItem[]>("/sessions/recommendations", { token, signal, validateResponse: (value) => assertArray(value) });
}

export function searchDatasetSessions(
  token: string,
  search: string,
  limit = 50,
  offset = 0,
  signal?: AbortSignal,
): Promise<SessionListItem[]> {
  const query = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  if (search.trim()) query.set("search", search.trim());
  return apiRequest<SessionListItem[]>(`/sessions?${query.toString()}`, { token, signal, validateResponse: (value) => assertArray(value) });
}

export function recordDatasetSessionUse(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionListItem> {
  return apiRequest<SessionListItem>(
    `/sessions/${encodeURIComponent(sessionId)}/use`,
    { method: "POST", token, signal, validateResponse: (value) => assertFields(value, { id: "string", name: "string", status: "string" }) },
  );
}

export function dismissDatasetRecent(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionRecentDismissalResult> {
  return apiRequest<SessionRecentDismissalResult>(
    `/sessions/${encodeURIComponent(sessionId)}/recent`,
    { method: "DELETE", token, signal, validateResponse: (value) => assertFields(value, { dismissed: "boolean" }) },
  );
}
