import { apiRequest } from "@/lib/api/client";
import type { SessionListItem, SessionRecentDismissalResult } from "@/types/api";

export function listDatasetRecents(
  token: string,
  signal?: AbortSignal,
): Promise<SessionListItem[]> {
  return apiRequest<SessionListItem[]>("/sessions/recommendations", { token, signal });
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
  return apiRequest<SessionListItem[]>(`/sessions?${query.toString()}`, { token, signal });
}

export function recordDatasetSessionUse(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionListItem> {
  return apiRequest<SessionListItem>(
    `/sessions/${encodeURIComponent(sessionId)}/use`,
    { method: "POST", token, signal },
  );
}

export function dismissDatasetRecent(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionRecentDismissalResult> {
  return apiRequest<SessionRecentDismissalResult>(
    `/sessions/${encodeURIComponent(sessionId)}/recent`,
    { method: "DELETE", token, signal },
  );
}
