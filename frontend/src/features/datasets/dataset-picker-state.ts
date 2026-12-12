import type { SessionListItem } from "@/types/api";

export function uniqueDatasetSessions(sessions: SessionListItem[]): SessionListItem[] {
  const seen = new Set<string>();
  return sessions.filter((session) => {
    if (seen.has(session.id)) return false;
    seen.add(session.id);
    return true;
  });
}

export function recentDatasetSuggestions(sessions: SessionListItem[]): SessionListItem[] {
  return uniqueDatasetSessions(sessions).slice(0, 5);
}

export function filterDatasetPickerResults(
  sessions: SessionListItem[],
  query: string,
): SessionListItem[] {
  const normalized = query.trim().toLowerCase();
  if (!normalized) return sessions;
  return sessions.filter((session) => [
    session.id,
    session.name,
    session.source_type ?? "",
  ].some((value) => value.toLowerCase().includes(normalized)));
}

export function removeDatasetSuggestion(
  sessions: SessionListItem[],
  sessionId: string,
): SessionListItem[] {
  return sessions.filter((session) => session.id !== sessionId);
}

export function isNewDatasetSelection(
  currentSessionId: string | null,
  nextSessionId: string,
): boolean {
  return Boolean(nextSessionId && nextSessionId !== currentSessionId);
}
