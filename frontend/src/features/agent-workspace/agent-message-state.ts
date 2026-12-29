import type { AgentMessageRead } from "@/types/api";

/** Keep user-facing conversation content separate from persisted orchestration records. */
export function visibleAgentMessages(messages: AgentMessageRead[]): AgentMessageRead[] {
  return messages.filter((message) => message.role === "user" || message.role === "assistant");
}

/**
 * FE-20: text for the polite live region — only the newest visible
 * message, and only when it is newer than ``previousId`` (the last
 * message already announced or present on first render).  Returns
 * null when there is nothing new to announce, so history loads and
 * re-renders never re-announce the whole conversation.
 */
export function latestAgentAnnouncement(
  messages: AgentMessageRead[],
  previousId: string | null | undefined,
): { id: string; text: string } | null {
  const visible = visibleAgentMessages(messages);
  const latest = visible[visible.length - 1];
  if (!latest || previousId === undefined || latest.id === previousId) {
    return null;
  }
  const content = (latest.content ?? "").trim();
  const speaker = latest.role === "user" ? "You" : "Agent";
  const body = content.length > 500 ? `${content.slice(0, 500)}…` : content;
  return { id: latest.id, text: body ? `${speaker}: ${body}` : `${speaker} sent a message.` };
}

export const AGENT_MESSAGE_PAGE_SIZE = 200;

/**
 * CR4-04: merge a fetched window (latest page or an older page) into
 * the loaded history without duplicates, keeping chronological
 * order. Refreshing the latest page must not drop older pages the
 * user already loaded.
 */
export function mergeAgentMessages(
  current: AgentMessageRead[],
  incoming: AgentMessageRead[],
): AgentMessageRead[] {
  const byId = new Map<string, AgentMessageRead>();
  for (const message of current) byId.set(message.id, message);
  for (const message of incoming) byId.set(message.id, message);
  return [...byId.values()].sort((a, b) => (
    a.created_at === b.created_at
      ? a.id.localeCompare(b.id)
      : a.created_at.localeCompare(b.created_at)
  ));
}

/** A full page means older messages may exist behind the cursor. */
export function hasOlderAgentMessages(page: AgentMessageRead[]): boolean {
  return page.length >= AGENT_MESSAGE_PAGE_SIZE;
}
