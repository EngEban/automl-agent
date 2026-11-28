import type { AgentMessageRead } from "@/types/api";

/** Keep user-facing conversation content separate from persisted orchestration records. */
export function visibleAgentMessages(messages: AgentMessageRead[]): AgentMessageRead[] {
  return messages.filter((message) => message.role === "user" || message.role === "assistant");
}
