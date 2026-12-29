"use client";

import { memo } from "react";
import { Bot, UserRound } from "lucide-react";
import type { AgentMessageRead } from "@/types/api";
import { visibleAgentMessages } from "./agent-message-state";
import { currentLocale, formatDate } from "../i18n/locale.ts";

function timestampLabel(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? ""
    : formatDate(currentLocale(), date, { hour: "numeric", minute: "2-digit" });
}

const AgentMessageItem = memo(function AgentMessageItem({ message }: { message: AgentMessageRead }) {
  const isUser = message.role === "user";
  return (
    <article className={`agent-message agent-message-${isUser ? "user" : "assistant"}`}>
      <span className="agent-message-avatar" aria-hidden="true">
        {isUser ? <UserRound size={16} /> : <Bot size={16} />}
      </span>
      <div className="agent-message-body">
        <div className="agent-message-heading">
          <strong>{isUser ? "You" : "Agent"}</strong>
          {timestampLabel(message.created_at) && <time dateTime={message.created_at}>{timestampLabel(message.created_at)}</time>}
        </div>
        {message.content && <p className="agent-message-content">{message.content}</p>}
        {!message.content && !isUser && <p className="agent-message-content">The Agent returned an empty message.</p>}
      </div>
    </article>
  );
});

// CR4-16: typing in the composer re-renders the page; the message
// list (and each message) only re-renders when messages change.
export const AgentMessageList = memo(function AgentMessageList({ messages }: { messages: AgentMessageRead[] }) {
  return (
    <div className="agent-message-list" aria-live="polite">
      {visibleAgentMessages(messages).map((message) => (
        <AgentMessageItem key={message.id} message={message} />
      ))}
    </div>
  );
});
