"use client";

import { memo, useEffect, useRef, useState } from "react";
import { Bot, UserRound } from "lucide-react";
import type { AgentMessageRead } from "@/types/api";
import { latestAgentAnnouncement, visibleAgentMessages } from "./agent-message-state";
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
        {/* FRESH-F9 (skipped, wide): agent content renders as plain
            text; a markdown renderer needs a sanitizer decision,
            link/code/table styling, and XSS tests before it can
            replace this. Tracked as follow-up, not half-done here. */}
        {message.content && <p className="agent-message-content">{message.content}</p>}
        {!message.content && !isUser && <p className="agent-message-content">The Agent returned an empty message.</p>}
      </div>
    </article>
  );
});

// CR4-16: typing in the composer re-renders the page; the message
// list (and each message) only re-renders when messages change.
// FE-20: the list is a log; announcements go through a separate
// polite status region carrying only the newest message, instead of
// aria-live on the whole list re-announcing history on every update.
export const AgentMessageList = memo(function AgentMessageList({ messages }: { messages: AgentMessageRead[] }) {
  const visible = visibleAgentMessages(messages);
  const latestId = visible[visible.length - 1]?.id ?? null;
  const announcedId = useRef<string | null | undefined>(undefined);
  const [announcement, setAnnouncement] = useState("");
  useEffect(() => {
    if (announcedId.current === undefined) {
      // First non-empty render is the baseline: history loading in
      // after an empty first render must not announce its newest
      // message as if it just arrived.
      if (latestId !== null) announcedId.current = latestId;
      return;
    }
    const next = latestAgentAnnouncement(messages, announcedId.current);
    if (next) {
      announcedId.current = next.id;
      setAnnouncement(next.text);
    }
  }, [messages, latestId]);
  return (
    <>
      <div className="agent-message-list" role="log" aria-label="Agent conversation" aria-live="off">
        {visible.map((message) => (
          <AgentMessageItem key={message.id} message={message} />
        ))}
      </div>
      <span className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {announcement}
      </span>
    </>
  );
});
