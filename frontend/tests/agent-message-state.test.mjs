import assert from "node:assert/strict";
import test from "node:test";

import { visibleAgentMessages } from "../src/features/agent-workspace/agent-message-state.ts";

test("conversation visibility excludes system and orchestration records", () => {
  const messages = [
    { id: "system", role: "system", content: "internal", created_at: "2026-01-01T00:00:00Z" },
    { id: "tool", role: "tool", content: '{"secret":"hidden"}', created_at: "2026-01-01T00:00:01Z" },
    { id: "user", role: "user", content: "Analyze this", created_at: "2026-01-01T00:00:02Z" },
    { id: "assistant", role: "assistant", content: "The analysis is ready.", created_at: "2026-01-01T00:00:03Z" },
  ];

  assert.deepEqual(visibleAgentMessages(messages).map((message) => message.id), ["user", "assistant"]);
});
