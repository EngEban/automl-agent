// Local OpenAI-compatible provider stub for the Windows UI E2E
// (Batch 05b, Pipeline Agent execution).
//
// Why this is safe and needs no app change: the packaged desktop
// profile already supports user-configured local providers
// (Ollama / vLLM / LM Studio, endpoint_mode
// "local_openai_compatible", credential optional, loopback
// endpoint required, and loopback is refused in remote/hosted
// posture by provider_endpoint_security). The E2E therefore
// configures a real Ollama profile in the real UI pointed at
// this stub on 127.0.0.1 — exactly what a user with a local
// Ollama would do. Nothing is shipped in the app, no backdoor
// or test mode exists in production code, and no real key or
// external network is involved. The stub is started in-process
// by windows-ui-e2e.mjs on an ephemeral loopback port.
//
// The stub answers, deterministically:
//  - provider connection probes (chat / tool / JSON-schema),
//  - one Pipeline Agent turn: inspect_dataset, then
//    rerun_pipeline, then a final summary (the plan the backend
//    builds for "Run a complete analysis of my dataset..."),
//  - HTTP 500 in "error" mode, for the failure-path assertion.
// Phase is derived from the tool calls already present after the
// last user message, so backend retries stay idempotent.

import { createServer } from "node:http";

function completion({ content = "", toolCalls = null, model }) {
  return {
    id: "chatcmpl-e2e-stub",
    object: "chat.completion",
    created: 0,
    model: model ?? "qwen3:e2e-stub",
    choices: [
      {
        index: 0,
        finish_reason: toolCalls ? "tool_calls" : "stop",
        message: {
          role: "assistant",
          content,
          ...(toolCalls ? { tool_calls: toolCalls } : {}),
        },
      },
    ],
    usage: { prompt_tokens: 32, completion_tokens: 16, total_tokens: 48 },
  };
}

function toolCall(id, name, args) {
  return {
    id,
    type: "function",
    function: { name, arguments: JSON.stringify(args) },
  };
}

function messageText(message) {
  return typeof message?.content === "string" ? message.content : "";
}

/**
 * Pure request -> { status, body } decision, unit-tested without
 * a server. `mode` is "ok" | "error".
 */
export function stubResponse(payload, mode = "ok") {
  if (mode === "error") {
    return {
      status: 500,
      body: { error: { message: "E2E stub forced failure", type: "server_error" } },
      kind: "forced-error",
    };
  }
  const model = payload?.model;
  const messages = Array.isArray(payload?.messages) ? payload.messages : [];
  const tools = Array.isArray(payload?.tools) ? payload.tools : [];
  const toolNames = tools.map((tool) => tool?.function?.name).filter(Boolean);

  // Capability probes (provider_validation.py).
  if (toolNames.includes("provider_capability_probe")) {
    return {
      status: 200,
      kind: "probe-tools",
      body: completion({
        model,
        toolCalls: [toolCall("call_probe", "provider_capability_probe", { probe: "ok" })],
      }),
    };
  }
  if (payload?.response_format?.type === "json_schema") {
    return {
      status: 200,
      kind: "probe-json",
      body: completion({ model, content: JSON.stringify({ ok: true }) }),
    };
  }
  if (messages.some((m) => messageText(m).includes("Connection check."))) {
    return { status: 200, kind: "probe-chat", body: completion({ model, content: "OK" }) };
  }

  // Pipeline Agent turn. Only tool calls after the last user
  // message belong to this turn; earlier history must not make
  // the stub skip the work.
  let lastUser = -1;
  messages.forEach((message, index) => {
    if (message?.role === "user") lastUser = index;
  });
  const calledThisTurn = new Set();
  for (const message of messages.slice(lastUser + 1)) {
    for (const call of message?.tool_calls ?? []) {
      if (call?.function?.name) calledThisTurn.add(call.function.name);
    }
  }

  if (toolNames.includes("rerun_pipeline") && calledThisTurn.has("rerun_pipeline")) {
    return {
      status: 200,
      kind: "agent-final",
      body: completion({
        model,
        content:
          "The complete analysis finished through the local stub provider. " +
          "Confirmed tool results are recorded with this run.",
      }),
    };
  }
  if (toolNames.includes("rerun_pipeline") && calledThisTurn.has("inspect_dataset")) {
    return {
      status: 200,
      kind: "agent-rerun",
      body: completion({
        model,
        toolCalls: [
          toolCall("call_rerun", "rerun_pipeline", {
            target_column: "species",
            task_type: "classification",
          }),
        ],
      }),
    };
  }
  if (toolNames.includes("inspect_dataset")) {
    return {
      status: 200,
      kind: "agent-inspect",
      body: completion({
        model,
        toolCalls: [toolCall("call_inspect", "inspect_dataset", {})],
      }),
    };
  }
  // Any other completion (chat/planning shapes we do not drive):
  // a plain, honest text answer, never a fabricated tool call.
  return {
    status: 200,
    kind: "chat",
    body: completion({ model, content: "Local stub provider response." }),
  };
}

/**
 * Start the stub on an ephemeral loopback port. Returns
 * { baseUrl, requests, setMode, close } where `requests` records
 * { kind, path } for evidence assertions (never payloads: they
 * contain dataset column names, which stay out of CI evidence).
 */
export async function startProviderStub() {
  let mode = "ok";
  const requests = [];
  const server = createServer((req, res) => {
    const chunks = [];
    req.on("data", (chunk) => chunks.push(chunk));
    req.on("end", () => {
      let payload = {};
      try {
        payload = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
      } catch {
        payload = {};
      }
      const { status, body, kind } = stubResponse(payload, mode);
      requests.push({ kind, path: req.url, method: req.method });
      const text = JSON.stringify(body);
      res.writeHead(status, {
        "content-type": "application/json",
        "content-length": Buffer.byteLength(text),
      });
      res.end(text);
    });
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const { port } = server.address();
  return {
    // /v1 suffix: backend appends /chat/completions.
    baseUrl: `http://127.0.0.1:${port}/v1`,
    requests,
    setMode(next) {
      mode = next;
    },
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}
