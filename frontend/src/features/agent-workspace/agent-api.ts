import { apiRequest } from "@/lib/api/client";
import { payloadFingerprint, withIntentKey } from "@/lib/idempotency";
import { assertArray, assertFields } from "@/lib/api/response-validation";

// FE-M3: a chat/run acceptance without a run id is contract drift.
const validateAccepted = (value: unknown) => assertFields(value, {
  run_id: "nonempty-string", status: "nonempty-string",
});
import { EXECUTION_PLAN_ENDPOINT } from "@/features/agent-workspace/execution-planning-workflow";
import { STANDARD_RUN_ENDPOINT } from "@/features/agent-workspace/standard-run-workflow";
import type {
  AgentMessageRead,
  AnalysisRunStatus,
  ChatAcceptedResponse,
  ChatRequest,
  ExecutionPlanRequest,
  ExecutionPlanResponse,
  RunCancellationResponse,
  RunEventHistoryPage,
  SessionDetails,
  SessionListItem,
  StandardRunRequest,
  TargetlessRunRequest,
} from "@/types/api";

export function listAgentSessions(
  token: string,
  limit = 50,
  offset = 0,
  signal?: AbortSignal,
  archivedOnly = false,
  search?: string,
): Promise<SessionListItem[]> {
  const query = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (archivedOnly) query.set("archived_only", "true");
  if (search?.trim()) query.set("search", search.trim().slice(0, 100));
  return apiRequest<SessionListItem[]>(`/sessions?${query.toString()}`, {
    token, signal, validateResponse: (value) => assertArray(value),
  });
}

export function getAgentSession(token: string, sessionId: string, signal?: AbortSignal): Promise<SessionDetails> {
  return apiRequest<SessionDetails>(`/sessions/${encodeURIComponent(sessionId)}`, {
    token, signal,
    validateResponse: (value) => assertFields(value, {
      id: "nonempty-string", dataset_meta: "object", updated_at: "string",
    }),
  });
}

export function listAgentMessages(
  token: string,
  sessionId: string,
  beforeMessageId?: string,
): Promise<AgentMessageRead[]> {
  // CR4-04: the backend returns the newest 200 messages; `before`
  // pages backwards for older history.
  const query = new URLSearchParams({ limit: "200" });
  if (beforeMessageId) query.set("before", beforeMessageId);
  return apiRequest<AgentMessageRead[]>(
    `/chat/${encodeURIComponent(sessionId)}/messages?${query.toString()}`,
    { token, validateResponse: (value) => assertArray(value) },
  );
}

export function replyToRunInput(
  token: string,
  runId: string,
  message: string,
): Promise<ChatAcceptedResponse> {
  // CR2-03: answer a run waiting in awaiting_input and resume it.
  return apiRequest<ChatAcceptedResponse, { message: string }>(
    `/runs/${encodeURIComponent(runId)}/input`,
    { method: "POST", token, body: { message }, validateResponse: validateAccepted },
  );
}

export function sendAgentMessage(
  token: string,
  sessionId: string,
  request: ChatRequest,
): Promise<ChatAcceptedResponse> {
  return withIntentKey("agent-message", payloadFingerprint({ sessionId, request }), (key) =>
    apiRequest<ChatAcceptedResponse, ChatRequest>(`/chat/${encodeURIComponent(sessionId)}`, {
      method: "POST",
      token,
      body: request,
      timeoutMs: 60_000,
      headers: { "Idempotency-Key": key },
      validateResponse: validateAccepted,
    }));
}

export function startStandardRun(
  token: string,
  request: StandardRunRequest,
): Promise<ChatAcceptedResponse> {
  return withIntentKey("standard-run", payloadFingerprint(request), (key) =>
    apiRequest<ChatAcceptedResponse, StandardRunRequest>(STANDARD_RUN_ENDPOINT, {
      method: "POST",
      token,
      body: request,
      timeoutMs: 60_000,
      headers: { "Idempotency-Key": key },
      validateResponse: validateAccepted,
    }));
}

export function startTargetlessRun(
  token: string,
  request: TargetlessRunRequest,
): Promise<ChatAcceptedResponse> {
  return withIntentKey("targetless-run", payloadFingerprint(request), (key) =>
    apiRequest<ChatAcceptedResponse, TargetlessRunRequest>("/runs/targetless", {
      method: "POST",
      token,
      body: request,
      timeoutMs: 60_000,
      headers: { "Idempotency-Key": key },
      validateResponse: validateAccepted,
    }));
}

export function requestStandardExecutionPlan(
  token: string,
  request: ExecutionPlanRequest,
): Promise<ExecutionPlanResponse> {
  return apiRequest<ExecutionPlanResponse, ExecutionPlanRequest>(EXECUTION_PLAN_ENDPOINT, {
    method: "POST",
    token,
    body: request,
    // Planning waits on the LLM provider (backend timeout 300s); the
    // default 15s client timeout would abandon every slow plan while
    // the server keeps working and billing.
    timeoutMs: 330_000,
    validateResponse: (value) => assertFields(value, {
      summary: "string", plan_id: "nonempty-string",
      approval_token: "nonempty-string", suggested_options: "object",
      setting_explanations: "array",
    }),
  });
}

export function getAgentRun(token: string, runId: string, signal?: AbortSignal): Promise<AnalysisRunStatus> {
  return apiRequest<AnalysisRunStatus>(`/runs/${encodeURIComponent(runId)}`, {
    token, signal,
    validateResponse: (value) => assertFields(value, {
      id: "nonempty-string", session_id: "nonempty-string",
      status: "nonempty-string", progress_percent: "number",
    }),
  });
}

export function getAgentRunEventPage(
  token: string,
  runId: string,
  cursor?: string,
  signal?: AbortSignal,
): Promise<RunEventHistoryPage> {
  const query = new URLSearchParams({ limit: "200" });
  if (cursor) query.set("cursor", cursor);
  return apiRequest<RunEventHistoryPage>(
    `/runs/${encodeURIComponent(runId)}/events/history?${query.toString()}`,
    {
      token, signal,
      validateResponse: (value) => assertFields(value, {
        items: "array", has_more: "boolean",
      }),
    },
  );
}

export function cancelAgentRun(token: string, runId: string): Promise<RunCancellationResponse> {
  return apiRequest<RunCancellationResponse>(`/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    token,
    validateResponse: (value) => assertFields(value, {
      run_id: "nonempty-string", status: "nonempty-string",
      event_sequence: "number", cancellation_requested: "boolean",
    }),
  });
}
