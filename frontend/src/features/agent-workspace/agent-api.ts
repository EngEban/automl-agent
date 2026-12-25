import { apiRequest } from "@/lib/api/client";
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
): Promise<SessionListItem[]> {
  const query = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (archivedOnly) query.set("archived_only", "true");
  return apiRequest<SessionListItem[]>(`/sessions?${query.toString()}`, { token, signal });
}

export function getAgentSession(token: string, sessionId: string, signal?: AbortSignal): Promise<SessionDetails> {
  return apiRequest<SessionDetails>(`/sessions/${encodeURIComponent(sessionId)}`, { token, signal });
}

export function listAgentMessages(token: string, sessionId: string): Promise<AgentMessageRead[]> {
  return apiRequest<AgentMessageRead[]>(
    `/chat/${encodeURIComponent(sessionId)}/messages?limit=200`,
    { token },
  );
}

export function sendAgentMessage(
  token: string,
  sessionId: string,
  request: ChatRequest,
): Promise<ChatAcceptedResponse> {
  return apiRequest<ChatAcceptedResponse, ChatRequest>(`/chat/${encodeURIComponent(sessionId)}`, {
    method: "POST",
    token,
    body: request,
    headers: { "Idempotency-Key": globalThis.crypto.randomUUID() },
  });
}

export function startStandardRun(
  token: string,
  request: StandardRunRequest,
): Promise<ChatAcceptedResponse> {
  return apiRequest<ChatAcceptedResponse, StandardRunRequest>(STANDARD_RUN_ENDPOINT, {
    method: "POST",
    token,
    body: request,
    headers: { "Idempotency-Key": globalThis.crypto.randomUUID() },
  });
}

export function startTargetlessRun(
  token: string,
  request: TargetlessRunRequest,
): Promise<ChatAcceptedResponse> {
  return apiRequest<ChatAcceptedResponse, TargetlessRunRequest>("/runs/targetless", {
    method: "POST",
    token,
    body: request,
    headers: { "Idempotency-Key": globalThis.crypto.randomUUID() },
  });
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
  });
}

export function getAgentRun(token: string, runId: string, signal?: AbortSignal): Promise<AnalysisRunStatus> {
  return apiRequest<AnalysisRunStatus>(`/runs/${encodeURIComponent(runId)}`, { token, signal });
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
    { token, signal },
  );
}

export function cancelAgentRun(token: string, runId: string): Promise<RunCancellationResponse> {
  return apiRequest<RunCancellationResponse>(`/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    token,
  });
}
