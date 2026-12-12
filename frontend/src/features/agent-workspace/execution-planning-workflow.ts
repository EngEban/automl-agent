import type {
  ChatAcceptedResponse,
  ExecutionConfiguration,
  ExecutionPlanRequest,
  ExecutionPlanResponse,
  StandardRunRequest,
} from "@/types/api";

export const EXECUTION_PLAN_ENDPOINT = "/runs/standard/plan";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function executionPlanErrorMessage(detail: unknown): string | null {
  if (typeof detail === "string" && detail.trim()) return detail.trim().slice(0, 500);
  if (!isRecord(detail) || typeof detail.message !== "string" || !detail.message.trim()) return null;
  const candidates = Array.isArray(detail.target_candidates)
    ? detail.target_candidates.filter((item): item is string => typeof item === "string")
    : [];
  const targetHint = candidates.length > 0
    ? ` Available target columns: ${candidates.join(", ")}.`
    : "";
  return `${detail.message.trim()}${targetHint}`.slice(0, 500);
}

export async function requestAIExecutionPlan(
  sessionId: string,
  request: string,
  submit: (payload: ExecutionPlanRequest) => Promise<ExecutionPlanResponse>,
): Promise<ExecutionPlanResponse> {
  return submit({ session_id: sessionId, request });
}

export async function approveAIExecutionPlan(
  sessionId: string,
  plan: ExecutionPlanResponse,
  submit: (payload: StandardRunRequest) => Promise<ChatAcceptedResponse>,
  track: (runId: string, sessionId: string) => void,
): Promise<ChatAcceptedResponse> {
  const configuration: ExecutionConfiguration = plan.validated_configuration;
  if (configuration.session_id !== sessionId || !plan.approval_token) {
    throw new Error("The approved plan does not match the selected dataset.");
  }
  const accepted = await submit({
    session_id: sessionId,
    execution_configuration: configuration,
    planning_approval_token: plan.approval_token,
  });
  track(accepted.run_id, sessionId);
  return accepted;
}
