import type { AnalysisOptions, ChatAcceptedResponse, StandardRunRequest } from "@/types/api";

export const STANDARD_RUN_ENDPOINT = "/runs/standard";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function standardRunErrorMessage(detail: unknown): string | null {
  if (typeof detail === "string" && detail.trim()) return detail.trim().slice(0, 500);
  if (isRecord(detail) && typeof detail.message === "string" && detail.message.trim()) {
    return detail.message.trim().slice(0, 500);
  }
  if (!Array.isArray(detail)) return null;
  const messages = detail.flatMap((item) =>
    isRecord(item) && typeof item.msg === "string" && item.msg.trim()
      ? [item.msg.trim()]
      : [],
  );
  return messages.length > 0
    ? `Review the execution settings: ${messages.join(" ")}`.slice(0, 500)
    : null;
}

export async function submitStandardAutoML(
  sessionId: string,
  options: AnalysisOptions,
  submit: (request: StandardRunRequest) => Promise<ChatAcceptedResponse>,
  track: (runId: string, sessionId: string) => void,
): Promise<ChatAcceptedResponse> {
  const accepted = await submit({ session_id: sessionId, options });
  track(accepted.run_id, sessionId);
  return accepted;
}
