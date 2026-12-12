import type { AnalysisRunStatus, RunEventRead } from "../../types/api";

export const TERMINAL_RUN_STATUSES = new Set(["succeeded", "partially_completed", "failed", "cancelled"]);
export const ACTIVE_RUN_STATUSES = new Set([
  "queued", "running", "cancelling", "awaiting_input", "awaiting_approval",
]);
export const CANCELLABLE_RUN_STATUSES = new Set([
  "queued", "running", "awaiting_input", "awaiting_approval",
]);

export function isCancellableRunStatus(status: string): boolean {
  return CANCELLABLE_RUN_STATUSES.has(status);
}

export type RunStatusTone = "success" | "warning" | "error" | "info" | "neutral";

export interface RunStatusPresentation {
  label: string;
  tone: RunStatusTone;
  description: string;
}

export type RunStageState = "pending" | "active" | "completed" | "failed" | "cancelled";

export interface ObservedRunStage {
  key: string;
  state: RunStageState;
  eventCount: number;
  latestSequence: number;
  progressPercent: number | null;
}

export function runDurationMilliseconds(
  startedAt: string | null | undefined,
  finishedAt: string | null | undefined,
  nowMs?: number,
): number | null {
  if (!startedAt) return null;
  const start = new Date(startedAt).getTime();
  const end = finishedAt ? new Date(finishedAt).getTime() : nowMs;
  if (!Number.isFinite(start) || end === undefined || !Number.isFinite(end) || end < start) return null;
  return end - start;
}

export function formatRunDuration(durationMs: number | null): string {
  if (durationMs === null || !Number.isFinite(durationMs) || durationMs < 0) return "Unavailable";
  const totalSeconds = Math.floor(durationMs / 1_000);
  if (totalSeconds === 0) return "Less than 1 second";
  const hours = Math.floor(totalSeconds / 3_600);
  const minutes = Math.floor((totalSeconds % 3_600) / 60);
  const seconds = totalSeconds % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${seconds}s`;
  return `${seconds}s`;
}

/** Derive only stages explicitly present in persisted run events. */
export function observedRunStages(run: AnalysisRunStatus | null, events: RunEventRead[]): ObservedRunStage[] {
  const stageKeys = [...new Set(events.map((event) => event.step).filter((step): step is string => Boolean(step)))];
  return stageKeys.map((key) => {
    const stageEvents = events.filter((event) => event.step === key);
    const latest = stageEvents.at(-1);
    const failed = stageEvents.some((event) => event.event_type.includes("failed") || event.payload.success === false);
    const cancelled = stageEvents.some((event) => event.event_type.includes("cancelled") || event.event_type === "run.cancellation_requested");
    const completed = stageEvents.some((event) => event.event_type.endsWith(".completed") || event.event_type.includes("succeeded"));
    const active = !failed && !cancelled && !completed && (
      run?.current_step === key
      || (!run?.current_step && (latest?.event_type.endsWith(".started") === true || latest?.event_type.endsWith(".progress") === true))
    );
    const progressPercent = latest && Number.isFinite(latest.progress_percent) && latest.progress_percent >= 0 && latest.progress_percent <= 100
      ? latest.progress_percent
      : null;
    return {
      key,
      state: failed ? "failed" : cancelled ? "cancelled" : completed ? "completed" : active ? "active" : "pending",
      eventCount: stageEvents.length,
      latestSequence: latest?.sequence ?? 0,
      progressPercent,
    };
  });
}

export function isRunEvent(value: unknown, runId: string): value is RunEventRead {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const item = value as Record<string, unknown>;
  return typeof item.id === "string"
    && item.run_id === runId
    && typeof item.sequence === "number"
    && Number.isInteger(item.sequence)
    && item.sequence > 0
    && typeof item.event_type === "string"
    && (typeof item.step === "string" || item.step === null)
    && typeof item.progress_percent === "number"
    && typeof item.payload === "object"
    && item.payload !== null
    && !Array.isArray(item.payload)
    && typeof item.created_at === "string"
    && (typeof item.message === "string" || item.message === null);
}

export function statusFromRunEvent(eventType: string): string | null {
  switch (eventType) {
    case "run.created":
    case "run.queued": return "queued";
    case "run.started": return "running";
    case "run.awaiting_input": return "awaiting_input";
    case "run.awaiting_approval": return "awaiting_approval";
    case "run.cancellation_requested": return "cancelling";
    case "run.succeeded": return "succeeded";
    case "run.partially_completed": return "partially_completed";
    case "run.failed": return "failed";
    case "run.cancelled": return "cancelled";
    default: return null;
  }
}

export function shouldFetchRunResponseSnapshot(eventType: string, hasUserResponse: boolean): boolean {
  const status = statusFromRunEvent(eventType);
  return status !== null && shouldFetchRunResponseForStatus(status, hasUserResponse);
}

export function shouldFetchRunResponseForStatus(status: string, hasUserResponse: boolean): boolean {
  return !hasUserResponse && (
    isTerminalRunStatus(status)
    || status === "awaiting_input"
    || status === "awaiting_approval"
  );
}

export function isTerminalRunStatus(status: string): boolean {
  return TERMINAL_RUN_STATUSES.has(status);
}

export function runStatusPresentation(status: string): RunStatusPresentation {
  switch (status) {
    case "queued": return { label: "Queued", tone: "info", description: "The run is waiting for a worker." };
    case "running": return { label: "Running", tone: "info", description: "The run is processing the requested work." };
    case "cancelling": return { label: "Cancellation requested", tone: "warning", description: "The backend will stop at a safe execution checkpoint." };
    case "succeeded": return { label: "Completed", tone: "success", description: "The run completed successfully." };
    case "partially_completed": return { label: "Partial success", tone: "warning", description: "Some requested work completed. Review the Agent response and activity below." };
    case "failed": return { label: "Failed", tone: "error", description: "The backend reported that this run failed." };
    case "cancelled": return { label: "Cancelled", tone: "neutral", description: "The backend confirmed that this run was cancelled." };
    case "awaiting_input": return { label: "Needs input", tone: "warning", description: "The Agent is waiting for additional input." };
    case "awaiting_approval": return { label: "Awaiting approval", tone: "warning", description: "This run is waiting for plan approval." };
    default: return { label: status.replaceAll("_", " "), tone: "neutral", description: "The backend returned this run status." };
  }
}

export function mergeRunEvents(
  existing: RunEventRead[],
  incoming: RunEventRead[],
  runId: string,
): RunEventRead[] {
  const byId = new Map<string, RunEventRead>();
  const bySequence = new Map<number, string>();
  for (const event of existing) {
    if (!isRunEvent(event, runId)) continue;
    const owner = bySequence.get(event.sequence);
    if (owner && owner !== event.id) continue;
    byId.set(event.id, event);
    bySequence.set(event.sequence, event.id);
  }
  for (const event of incoming) {
    if (!isRunEvent(event, runId) || byId.has(event.id)) continue;
    const sequenceOwner = bySequence.get(event.sequence);
    if (sequenceOwner && sequenceOwner !== event.id) continue;
    byId.set(event.id, event);
    bySequence.set(event.sequence, event.id);
  }
  return [...byId.values()].sort((left, right) => left.sequence - right.sequence);
}

export function shouldAcceptRunSnapshot(
  current: AnalysisRunStatus | null,
  incoming: AnalysisRunStatus,
  latestObservedSequence = 0,
): boolean {
  return incoming.event_sequence >= Math.max(
    current?.event_sequence ?? 0,
    latestObservedSequence,
  );
}

export function applyRunEventToSnapshot(
  current: AnalysisRunStatus,
  event: RunEventRead,
): AnalysisRunStatus {
  if (!isRunEvent(event, current.id) || event.sequence <= current.event_sequence) return current;
  return {
    ...current,
    status: statusFromRunEvent(event.event_type) ?? current.status,
    event_sequence: event.sequence,
    current_step: event.step,
    progress_percent: Math.max(current.progress_percent, event.progress_percent),
    message: event.message,
  };
}
