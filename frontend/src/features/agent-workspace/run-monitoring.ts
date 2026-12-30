import {
  getApiBaseUrl,
  refreshApiSession,
  resolveCurrentAccessToken,
} from "@/lib/api/client";
import { authTokenIdentityMismatch } from "@/features/auth/auth-session-state";
export {
  ACTIVE_RUN_STATUSES,
  CANCELLABLE_RUN_STATUSES,
  TERMINAL_RUN_STATUSES,
  applyRunEventToSnapshot,
  isRunEvent,
  isTerminalRunStatus,
  isCancellableRunStatus,
  mergeRunEvents,
  observedRunStages,
  formatRunDuration,
  runDurationMilliseconds,
  shouldFetchRunResponseSnapshot,
  runStatusPresentation,
  shouldAcceptRunSnapshot,
  statusFromRunEvent,
} from "./run-state";
export type { ObservedRunStage, RunStageState, RunStatusPresentation, RunStatusTone } from "./run-state";

export interface SseFrame {
  id: string;
  event: string;
  data: string;
}

export class RunEventStreamError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "RunEventStreamError";
    this.status = status;
  }
}

const MAX_SSE_BUFFER_CHARS = 128 * 1024;
const RUN_STORAGE_EVENT = "automl-agent:run-storage-change";

export function runStorageKey(ownerId: string, sessionId: string): string {
  return `automl-agent:last-run:${ownerId}:${sessionId}`;
}

export function readStoredRunId(ownerId: string, sessionId: string): string | null {
  try {
    const runId = window.sessionStorage.getItem(runStorageKey(ownerId, sessionId));
    return runId && /^[0-9a-f-]{36}$/i.test(runId) ? runId : null;
  } catch {
    return null;
  }
}

export function subscribeStoredRunId(ownerId: string, sessionId: string, onChange: () => void): () => void {
  const key = runStorageKey(ownerId, sessionId);
  const onStorage = (event: StorageEvent) => {
    if (event.key === key || event.key === null) onChange();
  };
  const onRunStorage = (event: Event) => {
    const detail = (event as CustomEvent<{ key?: unknown }>).detail;
    if (detail?.key === key) onChange();
  };

  window.addEventListener("storage", onStorage);
  window.addEventListener(RUN_STORAGE_EVENT, onRunStorage);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(RUN_STORAGE_EVENT, onRunStorage);
  };
}

function notifyRunStorageChange(key: string): void {
  window.dispatchEvent(new CustomEvent(RUN_STORAGE_EVENT, { detail: { key } }));
}

export function saveStoredRunId(ownerId: string, sessionId: string, runId: string): boolean {
  try {
    const key = runStorageKey(ownerId, sessionId);
    window.sessionStorage.setItem(key, runId);
    notifyRunStorageChange(key);
    return true;
  } catch {
    return false;
  }
}

export function removeStoredRunId(ownerId: string, sessionId: string): void {
  try {
    const key = runStorageKey(ownerId, sessionId);
    window.sessionStorage.removeItem(key);
    notifyRunStorageChange(key);
  } catch {
    // Storage can be disabled by browser policy; monitoring remains available for this page view.
  }
}

const STREAM_OPEN_TIMEOUT_MS = 15_000;

async function fetchEventStream(
  token: string,
  runId: string,
  lastEventId: string | null,
  signal: AbortSignal,
): Promise<Response> {
  // CR4-07: opening the stream is time-bounded; a hung connect must
  // surface as a reconnectable error, not "connecting" forever. The
  // timeout covers only the open (response headers), not the stream.
  const controller = new AbortController();
  const forwardAbort = () => controller.abort(signal.reason);
  if (signal.aborted) forwardAbort();
  else signal.addEventListener("abort", forwardAbort, { once: true });
  const timer = setTimeout(() => controller.abort(), STREAM_OPEN_TIMEOUT_MS);
  try {
    return await fetch(`${getApiBaseUrl()}/runs/${encodeURIComponent(runId)}/events`, {
      method: "GET",
      headers: new Headers({
        Accept: "text/event-stream",
        Authorization: `Bearer ${token}`,
        ...(lastEventId ? { "Last-Event-ID": lastEventId } : {}),
      }),
      cache: "no-store",
      signal: controller.signal,
      credentials: "include",
    });
  } catch (error) {
    if (!signal.aborted && controller.signal.aborted) {
      throw new RunEventStreamError(
        "The run event stream could not be opened in time.",
      );
    }
    throw error;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", forwardAbort);
  }
}

function streamErrorForStatus(status: number): RunEventStreamError {
  return new RunEventStreamError(
    status === 401
      ? "Authentication is required to read run events."
      : status === 404
        ? "Run events are unavailable."
        : "The run event stream could not be opened.",
    status,
  );
}

export async function openRunEventStream(
  token: string,
  runId: string,
  lastEventId: string | null,
  signal: AbortSignal,
): Promise<Response> {
  let response = await fetchEventStream(
    resolveCurrentAccessToken(token), runId, lastEventId, signal,
  );
  if (response.status === 401) {
    await response.body?.cancel().catch(() => undefined);
    const refreshed = await refreshApiSession();
    if (
      refreshed.status === "authenticated"
      && authTokenIdentityMismatch(token, refreshed.access_token)
    ) {
      // FRESH-F1: the refresh cookie now belongs to another
      // account/session (cross-tab switch). Retrying would stream
      // (or probe) run events as that account; surface 401 so the
      // monitor stops and auth invalidation takes over.
      throw streamErrorForStatus(401);
    }
    if (refreshed.status === "authenticated") {
      response = await fetchEventStream(
        refreshed.access_token, runId, lastEventId, signal,
      );
    } else if (
      refreshed.status === "blocked" || refreshed.status === "unavailable"
    ) {
      // CR4-07: a CSRF/Origin block (403) or transport outage during
      // renewal is not a confirmed invalid session. Throw without a
      // 401 status so the monitor reconnects instead of logging out.
      throw new RunEventStreamError(
        "Session renewal is temporarily unavailable.",
        undefined,
      );
    } else {
      throw streamErrorForStatus(401);
    }
  }
  if (!response.ok) {
    const { status } = response;
    await response.body?.cancel().catch(() => undefined);
    throw streamErrorForStatus(status);
  }
  if (!response.body || !response.headers.get("content-type")?.toLowerCase().includes("text/event-stream")) {
    await response.body?.cancel().catch(() => undefined);
    throw new RunEventStreamError("The server did not return a run event stream.");
  }
  return response;
}

export async function consumeRunEventStream(
  response: Response,
  signal: AbortSignal,
  onFrame: (frame: SseFrame) => void | Promise<void>,
): Promise<void> {
  if (!response.body) throw new RunEventStreamError("The run event stream has no readable body.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let dataLines: string[] = [];
  let frameDataChars = 0;
  let eventId = "";
  let eventName = "";

  const resetFrame = () => {
    dataLines = [];
    frameDataChars = 0;
    eventId = "";
    eventName = "";
  };

  const dispatchFrame = async () => {
    if (dataLines.length > 0) {
      await onFrame({
        id: eventId,
        event: eventName || "message",
        data: dataLines.join("\n"),
      });
    }
    resetFrame();
  };

  const processLine = async (line: string) => {
    if (line.length > MAX_SSE_BUFFER_CHARS) throw new RunEventStreamError("A run event line exceeded the supported size.");
    if (line === "") {
      await dispatchFrame();
      return;
    }
    if (line.startsWith(":")) return;
    const separator = line.indexOf(":");
    const field = separator < 0 ? line : line.slice(0, separator);
    let value = separator < 0 ? "" : line.slice(separator + 1);
    if (value.startsWith(" ")) value = value.slice(1);

    if (field === "data") {
      frameDataChars += value.length;
      if (frameDataChars > MAX_SSE_BUFFER_CHARS) throw new RunEventStreamError("A run event frame exceeded the supported size.");
      dataLines.push(value);
    } else if (field === "event") eventName = value;
    else if (field === "id" && !value.includes("\0")) eventId = value;
  };

  const consumeCompleteLines = async (atEnd: boolean) => {
    while (buffer.length > 0) {
      let lineEnd = -1;
      let delimiterLength = 0;
      for (let index = 0; index < buffer.length; index += 1) {
        const character = buffer[index];
        if (character === "\n") {
          lineEnd = index;
          delimiterLength = 1;
          break;
        }
        if (character === "\r") {
          if (index === buffer.length - 1 && !atEnd) break;
          lineEnd = index;
          delimiterLength = buffer[index + 1] === "\n" ? 2 : 1;
          break;
        }
      }
      if (lineEnd < 0) {
        if (buffer.length > MAX_SSE_BUFFER_CHARS) throw new RunEventStreamError("A run event frame exceeded the supported size.");
        if (atEnd && buffer.length > 0) {
          const finalLine = buffer;
          buffer = "";
          await processLine(finalLine);
          if (signal.aborted) return;
          await dispatchFrame();
        }
        return;
      }
      const line = buffer.slice(0, lineEnd);
      buffer = buffer.slice(lineEnd + delimiterLength);
      await processLine(line);
      if (signal.aborted) return;
    }
  };

  try {
    while (!signal.aborted) {
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        await consumeCompleteLines(true);
        if (dataLines.length > 0) await dispatchFrame();
        return;
      }
      buffer += decoder.decode(value, { stream: true });
      await consumeCompleteLines(false);
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

