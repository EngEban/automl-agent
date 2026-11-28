export type HistoryFailureState = "ready" | "error";

export interface HistoryFailureOutcome {
  state: HistoryFailureState;
  message: string;
}

export function messageHistoryFailure(
  error: unknown,
  isCancelled: (error: unknown) => boolean,
  formatError: (error: unknown) => string,
): HistoryFailureOutcome {
  if (isCancelled(error)) return { state: "ready", message: "" };
  return { state: "error", message: formatError(error) };
}

export function selectionAfterCancelledDetailRequest(
  currentSessionId: string | null,
  cancelledSessionId: string,
): string | null {
  return currentSessionId === cancelledSessionId ? null : currentSessionId;
}

export function isDatasetDetailLoading(
  selectedSessionId: string | null,
  detailState: { sessionId: string; session?: unknown; error?: string } | null,
): boolean {
  const matchingDetail = detailState?.sessionId === selectedSessionId ? detailState : null;
  return Boolean(selectedSessionId && !matchingDetail?.session && !matchingDetail?.error);
}
