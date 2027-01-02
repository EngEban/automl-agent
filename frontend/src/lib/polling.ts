/**
 * CR4-06: self-scheduling poll loop.
 *
 * The next attempt is scheduled after every attempt settles —
 * success, unchanged progress, or transient error — instead of
 * depending on a React effect re-running because some dep changed.
 * Errors back off exponentially up to a cap and stop after a bounded
 * number of consecutive failures; `run` returning false (terminal
 * state) or `stop()` ends the loop.
 *
 * FE-9: polling pauses while the tab is hidden (no timer runs, no
 * requests fire) and refreshes immediately when the tab becomes
 * visible again, instead of burning quota in background tabs and
 * showing stale state on return. Visibility is injectable for tests.
 */
/**
 * Batch 07: whether a dropped live stream earns its reconnect
 * budget back. Resetting on the first delivered frame let a
 * flapping backend (connect, one frame, drop) reconnect forever at
 * the minimum delay, each cycle also refetching status/history —
 * an unbounded retry storm. Only a connection that stayed up for a
 * sustained period proves recovery and resets the budget; brief
 * connections count toward the cap like outright failures.
 */
export const RECONNECT_BUDGET_RESET_MS = 30_000;

export function shouldResetReconnectBudget(
  connectedMs: number,
  thresholdMs: number = RECONNECT_BUDGET_RESET_MS,
): boolean {
  return Number.isFinite(connectedMs) && connectedMs >= thresholdMs;
}

export interface PollLoopOptions {
  intervalMs: number;
  maxIntervalMs?: number;
  maxConsecutiveErrors?: number;
  /** Return true to keep polling, false when terminal. Throw on error. */
  run: () => Promise<boolean>;
  onError?: (error: unknown, consecutiveErrors: number) => void;
  onGiveUp?: (error: unknown) => void;
  setTimeoutFn?: (callback: () => void, ms: number) => unknown;
  clearTimeoutFn?: (handle: unknown) => void;
  /** Defaults to document.visibilityState when available. */
  isVisible?: () => boolean;
  /** Subscribe to visibility changes; returns an unsubscribe fn. */
  subscribeVisibility?: (onChange: (visible: boolean) => void) => () => void;
}

function defaultIsVisible(): boolean {
  return typeof document === "undefined" || document.visibilityState !== "hidden";
}

function defaultSubscribeVisibility(
  onChange: (visible: boolean) => void,
): () => void {
  if (typeof document === "undefined") return () => undefined;
  const listener = () => onChange(document.visibilityState !== "hidden");
  document.addEventListener("visibilitychange", listener);
  return () => document.removeEventListener("visibilitychange", listener);
}

export interface PollLoop {
  start: () => void;
  stop: () => void;
  readonly running: boolean;
}

export function createPollLoop(options: PollLoopOptions): PollLoop {
  const maxIntervalMs = options.maxIntervalMs ?? options.intervalMs * 8;
  const maxConsecutiveErrors = options.maxConsecutiveErrors ?? 10;
  const setTimeoutFn = options.setTimeoutFn
    ?? ((callback: () => void, ms: number) => setTimeout(callback, ms));
  const clearTimeoutFn = options.clearTimeoutFn
    ?? ((handle: unknown) => clearTimeout(handle as ReturnType<typeof setTimeout>));

  const isVisible = options.isVisible ?? defaultIsVisible;
  const subscribeVisibility = options.subscribeVisibility ?? defaultSubscribeVisibility;

  let stopped = true;
  let timer: unknown = null;
  let consecutiveErrors = 0;
  let unsubscribeVisibility: (() => void) | null = null;
  // True when a scheduled attempt was deferred because the tab is
  // hidden; the next visible transition runs it immediately.
  let pendingWhileHidden = false;

  const clearTimer = () => {
    if (timer !== null) {
      clearTimeoutFn(timer);
      timer = null;
    }
  };

  const schedule = (delayMs: number) => {
    if (stopped) return;
    if (!isVisible()) {
      pendingWhileHidden = true;
      return;
    }
    timer = setTimeoutFn(() => {
      timer = null;
      void attempt();
    }, delayMs);
  };

  const onVisibilityChange = (visible: boolean) => {
    if (stopped) return;
    if (!visible) {
      if (timer !== null) pendingWhileHidden = true;
      clearTimer();
      return;
    }
    if (pendingWhileHidden) {
      pendingWhileHidden = false;
      void attempt();
    }
  };

  // FE-L1: terminal exit (run -> false, give-up) must release the
  // visibility subscription too, not only stop(); otherwise every
  // finished loop leaks a document listener and a later start()
  // overwrites the unsubscribe handle, stacking listeners.
  const releaseVisibility = () => {
    unsubscribeVisibility?.();
    unsubscribeVisibility = null;
  };

  const finish = () => {
    stopped = true;
    pendingWhileHidden = false;
    clearTimer();
    releaseVisibility();
  };

  const attempt = async (): Promise<void> => {
    if (stopped) return;
    try {
      const keepGoing = await options.run();
      consecutiveErrors = 0;
      if (!keepGoing) {
        finish();
        return;
      }
      schedule(options.intervalMs);
    } catch (error) {
      consecutiveErrors += 1;
      options.onError?.(error, consecutiveErrors);
      if (stopped) return;
      if (consecutiveErrors >= maxConsecutiveErrors) {
        finish();
        options.onGiveUp?.(error);
        return;
      }
      const backoff = Math.min(
        maxIntervalMs,
        options.intervalMs * 2 ** (consecutiveErrors - 1),
      );
      schedule(backoff);
    }
  };

  return {
    start: () => {
      if (!stopped) return;
      stopped = false;
      consecutiveErrors = 0;
      pendingWhileHidden = false;
      unsubscribeVisibility = subscribeVisibility(onVisibilityChange);
      schedule(options.intervalMs);
    },
    stop: finish,
    get running() {
      return !stopped;
    },
  };
}
