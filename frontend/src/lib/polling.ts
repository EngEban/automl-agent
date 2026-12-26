/**
 * CR4-06: self-scheduling poll loop.
 *
 * The next attempt is scheduled after every attempt settles —
 * success, unchanged progress, or transient error — instead of
 * depending on a React effect re-running because some dep changed.
 * Errors back off exponentially up to a cap and stop after a bounded
 * number of consecutive failures; `run` returning false (terminal
 * state) or `stop()` ends the loop.
 */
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

  let stopped = true;
  let timer: unknown = null;
  let consecutiveErrors = 0;

  const schedule = (delayMs: number) => {
    if (stopped) return;
    timer = setTimeoutFn(() => {
      timer = null;
      void attempt();
    }, delayMs);
  };

  const attempt = async (): Promise<void> => {
    if (stopped) return;
    try {
      const keepGoing = await options.run();
      consecutiveErrors = 0;
      if (!keepGoing) {
        stopped = true;
        return;
      }
      schedule(options.intervalMs);
    } catch (error) {
      consecutiveErrors += 1;
      options.onError?.(error, consecutiveErrors);
      if (stopped) return;
      if (consecutiveErrors >= maxConsecutiveErrors) {
        stopped = true;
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
      schedule(options.intervalMs);
    },
    stop: () => {
      stopped = true;
      if (timer !== null) {
        clearTimeoutFn(timer);
        timer = null;
      }
    },
    get running() {
      return !stopped;
    },
  };
}
