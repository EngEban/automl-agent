const SAFE_REPLAY_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

/** Authentication refresh may replay only safe methods or keyed actions. */
export function canRetryAfterAuthRefresh(method: string, headers: Headers): boolean {
  return SAFE_REPLAY_METHODS.has(method.toUpperCase()) || headers.has("Idempotency-Key");
}
