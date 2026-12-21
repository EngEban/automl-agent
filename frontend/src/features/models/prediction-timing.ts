/** Starts a monotonic timer from an interaction or request callback. */
export function startPredictionTimer(): number {
  return performance.now();
}

/** Returns a non-negative elapsed duration for prediction history. */
export function elapsedPredictionMilliseconds(startedAt: number): number {
  return Math.max(0, performance.now() - startedAt);
}
