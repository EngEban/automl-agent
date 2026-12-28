/**
 * CR4-08: session verification has three verdicts. Only a definitive
 * "invalid" sends the user to login; "unavailable" (403 block, 5xx,
 * network) keeps them in place with a working retry, so a partial
 * outage cannot bounce between login and the workspace.
 */
export type SessionVerification = "verified" | "invalid" | "unavailable";

export const REVERIFY_MIN_INTERVAL_MS = 60_000;

export function verificationAction(
  result: SessionVerification,
): "render" | "redirect-login" | "show-retry" {
  if (result === "verified") return "render";
  if (result === "invalid") return "redirect-login";
  return "show-retry";
}

/** Re-verify on focus/navigation at most once per interval. */
export function shouldReverify(
  lastVerifiedAtMs: number | null,
  nowMs: number,
  minIntervalMs: number = REVERIFY_MIN_INTERVAL_MS,
): boolean {
  return lastVerifiedAtMs === null || nowMs - lastVerifiedAtMs >= minIntervalMs;
}
