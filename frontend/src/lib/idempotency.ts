/**
 * CR4-11: an idempotency key belongs to the user's *intent*, not to
 * one HTTP attempt. The key is minted when the intent is prepared,
 * kept across manual retries after an uncertain outcome (timeout /
 * disconnect), and only rotated when the payload changes or the
 * operation is confirmed done.
 */
export interface IntentKey {
  /** Key for the current payload fingerprint; mints on first use / change. */
  keyFor(fingerprint: string): string;
  /** Confirmed success: the next intent gets a fresh key. */
  confirm(): void;
  readonly current: string | null;
}

export function createIntentKey(
  createKey: () => string = () => globalThis.crypto.randomUUID(),
): IntentKey {
  let fingerprint: string | null = null;
  let key: string | null = null;
  return {
    keyFor(nextFingerprint: string): string {
      if (key === null || fingerprint !== nextFingerprint) {
        key = createKey();
        fingerprint = nextFingerprint;
      }
      return key;
    },
    confirm(): void {
      key = null;
      fingerprint = null;
    },
    get current() {
      return key;
    },
  };
}

/** Stable fingerprint for JSON-able payloads (key order independent). */
export function payloadFingerprint(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value) ?? "null";
  if (Array.isArray(value)) return `[${value.map(payloadFingerprint).join(",")}]`;
  const record = value as Record<string, unknown>;
  const entries = Object.keys(record)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${payloadFingerprint(record[key])}`);
  return `{${entries.join(",")}}`;
}

/**
 * CR4-11: intent-key registry for API calls. The same operation +
 * payload fingerprint reuses its key across manual retries while the
 * outcome is uncertain (timeout, network loss, 5xx, 429); a confirmed
 * success or a definitive 4xx clears it so a deliberate repeat is a
 * new operation. Editing the payload changes the fingerprint and
 * therefore the key.
 */
const intentRegistry = new Map<string, string>();

export function isUncertainOutcome(error: unknown): boolean {
  if (error instanceof Error) {
    if (["ApiTimeoutError", "ApiNetworkError", "ApiCancelledError"].includes(error.name)) {
      return true;
    }
    if (error.name === "ApiError" && "status" in error) {
      const status = (error as Error & { status: number }).status;
      return status >= 500 || status === 429;
    }
  }
  return false;
}

export async function withIntentKey<T>(
  operation: string,
  fingerprint: string,
  run: (idempotencyKey: string) => Promise<T>,
  createKey: () => string = () => globalThis.crypto.randomUUID(),
): Promise<T> {
  const registryKey = `${operation}:${fingerprint}`;
  let key = intentRegistry.get(registryKey);
  if (!key) {
    key = createKey();
    intentRegistry.set(registryKey, key);
  }
  try {
    const result = await run(key);
    intentRegistry.delete(registryKey);
    return result;
  } catch (error) {
    if (!isUncertainOutcome(error)) intentRegistry.delete(registryKey);
    throw error;
  }
}

export function clearIntentKeysForTests(): void {
  intentRegistry.clear();
}
