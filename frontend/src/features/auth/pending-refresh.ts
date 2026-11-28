export const PENDING_REFRESH_STORAGE_KEY = "automl-agent:pending-refresh";
export const PENDING_REFRESH_LOCK_NAME = "automl-agent-auth-refresh";

type PendingRefreshUnavailableReason = "storage" | "coordination";

export class PendingRefreshUnavailableError extends Error {
  readonly reason: PendingRefreshUnavailableReason;

  constructor(reason: PendingRefreshUnavailableReason) {
    super(
      reason === "storage"
        ? "Refresh cannot proceed because persistent browser storage is unavailable."
        : "Refresh cannot proceed because safe cross-tab coordination is unavailable.",
    );
    this.name = "PendingRefreshUnavailableError";
    this.reason = reason;
  }
}

export type PendingRefreshKeyRead =
  | { available: true; key: string | null }
  | { available: false; key: null };

type BrowserWindow = Pick<Window, "localStorage">;

/**
 * Returns localStorage only when the browser permits accessing the property.
 * Privacy modes and embedded contexts may throw before a Storage method is called.
 */
export function getPendingRefreshStorage(
  browser: BrowserWindow | null | undefined = typeof window === "undefined" ? null : window,
): Storage | null {
  try {
    return browser?.localStorage ?? null;
  } catch {
    return null;
  }
}

export function readPendingRefreshKey(storage: Storage | null): PendingRefreshKeyRead {
  if (!storage) return { available: false, key: null };
  try {
    const key = storage.getItem(PENDING_REFRESH_STORAGE_KEY)?.trim();
    return { available: true, key: key || null };
  } catch {
    return { available: false, key: null };
  }
}

/**
 * Persists and then reads back the key. A refresh must never be sent when the
 * retry key cannot be recovered after an uncertain response.
 */
export function persistPendingRefreshKey(key: string, storage: Storage | null): boolean {
  if (!storage) return false;
  try {
    storage.setItem(PENDING_REFRESH_STORAGE_KEY, key);
  } catch {
    return false;
  }
  const saved = readPendingRefreshKey(storage);
  return saved.available && saved.key === key;
}

/** Returns whether removal was confirmed by a follow-up read. */
export function clearPendingRefreshKey(storage: Storage | null): boolean {
  if (!storage) return false;
  try {
    storage.removeItem(PENDING_REFRESH_STORAGE_KEY);
  } catch {
    return false;
  }
  const saved = readPendingRefreshKey(storage);
  return saved.available && saved.key === null;
}

export function createPendingRefreshKey(): string {
  return globalThis.crypto?.randomUUID?.()
    ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function browserLocks(): Pick<LockManager, "request"> | null {
  if (typeof navigator === "undefined") return null;
  try {
    return navigator.locks ?? null;
  } catch {
    return null;
  }
}

function resolveStorage(localStorage: Storage | null | undefined): Storage | null {
  return localStorage === undefined ? getPendingRefreshStorage() : localStorage;
}

/**
 * Runs a refresh under the origin-wide Web Lock. There is deliberately no
 * timer-based fallback: localStorage alone cannot provide an atomic lock
 * across browser tabs, and competing refresh requests can trigger server-side
 * reuse detection after token rotation.
 */
export async function withPendingRefreshKey<T>(
  operation: (idempotencyKey: string) => Promise<T>,
  options: {
    localStorage?: Storage | null;
    locks?: Pick<LockManager, "request"> | null;
  } = {},
): Promise<T> {
  const locks = options.locks === undefined ? browserLocks() : options.locks;
  if (!locks) throw new PendingRefreshUnavailableError("coordination");

  return locks.request(
    PENDING_REFRESH_LOCK_NAME,
    { mode: "exclusive" },
    async () => {
      // Acquire the cross-tab lock before reading the shared key.
      const storage = resolveStorage(options.localStorage);
      const saved = readPendingRefreshKey(storage);
      if (!saved.available) throw new PendingRefreshUnavailableError("storage");

      const key = saved.key ?? createPendingRefreshKey();
      if (!saved.key && !persistPendingRefreshKey(key, storage)) {
        throw new PendingRefreshUnavailableError("storage");
      }

      // The lock remains held until the operation settles. Failures intentionally
      // leave the persisted key in place so the exact request can be retried.
      return operation(key);
    },
  );
}
