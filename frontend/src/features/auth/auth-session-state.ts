export const AUTH_BROADCAST_CHANNEL = "automl-agent-auth";
export const AUTH_SESSION_INVALIDATED_MESSAGE = "session-invalidated";

export type LocalAuthStatus = "loading" | "authenticated" | "unauthenticated";

export interface ConfirmedInvalidSessionActions {
  clearRefreshState: () => void;
  setAccessToken: (value: null) => void;
  setUser: (value: null) => void;
  setStatus: (value: LocalAuthStatus) => void;
  notifyOtherTabs?: () => void;
}

type AuthBroadcastChannel = Pick<BroadcastChannel, "postMessage" | "close">;
type AuthBroadcastChannelFactory = (name: string) => AuthBroadcastChannel;

function browserChannelFactory(): AuthBroadcastChannelFactory | null {
  if (!("BroadcastChannel" in globalThis)) return null;
  try {
    return (name) => new BroadcastChannel(name);
  } catch {
    return null;
  }
}

export function broadcastAuthSessionInvalidation(
  channelFactory: AuthBroadcastChannelFactory | null | undefined = undefined,
  sessionId: string | null = null,
): boolean {
  const factory = channelFactory === undefined ? browserChannelFactory() : channelFactory;
  if (!factory) return false;
  try {
    const channel = factory(AUTH_BROADCAST_CHANNEL);
    // FE-M4: tag the invalidation with the session it belongs to so a
    // tab that has since logged in again (new sid) can ignore a stale
    // logout/invalidation broadcast instead of being signed out.
    channel.postMessage(
      sessionId
        ? { type: AUTH_SESSION_INVALIDATED_MESSAGE, sessionId }
        : { type: AUTH_SESSION_INVALIDATED_MESSAGE },
    );
    channel.close();
    return true;
  } catch {
    return false;
  }
}

/**
 * Applies the one local outcome for a session the server has definitively
 * rejected. Callers intentionally omit notifyOtherTabs when handling a
 * received broadcast to avoid echoing the event back to its sender.
 */
export function clearConfirmedInvalidSession(actions: ConfirmedInvalidSessionActions): void {
  actions.clearRefreshState();
  actions.setAccessToken(null);
  actions.setUser(null);
  actions.setStatus("unauthenticated");
  actions.notifyOtherTabs?.();
}

export function isAuthSessionInvalidationMessage(value: unknown): boolean {
  return Boolean(
    value
    && typeof value === "object"
    && "type" in value
    && value.type === AUTH_SESSION_INVALIDATED_MESSAGE,
  );
}

/** Runs cleanup only after the server definitively rejects the session. */
export function handleConfirmedInvalidSessionStatus(
  status: number | undefined,
  invalidate: () => void,
): boolean {
  if (status !== 401) return false;
  invalidate();
  return true;
}


/**
 * CR4-03: generation counter for auth state. Every identity
 * transition (login start, restore start, confirmed invalidation)
 * begins a new epoch; async completions capture their epoch and must
 * not write state if a newer transition has superseded them, so a
 * slow restore/refresh can never resurrect or overwrite a newer
 * login/logout.
 */
export interface AuthEpoch {
  begin: () => number;
  current: () => number;
  isCurrent: (epoch: number) => boolean;
}

export function createAuthEpoch(): AuthEpoch {
  let epoch = 0;
  return {
    begin: () => {
      epoch += 1;
      return epoch;
    },
    current: () => epoch,
    isCurrent: (candidate: number) => candidate === epoch,
  };
}

/**
 * FE-M4: extract the server session id (`sid` claim) from an access
 * token without verifying it. The value is only compared for
 * equality across tabs to decide whether an invalidation broadcast
 * targets the session this tab currently holds; it is never trusted
 * for authorization.
 */
function authTokenClaims(
  token: string | null | undefined,
): { subject: string | null; sessionId: string | null } {
  if (!token) return { subject: null, sessionId: null };
  const parts = token.split(".");
  if (parts.length !== 3) return { subject: null, sessionId: null };
  try {
    const payload = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    const padded = payload.padEnd(Math.ceil(payload.length / 4) * 4, "=");
    const parsed: unknown = JSON.parse(atob(padded));
    if (!parsed || typeof parsed !== "object") {
      return { subject: null, sessionId: null };
    }
    const claims = parsed as { sub?: unknown; sid?: unknown };
    return {
      subject: typeof claims.sub === "string" && claims.sub.length > 0
        ? claims.sub
        : null,
      sessionId: typeof claims.sid === "string" && claims.sid.length > 0
        ? claims.sid
        : null,
    };
  } catch {
    return { subject: null, sessionId: null };
  }
}

export function authSessionIdFromToken(
  token: string | null | undefined,
): string | null {
  return authTokenClaims(token).sessionId;
}

export function authSubjectFromToken(
  token: string | null | undefined,
): string | null {
  return authTokenClaims(token).subject;
}

/**
 * FRESH-F1: a refresh mints a token for whoever the refresh cookie
 * belongs to *now*. If another tab switched accounts (or re-logged
 * in, minting a new sid), the refreshed token's subject/session no
 * longer matches the identity this tab renders. Adopting it as a
 * routine refresh would split-brain the tab: UI/storage for the old
 * account, requests as the new one. Callers must instead fully
 * adopt the new identity or invalidate the local session. Only a
 * provable mismatch counts; opaque/unparseable tokens return false
 * and the backend stays the authority.
 */
export function authTokenIdentityMismatch(
  currentToken: string | null | undefined,
  candidateToken: string | null | undefined,
): boolean {
  const current = authTokenClaims(currentToken);
  const candidate = authTokenClaims(candidateToken);
  if (current.subject && candidate.subject && current.subject !== candidate.subject) {
    return true;
  }
  if (current.sessionId && candidate.sessionId && current.sessionId !== candidate.sessionId) {
    return true;
  }
  return false;
}

/**
 * FE-M4: whether an invalidation broadcast applies to the session
 * this tab currently holds. A broadcast tagged with a different sid
 * belongs to a superseded session (e.g. a slow logout finishing
 * after a fresh login in another tab) and must not sign this tab
 * out. Untagged broadcasts (older tabs) keep the legacy behaviour.
 */
/**
 * Batch 07: single-flight wrapper for session restoration.
 *
 * Restore is triggered from several places that can overlap (mount
 * effect, ProtectedRoute verification, desktop login/logout
 * re-bootstrap). Without sharing, each caller minted its own
 * desktop session (extra refresh-session rows) and bumped the auth
 * epoch, so the earlier caller resolved as superseded/false and
 * could park the UI on a spurious "could not verify" screen even
 * though the later restore authenticated. Concurrent callers now
 * share one in-flight attempt and its verdict; the next call after
 * it settles starts fresh.
 */
export function createSingleFlight<T>(
  run: () => Promise<T>,
): () => Promise<T> {
  let inFlight: Promise<T> | null = null;
  return () => {
    if (inFlight) return inFlight;
    inFlight = (async () => {
      try {
        return await run();
      } finally {
        inFlight = null;
      }
    })();
    return inFlight;
  };
}

export function shouldApplyAuthSessionInvalidation(
  message: unknown,
  currentToken: string | null | undefined,
): boolean {
  if (!isAuthSessionInvalidationMessage(message)) return false;
  const tagged = (message as { sessionId?: unknown }).sessionId;
  if (typeof tagged !== "string" || tagged.length === 0) return true;
  const current = authSessionIdFromToken(currentToken);
  if (!current) return true;
  return current === tagged;
}
