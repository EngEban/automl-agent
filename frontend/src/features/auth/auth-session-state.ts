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
): boolean {
  const factory = channelFactory === undefined ? browserChannelFactory() : channelFactory;
  if (!factory) return false;
  try {
    const channel = factory(AUTH_BROADCAST_CHANNEL);
    channel.postMessage({ type: AUTH_SESSION_INVALIDATED_MESSAGE });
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
