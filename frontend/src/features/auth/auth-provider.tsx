"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { ReactNode } from "react";
import {
  accessTokenExpiryDelayMs,
  ApiError,
  apiRequest,
  clearRefreshedAccessToken,
  refreshApiSession,
  setAuthAccessTokenCallback,
  setAuthCurrentTokenGetter,
  setAuthInvalidSessionCallback,
} from "@/lib/api/client";
import {
  AUTH_BROADCAST_CHANNEL,
  authSessionIdFromToken,
  authSubjectFromToken,
  authTokenIdentityMismatch,
  broadcastAuthSessionInvalidation,
  clearConfirmedInvalidSession,
  createAuthEpoch,
  createSingleFlight,
  handleConfirmedInvalidSessionStatus,
  shouldApplyAuthSessionInvalidation,
} from "@/features/auth/auth-session-state";
import { assertFields } from "@/lib/api/response-validation";
import { desktopLaunchSecret, isDesktopRuntime, setCsrfToken } from "@/lib/runtime";
import type { SessionVerification } from "@/features/auth/protected-route-state";
import type {
  AuthTokenResponse,
  LoginRequest,
  RegisterRequest,
  RegisterResponse,
  UserRead,
} from "@/types/api";

export type AuthStatus = "loading" | "authenticated" | "unauthenticated" | "unavailable";

interface AuthContextValue {
  status: AuthStatus;
  user: UserRead | null;
  accessToken: string | null;
  isAuthenticated: boolean;
  login: (credentials: LoginRequest) => Promise<void>;
  register: (details: RegisterRequest) => Promise<RegisterResponse>;
  logout: () => Promise<boolean>;
  verifySession: () => Promise<SessionVerification>;
  replaceUser: (user: UserRead) => void;
  confirmAccountDeactivated: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export function clearOwnerBrowserStorage(ownerId: string | null | undefined): void {
  if (typeof window === "undefined") return;
  try {
    for (const storage of [window.sessionStorage, window.localStorage]) {
      const keys: string[] = [];
      for (let index = 0; index < storage.length; index += 1) {
        const key = storage.key(index);
        if (!key) continue;
        const owned = ownerId
          ? key.includes(ownerId) || key.includes(encodeURIComponent(ownerId))
          : false;
        if (owned && (key.startsWith("automl") || key.startsWith("automl-agent"))) {
          keys.push(key);
        }
      }
      keys.forEach((key) => storage.removeItem(key));
    }
  } catch {
    // Storage may be unavailable; logout must not fail because of it.
  }
}

// Refresh shortly before the access token expires so routine use
// never reaches a 401 in the first place (CR4-01).
const PROACTIVE_REFRESH_LEAD_MS = 60_000;
const PROACTIVE_REFRESH_RETRY_MS = 60_000;

function isAuthResponse(value: AuthTokenResponse): boolean {
  return Boolean(
    value
    && typeof value.access_token === "string"
    && value.access_token.length > 0
    && typeof value.token_type === "string"
    && value.token_type.toLowerCase() === "bearer"
    && value.user
    && typeof value.user.id === "string"
    && typeof value.user.email === "string"
    && value.user.is_active === true,
  );
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>("loading");
  const [user, setUser] = useState<UserRead | null>(null);
  // CR4-05: `accessToken` state is the *identity* token. It changes
  // only on login/restore/logout/invalidation, never on a routine
  // refresh, so effects keyed on it do not refetch everything or
  // reset forms every 15 minutes. The freshest token lives in
  // currentTokenRef and the API client substitutes it for requests
  // carrying the identity token of the same user.
  const [accessToken, setAccessToken] = useState<string | null>(null);
  const epochRef = useRef(createAuthEpoch());
  const currentTokenRef = useRef<string | null>(null);
  const identityTokenRef = useRef<string | null>(null);
  const userRef = useRef<UserRead | null>(null);
  const sessionActiveRef = useRef(false);
  const refreshTimerRef = useRef<number | null>(null);

  const clearRefreshTimer = useCallback(() => {
    if (refreshTimerRef.current !== null) {
      window.clearTimeout(refreshTimerRef.current);
      refreshTimerRef.current = null;
    }
  }, []);

  const scheduleProactiveRefresh = useCallback((token: string) => {
    clearRefreshTimer();
    const delay = accessTokenExpiryDelayMs(token);
    if (delay === null) return;
    const attempt = () => {
      refreshTimerRef.current = null;
      if (!sessionActiveRef.current) return;
      void refreshApiSession().then((result) => {
        if (!sessionActiveRef.current) return;
        if (result.status === "blocked" || result.status === "unavailable") {
          // Keep trying while the session is believed alive; a
          // definitive invalid result invalidates via the callback.
          refreshTimerRef.current = window.setTimeout(
            attempt,
            PROACTIVE_REFRESH_RETRY_MS,
          );
        }
        // "authenticated" reschedules through the token callback.
      });
    };
    const wait = Math.max(5_000, delay - PROACTIVE_REFRESH_LEAD_MS);
    refreshTimerRef.current = window.setTimeout(attempt, wait);
  }, [clearRefreshTimer]);

  const invalidateConfirmedSession = useCallback((notifyOtherTabs = true) => {
    // CR4-13: wipe the previous owner's browser-storage residue
    // (agent draft/workspace, last-run ids, pending upload metadata)
    // so a shared browser retains nothing after logout/invalidation.
    clearOwnerBrowserStorage(userRef.current?.id);
    // FE-M4: capture the sid before clearing so other tabs can tell
    // whether this invalidation targets the session they still hold.
    const invalidatedSessionId = authSessionIdFromToken(
      currentTokenRef.current ?? identityTokenRef.current,
    );
    epochRef.current.begin();
    sessionActiveRef.current = false;
    // Batch 07: the in-memory CSRF copy belongs to the dead
    // session; keeping it would shadow the next session's cookie
    // on desktop (where the cookie is unreadable) and 403 renewal.
    setCsrfToken(null);
    currentTokenRef.current = null;
    identityTokenRef.current = null;
    userRef.current = null;
    clearRefreshTimer();
    clearConfirmedInvalidSession({
      clearRefreshState: clearRefreshedAccessToken,
      setAccessToken,
      setUser,
      setStatus,
      notifyOtherTabs: notifyOtherTabs
        ? () => broadcastAuthSessionInvalidation(undefined, invalidatedSessionId)
        : undefined,
    });
  }, [clearRefreshTimer]);

  const adoptToken = useCallback((token: string, identity: boolean): boolean => {
    // FRESH-F1: a routine refresh (identity=false) must belong to the
    // subject/session this tab already renders. A cross-tab account
    // switch makes the refresh cookie mint another account's token;
    // adopting it would leave UI/storage on the old account while
    // requests run as the new one. Invalidate locally instead (the
    // sid-tagged broadcast is ignored by the tab that switched), so
    // the next sign-in/restore adopts one identity in full.
    if (
      !identity
      && authTokenIdentityMismatch(
        identityTokenRef.current ?? currentTokenRef.current,
        token,
      )
    ) {
      invalidateConfirmedSession();
      return false;
    }
    currentTokenRef.current = token;
    if (identity || identityTokenRef.current === null) {
      identityTokenRef.current = token;
      setAccessToken(token);
    }
    scheduleProactiveRefresh(token);
    return true;
  }, [invalidateConfirmedSession, scheduleProactiveRefresh]);

  const replaceUser = useCallback((nextUser: UserRead) => {
    // A late profile response for a previous identity must not
    // overwrite the current user (CR4-03).
    if (userRef.current && userRef.current.id !== nextUser.id) return;
    userRef.current = nextUser;
    setUser(nextUser);
  }, []);
  const confirmAccountDeactivated = useCallback(
    () => invalidateConfirmedSession(),
    [invalidateConfirmedSession],
  );

  useEffect(() => {
    setAuthAccessTokenCallback((token) => {
      // A refresh that completes after logout/login superseded it
      // must not resurrect the old session (CR4-03).
      if (!sessionActiveRef.current) return;
      adoptToken(token, false);
    });
    setAuthCurrentTokenGetter(() => currentTokenRef.current);
    setAuthInvalidSessionCallback(() => invalidateConfirmedSession());
    return () => {
      setAuthAccessTokenCallback(null);
      setAuthCurrentTokenGetter(null);
      setAuthInvalidSessionCallback(null);
    };
  }, [adoptToken, invalidateConfirmedSession]);

  useEffect(() => clearRefreshTimer, [clearRefreshTimer]);

  const refreshSession = useCallback(async (): Promise<AuthTokenResponse | null> => {
    const epoch = epochRef.current.current();
    const result = await refreshApiSession();
    if (!epochRef.current.isCurrent(epoch)) return null;
    if (result.status === "authenticated") {
      try {
        const currentUser = await apiRequest<UserRead>("/auth/me", {
          token: result.access_token,
          _allowRefresh: false,
          validateResponse: (value) => assertFields(value, {
            id: "nonempty-string", email: "nonempty-string", is_active: "boolean",
          }),
        });
        if (!epochRef.current.isCurrent(epoch)) return null;
        // FRESH-F1: token subject and /auth/me must agree, and a
        // provably different identity (opaque-token path the callback
        // guard cannot see) is adopted in full: previous owner's
        // storage cleared and a new epoch begun so stale work for
        // the old account cannot write into the new one.
        const subject = authSubjectFromToken(result.access_token);
        if (subject && subject !== currentUser.id) {
          invalidateConfirmedSession();
          return null;
        }
        const previousUserId = userRef.current?.id;
        const identityChanged = previousUserId !== currentUser.id;
        if (identityChanged && previousUserId) {
          clearOwnerBrowserStorage(previousUserId);
          epochRef.current.begin();
        }
        sessionActiveRef.current = true;
        userRef.current = currentUser;
        adoptToken(result.access_token, identityChanged);
        setUser(currentUser);
        setStatus("authenticated");
        return {
          access_token: result.access_token,
          token_type: "bearer",
          user: currentUser,
        };
      } catch (error) {
        if (!epochRef.current.isCurrent(epoch)) return null;
        if (error instanceof ApiError && error.status === 401) {
          invalidateConfirmedSession();
          return null;
        }
        if (error instanceof ApiError && error.status === 403) {
          // CSRF/Origin validation blocked verification; preserve auth state.
          return null;
        }
        return null;
      }
    }
    if (result.status === "invalid") {
      // refreshApiSession has already called the registered, centralized
      // invalid-session handler before returning this definitive result.
      return null;
    }
    if (result.status === "blocked") {
      // CSRF or Origin validation denied renewal. Preserve the existing
      // authentication state and leave the pending key for a retry.
    }
    // "unavailable" preserves the existing/loading state.
    return null;
  }, [adoptToken, invalidateConfirmedSession]);

  const restoreSessionOnce = useCallback(async (): Promise<boolean> => {
    const epoch = epochRef.current.begin();
    try {
      // Desktop has no login: bootstrap the auto local session
      // (loopback sidecar provisions/adopts the single local user).
      // The custom header forces a CORS preflight so arbitrary
      // websites cannot mint desktop sessions, and the per-launch
      // secret (shell-injected, memory only) stops other local
      // processes/users forging those headers. Retry with backoff:
      // the sidecar may still be starting on first paint.
      let result: AuthTokenResponse;
      if (isDesktopRuntime()) {
        // Cold start on a slow Windows laptop: PyInstaller unpack,
        // migrations and the shell's own 90s health wait can all
        // outlast a short retry ladder, and giving up early strands
        // the user on an "unavailable" screen with no sign-in to
        // fall back to. Keep retrying for at least 120s of delays
        // (plus each attempt's timeout) before surfacing failure.
        const delaysMs = [
          0, 1000, 2000, 4000, 8000, 10000, 10000, 15000, 15000,
          20000, 20000, 20000,
        ];
        let lastError: unknown = null;
        result = undefined as unknown as AuthTokenResponse;
        for (const delay of delaysMs) {
          if (delay > 0) {
            await new Promise((resolve) => { window.setTimeout(resolve, delay); });
          }
          if (!epochRef.current.isCurrent(epoch)) return false;
          try {
            const launchSecret = desktopLaunchSecret();
            result = await apiRequest<AuthTokenResponse>("/auth/desktop-session", {
              method: "POST",
              headers: {
                "X-Melyron-Desktop-Session": "1",
                ...(launchSecret
                  ? { "X-Melyron-Desktop-Launch-Secret": launchSecret }
                  : {}),
              },
              timeoutMs: 5_000,
              _allowRefresh: false,
            });
            lastError = null;
            break;
          } catch (error) {
            lastError = error;
            // A definitive rejection (guard/origin) will not heal
            // by retrying; transport/5xx while starting might.
            // 408 (timeout) and 429 (rate limited -- the desktop
            // session limiter during a slow cold start) are
            // transient too, so they stay in the ladder.
            if (
              error instanceof ApiError
              && error.status >= 400
              && error.status < 500
              && error.status !== 408
              && error.status !== 429
            ) {
              throw error;
            }
          }
        }
        if (lastError) throw lastError;
      } else {
        result = await apiRequest<AuthTokenResponse>("/auth/session");
      }
      if (!isAuthResponse(result)) throw new Error("Unexpected session restoration response.");
      if (!epochRef.current.isCurrent(epoch)) return false;
      clearRefreshedAccessToken();
      if (userRef.current && userRef.current.id !== result.user.id) {
        clearOwnerBrowserStorage(userRef.current.id);
      }
      sessionActiveRef.current = true;
      userRef.current = result.user;
      adoptToken(result.access_token, true);
      setUser(result.user);
      setStatus("authenticated");
      return true;
    } catch (error) {
      if (!epochRef.current.isCurrent(epoch)) return false;
      if (error instanceof ApiError && error.status === 401 && !isDesktopRuntime()) {
        const refreshed = await refreshSession();
        return Boolean(refreshed);
      }
      // Restoration could not reach a verdict (origin/CSRF block, 5xx,
      // or transport outage). Surface an explicit unavailable state with
      // retry instead of loading forever and disabling sign-in; an
      // already-authenticated session is preserved.
      setStatus((current) => current === "authenticated" ? current : "unavailable");
      return false;
    }
  }, [adoptToken, refreshSession]);

  // Batch 07: concurrent restore triggers (mount, ProtectedRoute,
  // desktop login/logout re-bootstrap) share one attempt instead
  // of minting duplicate desktop sessions and superseding each
  // other's epoch verdict.
  const restoreFlightRef = useRef<{
    run: () => Promise<boolean>;
    flight: () => Promise<boolean>;
  } | null>(null);
  const restoreSession = useCallback((): Promise<boolean> => {
    if (
      !restoreFlightRef.current
      || restoreFlightRef.current.run !== restoreSessionOnce
    ) {
      restoreFlightRef.current = {
        run: restoreSessionOnce,
        flight: createSingleFlight(restoreSessionOnce),
      };
    }
    return restoreFlightRef.current.flight();
  }, [restoreSessionOnce]);

  useEffect(() => {
    const restoreTimer = window.setTimeout(() => {
      void restoreSession();
    }, 0);
    return () => window.clearTimeout(restoreTimer);
  }, [restoreSession]);

  useEffect(() => {
    if (!("BroadcastChannel" in globalThis)) return;
    const channel = new BroadcastChannel(AUTH_BROADCAST_CHANNEL);
    channel.onmessage = (event: MessageEvent) => {
      if (
        shouldApplyAuthSessionInvalidation(
          event.data,
          currentTokenRef.current ?? identityTokenRef.current,
        )
      ) {
        invalidateConfirmedSession(false);
      }
    };
    return () => channel.close();
  }, [invalidateConfirmedSession]);

  const login = useCallback(async (credentials: LoginRequest) => {
    // Desktop has no credential login; bootstrap the local session.
    if (isDesktopRuntime()) {
      await restoreSession();
      return;
    }
    const epoch = epochRef.current.begin();
    sessionActiveRef.current = false;
    currentTokenRef.current = null;
    clearRefreshTimer();
    setStatus("loading");
    try {
      const result = await apiRequest<AuthTokenResponse, LoginRequest>("/auth/login", {
        method: "POST",
        body: credentials,
      });
      if (!isAuthResponse(result)) throw new Error("Unexpected authentication response.");
      if (!epochRef.current.isCurrent(epoch)) return;
      clearRefreshedAccessToken();
      if (userRef.current && userRef.current.id !== result.user.id) {
        clearOwnerBrowserStorage(userRef.current.id);
      }
      sessionActiveRef.current = true;
      userRef.current = result.user;
      adoptToken(result.access_token, true);
      setUser(result.user);
      setStatus("authenticated");
    } catch (error) {
      if (epochRef.current.isCurrent(epoch)) {
        clearRefreshedAccessToken();
        clearOwnerBrowserStorage(userRef.current?.id);
        identityTokenRef.current = null;
        userRef.current = null;
        setAccessToken(null);
        setUser(null);
        setStatus("unauthenticated");
      }
      throw error;
    }
  }, [adoptToken, clearRefreshTimer, restoreSession]);

  const register = useCallback((details: RegisterRequest) =>
    apiRequest<RegisterResponse, RegisterRequest>("/auth/register", {
      method: "POST",
      body: details,
      validateResponse: (value) => assertFields(value, { message: "nonempty-string" }),
    }), []);

  const logout = useCallback(async () => {
    // Desktop has no sign-out: the local session is the app.
    // Re-bootstrap it (callers hitting 401 land back authenticated)
    // and report not-revoked so nothing routes to a login page.
    if (isDesktopRuntime()) {
      await restoreSession();
      return false;
    }
    // FE-M4: capture the generation this logout belongs to. If a
    // newer login/restore superseded it while the request was in
    // flight, the completion must not sign out (or broadcast-sign-out)
    // the newer session; the server already revoked only the old sid.
    const epoch = epochRef.current.current();
    const stillCurrent = () => epochRef.current.isCurrent(epoch);
    try {
      const result = await apiRequest<{ message: string; revoked?: boolean }>("/auth/logout", {
        method: "POST",
      });
      if (result.revoked !== true) return false;
      if (stillCurrent()) invalidateConfirmedSession();
      return true;
    } catch (error) {
      if (
        error instanceof ApiError
        && handleConfirmedInvalidSessionStatus(error.status, () => {
          if (stillCurrent()) invalidateConfirmedSession();
        })
      ) {
        return false;
      }
      if (error instanceof ApiError && error.status === 403) {
        // A CSRF/Origin rejection is not confirmed revocation.
        return false;
      }
      // Network/timeouts do not confirm revocation or logout success.
      return false;
    }
  }, [invalidateConfirmedSession, restoreSession]);

  const verifySession = useCallback(async (): Promise<SessionVerification> => {
    const token = currentTokenRef.current ?? accessToken;
    if (!token) {
      const restored = await restoreSession();
      if (restored) return "verified";
      return sessionActiveRef.current ? "unavailable" : "invalid";
    }
    const epoch = epochRef.current.current();
    const check = async (candidate: string): Promise<SessionVerification> => {
      const currentUser = await apiRequest<UserRead>("/auth/me", {
        token: candidate,
        _allowRefresh: false,
        validateResponse: (value) => assertFields(value, {
          id: "nonempty-string", email: "nonempty-string", is_active: "boolean",
        }),
      });
      if (!epochRef.current.isCurrent(epoch)) return "unavailable";
      // FRESH-F1: /auth/me answering for a different account than
      // the one this tab renders means the token/cookie switched
      // under us; never just swap the user under the old identity
      // token and storage. Invalidate and let sign-in re-adopt.
      const subject = authSubjectFromToken(candidate);
      if (
        (userRef.current && userRef.current.id !== currentUser.id)
        || (subject && subject !== currentUser.id)
      ) {
        invalidateConfirmedSession();
        return "invalid";
      }
      userRef.current = currentUser;
      setUser(currentUser);
      setStatus("authenticated");
      return "verified";
    };
    try {
      return await check(token);
    } catch (error) {
      if (!epochRef.current.isCurrent(epoch)) return "unavailable";
      if (error instanceof ApiError && error.status === 401) {
        const refreshed = await refreshSession();
        if (!epochRef.current.isCurrent(epoch)) return "unavailable";
        if (!refreshed) {
          // Definitive invalid already invalidated the session; a
          // still-active session means renewal was blocked/unavailable.
          return sessionActiveRef.current ? "unavailable" : "invalid";
        }
        try {
          return await check(refreshed.access_token);
        } catch (retryError) {
          if (!epochRef.current.isCurrent(epoch)) return "unavailable";
          if (retryError instanceof ApiError && retryError.status === 401) {
            invalidateConfirmedSession();
            return "invalid";
          }
          return "unavailable";
        }
      }
      // 403 (CSRF/Origin block), 5xx and transport errors are not a
      // verdict on the session (CR4-08).
      return "unavailable";
    }
  }, [accessToken, invalidateConfirmedSession, refreshSession, restoreSession]);

  const value = useMemo<AuthContextValue>(() => ({
    status,
    user,
    accessToken,
    isAuthenticated: status === "authenticated" && Boolean(accessToken && user),
    login,
    register,
    logout,
    verifySession,
    replaceUser,
    confirmAccountDeactivated,
  }), [status, user, accessToken, login, register, logout, verifySession, replaceUser, confirmAccountDeactivated]);

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used within AuthProvider.");
  return context;
}
