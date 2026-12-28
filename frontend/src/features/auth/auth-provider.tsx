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
  broadcastAuthSessionInvalidation,
  clearConfirmedInvalidSession,
  createAuthEpoch,
  handleConfirmedInvalidSessionStatus,
  isAuthSessionInvalidationMessage,
} from "@/features/auth/auth-session-state";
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

  const adoptToken = useCallback((token: string, identity: boolean) => {
    currentTokenRef.current = token;
    if (identity || identityTokenRef.current === null) {
      identityTokenRef.current = token;
      setAccessToken(token);
    }
    scheduleProactiveRefresh(token);
  }, [scheduleProactiveRefresh]);

  const invalidateConfirmedSession = useCallback((notifyOtherTabs = true) => {
    // CR4-13: wipe the previous owner's browser-storage residue
    // (agent draft/workspace, last-run ids, pending upload metadata)
    // so a shared browser retains nothing after logout/invalidation.
    clearOwnerBrowserStorage(userRef.current?.id);
    epochRef.current.begin();
    sessionActiveRef.current = false;
    currentTokenRef.current = null;
    identityTokenRef.current = null;
    userRef.current = null;
    clearRefreshTimer();
    clearConfirmedInvalidSession({
      clearRefreshState: clearRefreshedAccessToken,
      setAccessToken,
      setUser,
      setStatus,
      notifyOtherTabs: notifyOtherTabs ? broadcastAuthSessionInvalidation : undefined,
    });
  }, [clearRefreshTimer]);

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
        });
        if (!epochRef.current.isCurrent(epoch)) return null;
        sessionActiveRef.current = true;
        const identityChanged = userRef.current?.id !== currentUser.id;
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

  const restoreSession = useCallback(async (): Promise<boolean> => {
    const epoch = epochRef.current.begin();
    try {
      const result = await apiRequest<AuthTokenResponse>("/auth/session");
      if (!isAuthResponse(result)) throw new Error("Unexpected session restoration response.");
      if (!epochRef.current.isCurrent(epoch)) return false;
      clearRefreshedAccessToken();
      sessionActiveRef.current = true;
      userRef.current = result.user;
      adoptToken(result.access_token, true);
      setUser(result.user);
      setStatus("authenticated");
      return true;
    } catch (error) {
      if (!epochRef.current.isCurrent(epoch)) return false;
      if (error instanceof ApiError && error.status === 401) {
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
      if (isAuthSessionInvalidationMessage(event.data)) invalidateConfirmedSession(false);
    };
    return () => channel.close();
  }, [invalidateConfirmedSession]);

  const login = useCallback(async (credentials: LoginRequest) => {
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
      sessionActiveRef.current = true;
      userRef.current = result.user;
      adoptToken(result.access_token, true);
      setUser(result.user);
      setStatus("authenticated");
    } catch (error) {
      if (epochRef.current.isCurrent(epoch)) {
        clearRefreshedAccessToken();
        identityTokenRef.current = null;
        userRef.current = null;
        setAccessToken(null);
        setUser(null);
        setStatus("unauthenticated");
      }
      throw error;
    }
  }, [adoptToken, clearRefreshTimer]);

  const register = useCallback((details: RegisterRequest) =>
    apiRequest<RegisterResponse, RegisterRequest>("/auth/register", {
      method: "POST",
      body: details,
    }), []);

  const logout = useCallback(async () => {
    try {
      const result = await apiRequest<{ message: string; revoked?: boolean }>("/auth/logout", {
        method: "POST",
      });
      if (result.revoked !== true) return false;
      invalidateConfirmedSession();
      return true;
    } catch (error) {
      if (
        error instanceof ApiError
        && handleConfirmedInvalidSessionStatus(error.status, invalidateConfirmedSession)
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
  }, [invalidateConfirmedSession]);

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
      });
      if (!epochRef.current.isCurrent(epoch)) return "unavailable";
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
