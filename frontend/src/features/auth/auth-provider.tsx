"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import {
  ApiError,
  apiRequest,
  clearRefreshedAccessToken,
  refreshApiSession,
  setAuthAccessTokenCallback,
  setAuthInvalidSessionCallback,
} from "@/lib/api/client";
import {
  AUTH_BROADCAST_CHANNEL,
  broadcastAuthSessionInvalidation,
  clearConfirmedInvalidSession,
  handleConfirmedInvalidSessionStatus,
  isAuthSessionInvalidationMessage,
} from "@/features/auth/auth-session-state";
import type {
  AuthTokenResponse,
  LoginRequest,
  RegisterRequest,
  RegisterResponse,
  UserRead,
} from "@/types/api";

export type AuthStatus = "loading" | "authenticated" | "unauthenticated";

interface AuthContextValue {
  status: AuthStatus;
  user: UserRead | null;
  accessToken: string | null;
  isAuthenticated: boolean;
  login: (credentials: LoginRequest) => Promise<void>;
  register: (details: RegisterRequest) => Promise<RegisterResponse>;
  logout: () => Promise<boolean>;
  verifySession: () => Promise<boolean>;
  replaceUser: (user: UserRead) => void;
  confirmAccountDeactivated: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

function isAuthResponse(value: AuthTokenResponse): boolean {
  return Boolean(
    value &&
      typeof value.access_token === "string" &&
      value.access_token.length > 0 &&
      typeof value.token_type === "string" &&
      value.token_type.toLowerCase() === "bearer" &&
      value.user &&
      typeof value.user.id === "string" &&
      typeof value.user.email === "string" &&
      value.user.is_active === true,
  );
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>("loading");
  const [user, setUser] = useState<UserRead | null>(null);
  const [accessToken, setAccessToken] = useState<string | null>(null);

  const invalidateConfirmedSession = useCallback((notifyOtherTabs = true) => {
    clearConfirmedInvalidSession({
      clearRefreshState: clearRefreshedAccessToken,
      setAccessToken,
      setUser,
      setStatus,
      notifyOtherTabs: notifyOtherTabs ? broadcastAuthSessionInvalidation : undefined,
    });
  }, []);

  const replaceUser = useCallback((nextUser: UserRead) => setUser(nextUser), []);
  const confirmAccountDeactivated = useCallback(() => invalidateConfirmedSession(), [invalidateConfirmedSession]);

  useEffect(() => {
    setAuthAccessTokenCallback(setAccessToken);
    setAuthInvalidSessionCallback(() => invalidateConfirmedSession());
    return () => {
      setAuthAccessTokenCallback(null);
      setAuthInvalidSessionCallback(null);
    };
  }, [invalidateConfirmedSession]);

  const refreshSession = useCallback(async (): Promise<AuthTokenResponse | null> => {
    const result = await refreshApiSession();
    if (result.status === "authenticated") {
      try {
        const currentUser = await apiRequest<UserRead>("/auth/me", {
          token: result.access_token,
          _allowRefresh: false,
        });
        setAccessToken(result.access_token);
        setUser(currentUser);
        setStatus("authenticated");
        return {
          access_token: result.access_token,
          token_type: "bearer",
          user: currentUser,
        };
      } catch (error) {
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
  }, [invalidateConfirmedSession]);

  const restoreSession = useCallback(async (): Promise<boolean> => {
    try {
      const result = await apiRequest<AuthTokenResponse>("/auth/session");
      if (!isAuthResponse(result)) throw new Error("Unexpected session restoration response.");
      setAccessToken(result.access_token);
      setUser(result.user);
      setStatus("authenticated");
      return true;
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) {
        const refreshed = await refreshSession();
        return Boolean(refreshed);
      }
      if (error instanceof ApiError && error.status === 403) {
        // Preserve existing auth state; 403 may be an origin/CSRF block.
        return false;
      }
      if (error instanceof ApiError) {
        if (error.status >= 500) {
          setStatus((current) => current === "unauthenticated" ? "loading" : current);
          return false;
        }
        return false;
      }
      // Preserve loading/existing state for transport outages.
      if (typeof window !== "undefined") {
        setStatus((current) => current === "unauthenticated" ? "loading" : current);
      }
      return false;
    }
  }, [refreshSession]);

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
    setStatus("loading");
    try {
      const result = await apiRequest<AuthTokenResponse, LoginRequest>("/auth/login", {
        method: "POST",
        body: credentials,
      });
      if (!isAuthResponse(result)) throw new Error("Unexpected authentication response.");
      clearRefreshedAccessToken();
      setAccessToken(result.access_token);
      setUser(result.user);
      setStatus("authenticated");
    } catch (error) {
      setAccessToken(null);
      setUser(null);
      setStatus("unauthenticated");
      throw error;
    }
  }, []);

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

  const verifySession = useCallback(async () => {
    if (!accessToken) return restoreSession();
    try {
      const currentUser = await apiRequest<UserRead>("/auth/me", {
        token: accessToken,
        _allowRefresh: false,
      });
      setUser(currentUser);
      setStatus("authenticated");
      return true;
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) {
        const refreshed = await refreshSession();
        if (!refreshed) return false;
        try {
          const currentUser = await apiRequest<UserRead>("/auth/me", {
            token: refreshed.access_token,
            _allowRefresh: false,
          });
          setUser(currentUser);
          setStatus("authenticated");
          return true;
        } catch (retryError) {
          if (retryError instanceof ApiError && retryError.status === 401) {
            invalidateConfirmedSession();
            return false;
          }
          if (retryError instanceof ApiError && retryError.status === 403) {
            return false;
          }
          throw retryError;
        }
      }
      if (error instanceof ApiError && error.status === 403) {
        return false;
      }
      throw error;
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
