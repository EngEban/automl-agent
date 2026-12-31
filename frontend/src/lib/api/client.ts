import {
  ApiError,
  ApiResponseError,
  normalizeApiError,
  normalizeTransportError,
  parseRetryAfter,
} from "@/lib/api/errors";
import { truncateFilename } from "@/lib/download";
import { desktopApiBaseUrl, getCsrfToken, isDesktopRuntime, setCsrfToken } from "@/lib/runtime";
import { canRetryAfterAuthRefresh } from "@/lib/api/request-policy";
import { xhrUpload } from "@/lib/api/upload-transport";
import type { UploadProgress } from "@/lib/api/upload-transport";
export {
  ApiCancelledError,
  ApiError,
  ApiNetworkError,
  ApiResponseError,
  ApiTimeoutError,
  isApiCancelled,
} from "@/lib/api/errors";
import {
  clearPendingRefreshKey as clearStoredPendingRefreshKey,
  getPendingRefreshStorage,
  PendingRefreshUnavailableError,
  withPendingRefreshKey,
} from "@/features/auth/pending-refresh";
import { handleConfirmedInvalidSessionStatus } from "@/features/auth/auth-session-state";

export class ApiConfigurationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ApiConfigurationError";
  }
}

export function resolveApiBaseUrl(
  configuredOrigin: string | undefined,
  environment: string | undefined = process.env.NODE_ENV,
): string {
  const configured = configuredOrigin?.trim();
  if (!configured) {
    if (environment === "production") {
      throw new ApiConfigurationError(
        "NEXT_PUBLIC_API_BASE_URL is required in production. Set it to the public backend origin, for example https://api.example.com.",
      );
    }
    return "http://localhost:8100/api";
  }

  let parsed: URL;
  try {
    parsed = new URL(configured);
  } catch {
    throw new ApiConfigurationError(
      "NEXT_PUBLIC_API_BASE_URL is invalid. Set it to an absolute HTTP or HTTPS URL, for example https://api.example.com.",
    );
  }

  if (
    (parsed.protocol !== "http:" && parsed.protocol !== "https:")
    || parsed.username
    || parsed.password
    || parsed.search
    || parsed.hash
  ) {
    throw new ApiConfigurationError(
      "NEXT_PUBLIC_API_BASE_URL is invalid. Use an absolute HTTP or HTTPS URL without credentials, query parameters, or fragments.",
    );
  }

  // CR4-18: in production the API origin must be https (bearer tokens,
  // passwords and provider credentials travel to it); plain http is
  // only acceptable for an explicit loopback development origin.
  const loopback = ["localhost", "127.0.0.1", "[::1]", "::1"].includes(
    parsed.hostname.toLowerCase(),
  );
  if (environment === "production" && parsed.protocol !== "https:" && !loopback) {
    throw new ApiConfigurationError(
      "NEXT_PUBLIC_API_BASE_URL must use https in production (http is only allowed for localhost).",
    );
  }

  const normalizedOrigin = `${parsed.protocol}//${parsed.host}`;
  const normalizedPath = parsed.pathname.replace(/\/+$/, "");
  const backendOrigin = normalizedPath && normalizedPath !== "/"
    ? `${normalizedOrigin}${normalizedPath}`
    : normalizedOrigin;

  return backendOrigin.endsWith("/api")
    ? backendOrigin
    : `${backendOrigin}/api`;
}

/** Backend origin plus the prefix mounted by app.main:app.
 * On desktop the Tauri shell injects the sidecar's loopback origin at
 * launch (lib/runtime.ts) and it wins over the build-time env value;
 * on the web desktopApiBaseUrl() is null and resolution is unchanged.
 * A desktop static-export build still needs NEXT_PUBLIC_API_BASE_URL
 * set (a loopback placeholder) so prerendering does not throw. */
export function getApiBaseUrl(): string {
  // Resolve on every call: the desktop shell injects the sidecar
  // origin via initialization_script, and a module-level constant
  // evaluated before that injection (or before a sidecar restart)
  // would pin the build-time placeholder port forever.
  // Fail closed on desktop: a missing/invalid injected base must
  // never fall back to the build-time placeholder (localhost:8100),
  // which could be a foreign process. Web resolution is unchanged
  // (isDesktopRuntime() is false there, incl. prerender).
  if (isDesktopRuntime() && !desktopApiBaseUrl()) {
    throw new ApiConfigurationError(
      "The Melyron desktop backend address is missing or invalid. Restart Melyron, then try again.",
    );
  }
  return resolveApiBaseUrl(
    desktopApiBaseUrl() ?? process.env.NEXT_PUBLIC_API_BASE_URL,
  );
}

// Deliberately no module-level API_BASE_URL constant: evaluating it
// at import time pins the build-time placeholder (and can throw
// during prerender) before the desktop shell injects the real
// loopback origin. Callers use getApiBaseUrl() per request.

export interface ApiRequestOptions<TBody = never>
  extends Omit<RequestInit, "body" | "headers" | "signal"> {
  body?: TBody | FormData;
  /** The FastAPI backend uses bearer tokens; tokens are passed in memory per request. */
  token?: string;
  headers?: HeadersInit;
  signal?: AbortSignal;
  timeoutMs?: number;
  onUploadProgress?: (progress: UploadProgress) => void;
  /** CR4-09: runtime shape check; throw ApiResponseError on drift. */
  validateResponse?: (value: unknown) => unknown;
  _allowRefresh?: boolean;
}

export type RefreshApiResult =
  | { status: "authenticated"; access_token: string }
  | { status: "invalid" }
  | { status: "blocked" }
  | { status: "unavailable" };

let refreshInFlight: Promise<RefreshApiResult> | null = null;
let authAccessTokenCallback: ((accessToken: string) => void) | null = null;
let authInvalidSessionCallback: (() => void) | null = null;
let authCurrentTokenGetter: (() => string | null) | null = null;
// CR4-02/CR4-05: there is deliberately no module-global "latest
// refreshed" token that overrides the caller. The provider registers
// a getter for its current token, and it is substituted only when it
// is a strictly fresher token for the *same* JWT subject as the
// explicit per-request token. That lets the provider keep the token
// identity in React state stable across refreshes (so effects keyed
// on it do not refetch/reset forms every 15 minutes) while requests
// still carry the freshest credential for that same user. A token
// for a different subject, a non-JWT token, or no explicit token is
// always used exactly as passed.

export function setAuthAccessTokenCallback(
  callback: ((accessToken: string) => void) | null,
): void {
  authAccessTokenCallback = callback;
}

export function setAuthInvalidSessionCallback(callback: (() => void) | null): void {
  authInvalidSessionCallback = callback;
}

export function setAuthCurrentTokenGetter(
  getter: (() => string | null) | null,
): void {
  authCurrentTokenGetter = getter;
}

function jwtSubjectAndExpiry(
  token: string,
): { subject: string; sessionId: string | null; expiresAt: number } | null {
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  try {
    const payload = JSON.parse(
      atob(parts[1].replace(/-/g, "+").replace(/_/g, "/")),
    ) as { sub?: unknown; sid?: unknown; exp?: unknown };
    if (typeof payload.sub !== "string" || typeof payload.exp !== "number") {
      return null;
    }
    return {
      subject: payload.sub,
      sessionId: typeof payload.sid === "string" && payload.sid.length > 0
        ? payload.sid
        : null,
      expiresAt: payload.exp,
    };
  } catch {
    return null;
  }
}

/** Fresher same-subject token from the provider, else the explicit one. */
export function resolveCurrentAccessToken(token: string): string {
  const current = authCurrentTokenGetter?.();
  if (!current || current === token) return token;
  const explicit = jwtSubjectAndExpiry(token);
  const candidate = jwtSubjectAndExpiry(current);
  if (
    explicit
    && candidate
    && candidate.subject === explicit.subject
    && (!candidate.sessionId || !explicit.sessionId
      || candidate.sessionId === explicit.sessionId)
    && candidate.expiresAt > explicit.expiresAt
  ) {
    return current;
  }
  return token;
}

/**
 * Gate 4: a refresh mints a token for whoever the refresh cookie now
 * belongs to. If the account was switched (e.g. in another tab) after
 * the caller's token expired, retrying would silently act as the other
 * account — for account-scoped downloads it would even return that
 * account's export. Only retry when the refreshed token is provably
 * for the same subject, or when either token is not a parseable JWT
 * (the backend remains the authority for opaque credentials).
 */
function refreshedTokenMatchesCaller(original: string, refreshed: string): boolean {
  const caller = jwtSubjectAndExpiry(original);
  const candidate = jwtSubjectAndExpiry(refreshed);
  if (!caller || !candidate) return true;
  if (caller.subject !== candidate.subject) return false;
  // FRESH-F1: same account but a different session (re-login in
  // another tab) is also a different identity for retry purposes.
  return !caller.sessionId || !candidate.sessionId
    || caller.sessionId === candidate.sessionId;
}

/** Milliseconds until the token expires, or null when unknown. */
export function accessTokenExpiryDelayMs(
  token: string,
  nowMs: number = Date.now(),
): number | null {
  const parsed = jwtSubjectAndExpiry(token);
  if (!parsed) return null;
  return parsed.expiresAt * 1000 - nowMs;
}

export function clearRefreshedAccessToken(): void {
  clearStoredPendingRefreshKey(getPendingRefreshStorage());
}

export function clearRefreshCoordinatorForTests(): void {
  refreshInFlight = null;
  authAccessTokenCallback = null;
  authInvalidSessionCallback = null;
  authCurrentTokenGetter = null;
}

function notifyConfirmedInvalidSession(): void {
  if (authInvalidSessionCallback) {
    authInvalidSessionCallback();
    return;
  }
  clearRefreshedAccessToken();
}

async function performRefresh(idempotencyKey: string): Promise<RefreshApiResult> {
  try {
    const result = await apiRequest<{ access_token: string }>("/auth/refresh", {
      method: "POST",
      timeoutMs: 15_000,
      _allowRefresh: false,
      headers: { "X-Refresh-Idempotency-Key": idempotencyKey },
    });
    // FE-M3: an empty/blank token is not a session.
    if (typeof result.access_token !== "string" || result.access_token.trim().length === 0) {
      return { status: "unavailable" };
    }
    clearStoredPendingRefreshKey(getPendingRefreshStorage());
    authAccessTokenCallback?.(result.access_token);
    return { status: "authenticated", access_token: result.access_token };
  } catch (error) {
    if (error instanceof ApiError && handleConfirmedInvalidSessionStatus(error.status, notifyConfirmedInvalidSession)) {
      return { status: "invalid" };
    }
    if (error instanceof ApiError && error.status === 403) {
      return { status: "blocked" };
    }
    if (error instanceof PendingRefreshUnavailableError) return { status: "unavailable" };
    return { status: "unavailable" };
  }
}

export function refreshApiSession(): Promise<RefreshApiResult> {
  if (refreshInFlight) return refreshInFlight;
  refreshInFlight = (async () => {
    try {
      return await withPendingRefreshKey(performRefresh);
    } catch (error) {
      if (error instanceof PendingRefreshUnavailableError) return { status: "unavailable" };
      return { status: "unavailable" };
    } finally {
      refreshInFlight = null;
    }
  })();
  return refreshInFlight;
}

async function readError(response: Response): Promise<ApiError> {
  const rawBody = await response.text().catch(() => "");
  let body: unknown = rawBody || undefined;

  if (rawBody) {
    try {
      body = JSON.parse(rawBody) as unknown;
    } catch {
      body = rawBody;
    }
  }

  return normalizeApiError(response.status, body, {
    retryAfterSeconds: parseRetryAfter(response.headers.get("Retry-After")),
    requestId: response.headers.get("X-Request-ID"),
  });
}

/** Typed JSON request helper for the existing FastAPI /api routes. */
export async function apiRequest<TResponse, TBody = never>(
  path: string,
  options: ApiRequestOptions<TBody> = {},
): Promise<TResponse> {
  const {
    body,
    token,
    headers: suppliedHeaders,
    signal: externalSignal,
    timeoutMs = 15_000,
    onUploadProgress,
    validateResponse,
    _allowRefresh = true,
    ...requestInit
  } = options;

  const controller = new AbortController();
  let didTimeout = false;
  const timeout = setTimeout(() => {
    didTimeout = true;
    controller.abort();
  }, timeoutMs);
  const forwardAbort = () => controller.abort(externalSignal?.reason);

  if (externalSignal?.aborted) {
    forwardAbort();
  } else {
    externalSignal?.addEventListener("abort", forwardAbort, { once: true });
  }

  const headers = new Headers(suppliedHeaders);
  headers.set("Accept", "application/json");
  const effectiveToken = token ? resolveCurrentAccessToken(token) : token;
  if (effectiveToken) {
    headers.set("Authorization", `Bearer ${effectiveToken}`);
  }
  if (
    typeof document !== "undefined"
    && ["POST", "PUT", "PATCH", "DELETE"].includes((requestInit.method ?? "GET").toUpperCase())
  ) {
    const storedCsrf = getCsrfToken();
    if (storedCsrf) {
      headers.set("X-CSRF-Token", storedCsrf);
    } else {
      const csrfCookie = document.cookie
        .split(";")
        .map((part) => part.trim())
        .find((part) => part.startsWith("automl_csrf="));
      if (csrfCookie) {
        const csrfToken = csrfCookie.slice(csrfCookie.indexOf("=") + 1);
        if (csrfToken) {
          try {
            headers.set("X-CSRF-Token", decodeURIComponent(csrfToken));
          } catch {
            headers.set("X-CSRF-Token", csrfToken);
          }
        }
      }
    }
  }

  let requestBody: BodyInit | undefined;
  let uploadFormData: FormData | undefined;
  const routePath = path.replace(/^\/+/, "").replace(/^api(?:\/|$)/, "");
  if (body !== undefined) {
    if (typeof FormData !== "undefined" && body instanceof FormData) {
      headers.delete("Content-Type");
      requestBody = body;
      uploadFormData = body;
    } else {
      headers.set("Content-Type", "application/json");
      requestBody = JSON.stringify(body);
    }
  }

  try {
    const requestOptions: RequestInit = {
      ...requestInit,
      headers,
      body: requestBody,
      signal: controller.signal,
      credentials: requestInit.credentials ?? "include",
    };
    const requestUrl = `${getApiBaseUrl()}/${routePath}`;
    const response = onUploadProgress && uploadFormData
      ? await xhrUpload(requestUrl, requestOptions, uploadFormData, onUploadProgress)
      : await fetch(requestUrl, requestOptions);

    const rotatedCsrf = response.headers.get("X-CSRF-Token");
    if (rotatedCsrf) setCsrfToken(rotatedCsrf);
    if (!response.ok) throw await readError(response);
    if (response.status === 204) return undefined as TResponse;
    // CR4-09: an empty or non-JSON 200 is a contract drift, reported
    // as a recoverable invalid-response error instead of a raw
    // SyntaxError or a cast that explodes later in a panel.
    const contentType = response.headers.get("Content-Type") ?? "";
    const text = await response.text();
    if (!text.trim()) throw new ApiResponseError();
    if (contentType && !contentType.includes("json")) throw new ApiResponseError();
    let parsed: unknown;
    try {
      parsed = JSON.parse(text) as unknown;
    } catch {
      throw new ApiResponseError();
    }
    return (validateResponse ? validateResponse(parsed) : parsed) as TResponse;
  } catch (error) {
    const normalizedError = normalizeTransportError(error, {
      timeoutMs,
      didTimeout,
      wasCancelled: Boolean(externalSignal?.aborted),
    });
    if (normalizedError !== error) throw normalizedError;
    if (
      _allowRefresh
      && token
      && error instanceof ApiError
      && error.status === 401
    ) {
      const method = (requestInit.method ?? "GET").toUpperCase();
      const route = path.replace(/^\/+/, "").replace(/^api(?:\/|$)/, "");
      if (!route.startsWith("auth/") && canRetryAfterAuthRefresh(method, headers)) {
        const refreshed = await refreshApiSession();
        if (
          refreshed.status === "authenticated"
          && refreshedTokenMatchesCaller(token, refreshed.access_token)
        ) {
          return apiRequest<TResponse, TBody>(path, {
            ...options,
            token: refreshed.access_token,
            _allowRefresh: false,
          });
        }
        if (refreshed.status === "blocked" || refreshed.status === "unavailable") {
          // CR4-01: renewal could not reach a verdict (CSRF/Origin
          // block or transport outage). Surface a retryable 503, not
          // the 401 that pages treat as "log out everywhere".
          throw new ApiError(
            "Your session could not be renewed right now. Please try again.",
            503,
            undefined,
            "session_refresh_unavailable",
          );
        }
        // "invalid": the centralized handler already invalidated the
        // session; the original 401 is the honest result.
      }
    }
    throw error;
  } finally {
    clearTimeout(timeout);
    externalSignal?.removeEventListener("abort", forwardAbort);
  }
}

export interface ApiDownloadFile {
  blob: Blob;
  filename: string | null;
}

function responseFilename(contentDisposition: string | null): string | null {
  if (!contentDisposition) return null;

  const encoded = contentDisposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
  const quoted = contentDisposition.match(/filename\s*=\s*"([^"]+)"/i)?.[1];
  const plain = contentDisposition.match(/filename\s*=\s*([^;]+)/i)?.[1]?.trim();
  let candidate = encoded ?? quoted ?? plain;
  if (!candidate) return null;

  try {
    if (encoded) candidate = decodeURIComponent(candidate);
  } catch {
    return null;
  }

  const safeName = candidate
    .replace(/\\/g, "/")
    .split("/")
    .pop()
    ?.replace(/[\x00-\x1f\x7f]/g, "")
    .trim();
  return safeName && safeName !== "." && safeName !== ".." ? truncateFilename(safeName) : null;
}

/** Authenticated binary download and safe filename metadata from the response. */
export const DEFAULT_DOWNLOAD_MAX_BYTES = 1024 * 1024 * 1024;

export async function apiDownloadFile(
  path: string,
  options: {
    token: string;
    signal?: AbortSignal;
    timeoutMs?: number;
    maxBytes?: number;
  },
): Promise<ApiDownloadFile> {
  const {
    token,
    signal: externalSignal,
    timeoutMs = 120_000,
    maxBytes = DEFAULT_DOWNLOAD_MAX_BYTES,
  } = options;
  const controller = new AbortController();
  let didTimeout = false;
  let timeout = setTimeout(() => {
    didTimeout = true;
    controller.abort();
  }, timeoutMs);
  const forwardAbort = () => controller.abort(externalSignal?.reason);

  if (externalSignal?.aborted) forwardAbort();
  else externalSignal?.addEventListener("abort", forwardAbort, { once: true });

  const headers = new Headers({ Accept: "application/octet-stream" });
  const routePath = path.replace(/^\/+/, "").replace(/^api(?:\/|$)/, "");
  const requestUrl = `${getApiBaseUrl()}/${routePath}`;

  const sendDownloadRequest = (accessToken: string): Promise<Response> => {
    const requestHeaders = new Headers(headers);
    requestHeaders.set("Authorization", `Bearer ${accessToken}`);
    return fetch(requestUrl, {
      headers: requestHeaders,
      signal: controller.signal,
      credentials: "include",
    });
  };

  try {
    let response = await sendDownloadRequest(resolveCurrentAccessToken(token));

    if (response.status === 401 && token) {
      // Concurrent downloads share one in-flight refresh; the retry
      // uses the token that refresh returned, never a stored global.
      let retryToken: string | null = null;
      const refreshed = await refreshApiSession();
      if (
        refreshed.status === "authenticated"
        && refreshedTokenMatchesCaller(token, refreshed.access_token)
      ) {
        retryToken = refreshed.access_token;
      }

      if (retryToken) {
        // Release the 401 body and give the retry its own timeout
        // window: session renewal must not eat the download budget.
        await response.body?.cancel().catch(() => undefined);
        clearTimeout(timeout);
        timeout = setTimeout(() => {
          didTimeout = true;
          controller.abort();
        }, timeoutMs);
        response = await sendDownloadRequest(retryToken);
      } else if (
        refreshed.status === "blocked" || refreshed.status === "unavailable"
      ) {
        await response.body?.cancel().catch(() => undefined);
        throw new ApiError(
          "Your session could not be renewed right now. Please try again.",
          503,
          undefined,
          "session_refresh_unavailable",
        );
      }
    }

    if (!response.ok) throw await readError(response);
    // CR4-19: refuse oversized artifacts before buffering them whole;
    // stream with a running cap when no trustworthy length is sent.
    const declaredLength = Number(response.headers.get("Content-Length"));
    if (Number.isFinite(declaredLength) && declaredLength > maxBytes) {
      await response.body?.cancel().catch(() => undefined);
      throw new ApiError(
        "This download is larger than the browser can safely hold. Please try a smaller export.",
        413,
        undefined,
        "download_too_large",
      );
    }
    let blob: Blob;
    if (response.body && typeof response.body.getReader === "function") {
      const reader = response.body.getReader();
      const chunks: BlobPart[] = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          received += value.byteLength;
          if (received > maxBytes) {
            await reader.cancel().catch(() => undefined);
            throw new ApiError(
              "This download is larger than the browser can safely hold. Please try a smaller export.",
              413,
              undefined,
              "download_too_large",
            );
          }
          chunks.push(value as BlobPart);
        }
      }
      blob = new Blob(chunks, {
        type: response.headers.get("Content-Type") ?? "application/octet-stream",
      });
    } else {
      blob = await response.blob();
      if (blob.size > maxBytes) {
        throw new ApiError(
          "This download is larger than the browser can safely hold. Please try a smaller export.",
          413,
          undefined,
          "download_too_large",
        );
      }
    }
    return {
      blob,
      filename: responseFilename(response.headers.get("Content-Disposition")),
    };
  } catch (error) {
    throw normalizeTransportError(error, {
      timeoutMs,
      didTimeout,
      wasCancelled: Boolean(externalSignal?.aborted),
    });
  } finally {
    clearTimeout(timeout);
    externalSignal?.removeEventListener("abort", forwardAbort);
  }
}

/** Authenticated binary download through the same API origin and error handling. */
export async function apiDownload(
  path: string,
  options: {
    token: string;
    signal?: AbortSignal;
    timeoutMs?: number;
    maxBytes?: number;
  },
): Promise<Blob> {
  return (await apiDownloadFile(path, options)).blob;
}
