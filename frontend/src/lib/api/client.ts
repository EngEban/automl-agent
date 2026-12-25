import {
  ApiError,
  normalizeApiError,
  normalizeTransportError,
} from "@/lib/api/errors";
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

  const normalizedOrigin = `${parsed.protocol}//${parsed.host}`;
  const normalizedPath = parsed.pathname.replace(/\/+$/, "");
  const backendOrigin = normalizedPath && normalizedPath !== "/"
    ? `${normalizedOrigin}${normalizedPath}`
    : normalizedOrigin;

  return backendOrigin.endsWith("/api")
    ? backendOrigin
    : `${backendOrigin}/api`;
}

/** Backend origin plus the prefix mounted by app.main:app. */
export const API_BASE_URL = resolveApiBaseUrl(
  process.env.NEXT_PUBLIC_API_BASE_URL,
);

export interface ApiRequestOptions<TBody = never>
  extends Omit<RequestInit, "body" | "headers" | "signal"> {
  body?: TBody | FormData;
  /** The FastAPI backend uses bearer tokens; tokens are passed in memory per request. */
  token?: string;
  headers?: HeadersInit;
  signal?: AbortSignal;
  timeoutMs?: number;
  onUploadProgress?: (progress: UploadProgress) => void;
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
let latestRefreshedAccessToken: string | null = null;

export function setAuthAccessTokenCallback(
  callback: ((accessToken: string) => void) | null,
): void {
  authAccessTokenCallback = callback;
}

export function setAuthInvalidSessionCallback(callback: (() => void) | null): void {
  authInvalidSessionCallback = callback;
}

export function clearRefreshedAccessToken(): void {
  latestRefreshedAccessToken = null;
  clearStoredPendingRefreshKey(getPendingRefreshStorage());
}

export function clearRefreshCoordinatorForTests(): void {
  refreshInFlight = null;
  latestRefreshedAccessToken = null;
  authAccessTokenCallback = null;
  authInvalidSessionCallback = null;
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
    if (typeof result.access_token !== "string") return { status: "unavailable" };
    clearStoredPendingRefreshKey(getPendingRefreshStorage());
    latestRefreshedAccessToken = result.access_token;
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

  return normalizeApiError(response.status, body);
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
  if (latestRefreshedAccessToken || token) {
    headers.set("Authorization", `Bearer ${latestRefreshedAccessToken ?? token}`);
  }
  if (
    typeof document !== "undefined"
    && ["POST", "PUT", "PATCH", "DELETE"].includes((requestInit.method ?? "GET").toUpperCase())
  ) {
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
    const requestUrl = `${API_BASE_URL}/${routePath}`;
    const response = onUploadProgress && uploadFormData
      ? await xhrUpload(requestUrl, requestOptions, uploadFormData, onUploadProgress)
      : await fetch(requestUrl, requestOptions);

    if (!response.ok) throw await readError(response);
    if (response.status === 204) return undefined as TResponse;
    return (await response.json()) as TResponse;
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
        if (refreshed.status === "authenticated") {
          return apiRequest<TResponse, TBody>(path, {
            ...options,
            token: refreshed.access_token,
            _allowRefresh: false,
          });
        }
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
  return safeName && safeName !== "." && safeName !== ".." ? safeName.slice(0, 180) : null;
}

/** Authenticated binary download and safe filename metadata from the response. */
export async function apiDownloadFile(
  path: string,
  options: { token: string; signal?: AbortSignal; timeoutMs?: number },
): Promise<ApiDownloadFile> {
  const { token, signal: externalSignal, timeoutMs = 30_000 } = options;
  const controller = new AbortController();
  let didTimeout = false;
  const timeout = setTimeout(() => {
    didTimeout = true;
    controller.abort();
  }, timeoutMs);
  const forwardAbort = () => controller.abort(externalSignal?.reason);

  if (externalSignal?.aborted) forwardAbort();
  else externalSignal?.addEventListener("abort", forwardAbort, { once: true });

  const headers = new Headers({ Accept: "application/octet-stream" });
  const routePath = path.replace(/^\/+/, "").replace(/^api(?:\/|$)/, "");
  const requestUrl = `${API_BASE_URL}/${routePath}`;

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
    const accessToken = latestRefreshedAccessToken ?? token;
    let response = await sendDownloadRequest(accessToken);

    if (response.status === 401 && token) {
      // Another request may already have refreshed the session while this
      // download was in flight. Reuse that token before starting another
      // refresh operation.
      let retryToken = latestRefreshedAccessToken !== accessToken
        ? latestRefreshedAccessToken
        : null;
      if (!retryToken) {
        const refreshed = await refreshApiSession();
        if (refreshed.status === "authenticated") {
          retryToken = refreshed.access_token;
        }
      }

      if (retryToken) {
        response = await sendDownloadRequest(retryToken);
      }
    }

    if (!response.ok) throw await readError(response);
    return {
      blob: await response.blob(),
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
  options: { token: string; signal?: AbortSignal; timeoutMs?: number },
): Promise<Blob> {
  return (await apiDownloadFile(path, options)).blob;
}
