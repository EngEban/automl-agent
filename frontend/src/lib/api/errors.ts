import { isRecord } from "../shared.ts";
import {
  desktopAwareNetworkMessage,
  desktopAwareSessionMessage,
  desktopAwareTimeoutMessage,
} from "../runtime.ts";

export interface ApiErrorEnvelope {
  code?: string;
  message?: string;
}

export interface ApiErrorPayload {
  detail?: unknown;
  error?: ApiErrorEnvelope;
}

const STATUS_ERRORS: Record<number, { code: string; message: string }> = {
  400: { code: "bad_request", message: "The request could not be processed." },
  401: { code: "authentication_required", message: "Sign in and try again." },
  403: { code: "permission_denied", message: "You do not have permission to complete this request." },
  404: { code: "not_found", message: "The requested item could not be found." },
  409: { code: "conflict", message: "The request conflicts with the current state." },
  413: { code: "payload_too_large", message: "The uploaded content exceeds the allowed size." },
  422: { code: "validation_error", message: "Some request details are invalid." },
  429: { code: "rate_limited", message: "Too many requests. Please wait and try again." },
  502: { code: "upstream_error", message: "An external service could not complete the request." },
  503: { code: "service_unavailable", message: "The service is temporarily unavailable." },
  504: { code: "upstream_timeout", message: "An external service did not respond in time." },
};

function statusError(status: number): { code: string; message: string } {
  if (status === 401) {
    // Desktop has no sign-in to return to; say so instead.
    return {
      code: STATUS_ERRORS[401].code,
      message: desktopAwareSessionMessage(STATUS_ERRORS[401].message),
    };
  }
  if (STATUS_ERRORS[status]) return STATUS_ERRORS[status];
  if (status >= 500) {
    return { code: "internal_error", message: "The request could not be completed. Please try again." };
  }
  return { code: "http_error", message: "The request could not be processed." };
}

export interface ApiFieldError {
  field: string;
  message: string;
}

export interface ApiErrorMeta {
  retryAfterSeconds?: number | null;
  requestId?: string | null;
}

const SAFE_CODE = /^[a-z][a-z0-9_]{0,63}$/;
const SAFE_FIELD = /^[a-zA-Z][a-zA-Z0-9_]{0,63}$/;

/**
 * CR4-10: extract safe per-field validation errors from a FastAPI 422
 * detail array. Only loc+msg survive, both tightly bounded; the raw
 * body (which can echo user input) is not retained on the error.
 */
export function extractFieldErrors(body: unknown): ApiFieldError[] {
  if (!isRecord(body) || !Array.isArray(body.detail)) return [];
  const fields: ApiFieldError[] = [];
  for (const item of body.detail.slice(0, 20)) {
    if (!isRecord(item) || !Array.isArray(item.loc)) continue;
    const parts = item.loc.filter(
      (part): part is string => typeof part === "string" && part !== "body",
    );
    const field = parts[parts.length - 1];
    if (!field || !SAFE_FIELD.test(field)) continue;
    const message = typeof item.msg === "string" && item.msg.length <= 200
      ? item.msg
      : "Invalid value.";
    if (!fields.some((entry) => entry.field === field)) {
      fields.push({ field, message });
    }
  }
  return fields;
}

function sanitizedBody(body: unknown): unknown {
  if (!isRecord(body)) return undefined;
  const detail = body.detail;
  let safeDetail: unknown;
  if (typeof detail === "string") safeDetail = detail.slice(0, 300);
  else if (Array.isArray(detail)) {
    safeDetail = extractFieldErrors(body).map((entry) => ({
      loc: ["body", entry.field],
      msg: entry.message,
    }));
  } else if (isRecord(detail)) {
    safeDetail = {
      ...(typeof detail.code === "string" && SAFE_CODE.test(detail.code)
        ? { code: detail.code }
        : {}),
      ...(typeof detail.message === "string"
        ? { message: detail.message.slice(0, 300) }
        : {}),
      ...(typeof detail.run_id === "string" ? { run_id: detail.run_id } : {}),
      ...(typeof detail.status_url === "string"
        ? { status_url: detail.status_url }
        : {}),
    };
  }
  const envelope = isRecord(body.error) ? body.error : undefined;
  return {
    ...(safeDetail !== undefined ? { detail: safeDetail } : {}),
    ...(envelope && typeof envelope.code === "string" && SAFE_CODE.test(envelope.code)
      ? { error: { code: envelope.code } }
      : {}),
  };
}

export function normalizeApiError(
  status: number,
  body: unknown,
  meta: ApiErrorMeta = {},
): ApiError {
  const fallback = statusError(status);
  const payload = isRecord(body) ? body as ApiErrorPayload : undefined;
  const envelope = payload && isRecord(payload.error) ? payload.error : undefined;
  const detailCode = payload && isRecord(payload.detail)
    && typeof payload.detail.code === "string"
    && SAFE_CODE.test(payload.detail.code)
    ? payload.detail.code
    : undefined;
  const code = envelope && typeof envelope.code === "string" && SAFE_CODE.test(envelope.code)
    && envelope.code !== fallback.code
    ? envelope.code
    : detailCode ?? (envelope && typeof envelope.code === "string" && SAFE_CODE.test(envelope.code)
      ? envelope.code
      : fallback.code);

  // The status-based text is intentionally used even when a server supplies a
  // message. Raw details can contain credentials, provider output, or input data.
  const message = status === 429 && meta.retryAfterSeconds
    ? `Too many requests. Please wait ${meta.retryAfterSeconds} seconds and try again.`
    : fallback.message;
  return new ApiError(message, status, sanitizedBody(body), code, {
    fieldErrors: extractFieldErrors(body),
    retryAfterSeconds: meta.retryAfterSeconds ?? null,
    requestId: meta.requestId ?? null,
  });
}

/** Parse a Retry-After header (seconds or HTTP date) into seconds. */
export function parseRetryAfter(
  header: string | null,
  nowMs: number = Date.now(),
): number | null {
  if (!header) return null;
  const seconds = Number(header.trim());
  if (Number.isFinite(seconds) && seconds >= 0) return Math.ceil(seconds);
  const date = Date.parse(header);
  if (!Number.isNaN(date)) return Math.max(0, Math.ceil((date - nowMs) / 1000));
  return null;
}


export class ApiError extends Error {
  readonly status: number;
  readonly body: unknown;
  readonly code: string;
  readonly fieldErrors: ApiFieldError[];
  readonly retryAfterSeconds: number | null;
  readonly requestId: string | null;

  constructor(
    message: string,
    status: number,
    body: unknown,
    code: string = statusError(status).code,
    meta: {
      fieldErrors?: ApiFieldError[];
      retryAfterSeconds?: number | null;
      requestId?: string | null;
    } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
    this.code = code;
    this.fieldErrors = meta.fieldErrors ?? extractFieldErrors(body);
    this.retryAfterSeconds = meta.retryAfterSeconds ?? null;
    this.requestId = meta.requestId ?? null;
  }

  /** Field-error map for forms: { email: "...", password: "..." }. */
  fieldErrorMap(): Record<string, string> {
    return Object.fromEntries(
      this.fieldErrors.map((entry) => [entry.field, entry.message]),
    );
  }
}

export class ApiTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number, desktop?: boolean) {
    super(desktopAwareTimeoutMessage(desktop));
    this.name = "ApiTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

export class ApiNetworkError extends Error {
  constructor(desktop?: boolean) {
    super(desktopAwareNetworkMessage(desktop));
    this.name = "ApiNetworkError";
  }
}

export class ApiCancelledError extends Error {
  constructor() {
    super("The request was cancelled.");
    this.name = "ApiCancelledError";
  }
}

export class ApiResponseError extends Error {
  constructor() {
    super("The service returned an invalid response.");
    this.name = "ApiResponseError";
  }
}

export function normalizeTransportError(
  error: unknown,
  options: { timeoutMs: number; didTimeout: boolean; wasCancelled: boolean },
): unknown {
  if (options.didTimeout) return new ApiTimeoutError(options.timeoutMs);
  if (options.wasCancelled) return new ApiCancelledError();
  if (error instanceof TypeError) return new ApiNetworkError();
  if (error instanceof SyntaxError) return new ApiResponseError();
  return error;
}

export function isApiCancelled(error: unknown): boolean {
  return error instanceof ApiCancelledError;
}

/**
 * CR4-24: one safe error-message layer. ApiError messages are already
 * status-based and safe; transport errors carry their own safe text;
 * anything else falls back to the caller's context message. A
 * request-id is appended when present so support can trace it.
 */
export function apiErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof ApiError) {
    const base = error.message || fallback;
    return error.requestId ? `${base} (request ${error.requestId})` : base;
  }
  if (
    error instanceof ApiTimeoutError
    || error instanceof ApiNetworkError
    || error instanceof ApiResponseError
  ) {
    return error.message;
  }
  return fallback;
}

/**
 * PUX-20: a short, safe support reference for an error — status, code,
 * and the server request id when present. Never includes raw bodies,
 * messages from the server, or user data, so it is safe to paste into
 * a support report.
 */
export function supportReference(error: unknown, now: Date = new Date()): string {
  const time = now.toISOString().replace(/\.\d{3}Z$/, "Z");
  if (error instanceof ApiError) {
    const request = error.requestId ? ` · request ${error.requestId.slice(0, 32)}` : "";
    return `HTTP ${error.status} · ${error.code}${request} · ${time}`;
  }
  if (error instanceof ApiTimeoutError) return `timeout · ${time}`;
  if (error instanceof ApiNetworkError) return `network · ${time}`;
  return `client · ${time}`;
}
