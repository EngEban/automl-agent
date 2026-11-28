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
  if (STATUS_ERRORS[status]) return STATUS_ERRORS[status];
  if (status >= 500) {
    return { code: "internal_error", message: "The request could not be completed. Please try again." };
  }
  return { code: "http_error", message: "The request could not be processed." };
}

export function normalizeApiError(status: number, body: unknown): ApiError {
  const fallback = statusError(status);
  const payload = isRecord(body) ? body as ApiErrorPayload : undefined;
  const envelope = payload && isRecord(payload.error) ? payload.error : undefined;
  const code = envelope && typeof envelope.code === "string" && /^[a-z][a-z0-9_]{0,63}$/.test(envelope.code)
    ? envelope.code
    : fallback.code;

  // The status-based text is intentionally used even when a server supplies a
  // message. Raw details can contain credentials, provider output, or input data.
  return new ApiError(fallback.message, status, body, code);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export class ApiError extends Error {
  readonly status: number;
  readonly body: unknown;
  readonly code: string;

  constructor(
    message: string,
    status: number,
    body: unknown,
    code: string = statusError(status).code,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
    this.code = code;
  }
}

export class ApiTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super("The request took longer than expected.");
    this.name = "ApiTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

export class ApiNetworkError extends Error {
  constructor() {
    super("The service could not be reached. Check your connection and try again.");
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
