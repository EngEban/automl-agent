import assert from "node:assert/strict";
import test from "node:test";

import {
  ApiCancelledError,
  ApiNetworkError,
  ApiResponseError,
  ApiTimeoutError,
  isApiCancelled,
  normalizeApiError,
  normalizeTransportError,
} from "../src/lib/api/errors.ts";
import { canRetryAfterAuthRefresh } from "../src/lib/api/request-policy.ts";

test("API errors use status-based safe messages instead of raw server detail", () => {
  const error = normalizeApiError(500, {
    detail: "provider token=top-secret",
    error: { code: "internal_error", message: "provider token=top-secret" },
  });

  assert.equal(error.status, 500);
  assert.equal(error.code, "internal_error");
  assert.equal(error.message, "The request could not be completed. Please try again.");
  assert.equal(error.message.includes("top-secret"), false);
});

test("timeout, network, and cancellation errors have distinct names", () => {
  const options = { timeoutMs: 12_000, didTimeout: false, wasCancelled: false };
  assert.equal(normalizeTransportError(new TypeError(), options).name, "ApiNetworkError");
  assert.equal(normalizeTransportError(new SyntaxError(), options).name, "ApiResponseError");
  assert.equal(normalizeTransportError(new Error(), { ...options, wasCancelled: true }).name, "ApiCancelledError");
  assert.equal(normalizeTransportError(new Error(), { ...options, didTimeout: true }).name, "ApiTimeoutError");
  assert.equal(new ApiTimeoutError(12_000).timeoutMs, 12_000);
  assert.equal(new ApiNetworkError().name, "ApiNetworkError");
  assert.equal(new ApiCancelledError().name, "ApiCancelledError");
  assert.equal(new ApiResponseError().name, "ApiResponseError");
  assert.equal(isApiCancelled(new ApiCancelledError()), true);
  assert.equal(isApiCancelled(new ApiNetworkError()), false);
  assert.equal(isApiCancelled(new ApiTimeoutError(12_000)), false);
});

test("CR4-01: auth refresh replays any request rejected before its handler", () => {
  assert.equal(canRetryAfterAuthRefresh("GET", new Headers()), true);
  assert.equal(canRetryAfterAuthRefresh("HEAD", new Headers()), true);
  // Unkeyed writes replay too: a 401 from the auth layer means the
  // handler never ran, so there is no side effect to duplicate.
  assert.equal(canRetryAfterAuthRefresh("POST", new Headers()), true);
  assert.equal(canRetryAfterAuthRefresh("DELETE", new Headers()), true);

  const keyed = new Headers({ "Idempotency-Key": "run-123" });
  assert.equal(canRetryAfterAuthRefresh("POST", keyed), true);
});
