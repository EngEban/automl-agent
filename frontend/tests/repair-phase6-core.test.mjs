import assert from "node:assert/strict";
import { test } from "node:test";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const sourceDirectory = fileURLToPath(new URL("../src/", import.meta.url));
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith("./") || specifier.startsWith("../")) {
      if (!/\.(ts|tsx|mjs|js|json)$/.test(specifier)) {
        return nextResolve(`${specifier}.ts`, context);
      }
      return nextResolve(specifier, context);
    }
    if (!specifier.startsWith("@/")) return nextResolve(specifier, context);
    return {
      url: pathToFileURL(resolve(sourceDirectory, `${specifier.slice(2)}.ts`)).href,
      shortCircuit: true,
    };
  },
});

const { normalizeApiError, parseRetryAfter, extractFieldErrors, apiErrorMessage, ApiError } =
  await import("../src/lib/api/errors.ts");
const { resolveApiBaseUrl, apiRequest, apiDownloadFile } =
  await import("../src/lib/api/client.ts");
const { assertListLike, assertFields, assertPage } =
  await import("../src/lib/api/response-validation.ts");
const { isValidEmail, validatePassword, validateImageBatch } =
  await import("../src/lib/validation.ts");
const { createIntentKey, payloadFingerprint } =
  await import("../src/lib/idempotency.ts");
const { truncateFilename, saveBlobAsDownload, OBJECT_URL_REVOKE_DELAY_MS } =
  await import("../src/lib/download.ts");
const { createMutationGuard, mutationIdentity } =
  await import("../src/lib/mutation-identity.ts");
const { safeAuthDestination } =
  await import("../src/features/auth/auth-destination.ts");
const { authErrorMessage } = await import("../src/features/auth/auth-utils.ts");
const { isSafeNotebookHandoffUrl } =
  await import("../src/features/results/notebook-handoff-state.ts");
const { verificationAction, shouldReverify } =
  await import("../src/features/auth/protected-route-state.ts");
const { readPendingUpload, ensurePendingUpload, PENDING_UPLOAD_TTL_MS } =
  await import("../src/features/dashboard/upload-operation.ts");

test("CR4-10: 422 field errors, Retry-After and request-id survive normalization", () => {
  const error = normalizeApiError(422, {
    detail: [
      { loc: ["body", "email"], msg: "Enter a valid email address.", type: "value_error", input: "secret" },
      { loc: ["body", "password"], msg: "The value is too short.", type: "string_too_short" },
    ],
    error: { code: "validation_error" },
    leaked: "must not be retained",
  }, { requestId: "req-123" });
  assert.deepEqual(error.fieldErrorMap(), {
    email: "Enter a valid email address.",
    password: "The value is too short.",
  });
  assert.equal(error.requestId, "req-123");
  assert.equal(JSON.stringify(error.body).includes("secret"), false);
  assert.equal(JSON.stringify(error.body).includes("leaked"), false);

  const limited = normalizeApiError(429, {}, { retryAfterSeconds: parseRetryAfter("45") });
  assert.match(limited.message, /wait 45 seconds/);
  assert.equal(parseRetryAfter(null), null);
  assert.deepEqual(extractFieldErrors({ detail: "nope" }), []);
});

test("CR4-18: production API base must be https except loopback", () => {
  assert.throws(() => resolveApiBaseUrl("http://api.example.com", "production"), /https/);
  assert.equal(resolveApiBaseUrl("http://localhost:8100", "production"), "http://localhost:8100/api");
  assert.equal(resolveApiBaseUrl("https://api.example.com", "production"), "https://api.example.com/api");
  assert.equal(resolveApiBaseUrl("http://api.example.com", "development"), "http://api.example.com/api");
});

test("CR4-09: empty/non-JSON/misshapen 200 is a recoverable response error", async () => {
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async () => new Response("", { status: 200, headers: { "Content-Type": "application/json" } });
    await assert.rejects(() => apiRequest("/sessions"), /invalid response/);
    globalThis.fetch = async () => new Response("<html>oops</html>", { status: 200, headers: { "Content-Type": "text/html" } });
    await assert.rejects(() => apiRequest("/sessions"), /invalid response/);
    globalThis.fetch = async () => Response.json({ unexpected: true });
    await assert.rejects(
      () => apiRequest("/sessions", { validateResponse: (value) => assertListLike(value) }),
      /invalid response/,
    );
    globalThis.fetch = async () => Response.json([{ id: "1" }]);
    assert.deepEqual(
      await apiRequest("/sessions", { validateResponse: (value) => assertListLike(value) }),
      [{ id: "1" }],
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
  assert.throws(() => assertFields({ id: 3 }, { id: "string" }), /invalid response/);
  assert.deepEqual(assertFields({ id: "x" }, { id: "string" }), { id: "x" });
});

test("CR4-19: downloads are size-capped and filenames keep their extension", async () => {
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async () => new Response("x".repeat(100), {
      status: 200,
      headers: { "Content-Length": "100", "Content-Disposition": 'attachment; filename="model.onnx"' },
    });
    await assert.rejects(
      () => apiDownloadFile("/models/1/download", { token: "t", maxBytes: 10 }),
      (error) => error.status === 413 && error.code === "download_too_large",
    );
    const file = await apiDownloadFile("/models/1/download", { token: "t", maxBytes: 1000 });
    assert.equal(file.filename, "model.onnx");
    assert.equal(file.blob.size, 100);
  } finally {
    globalThis.fetch = originalFetch;
  }
  const long = `${"a".repeat(200)}.onnx`;
  assert.equal(truncateFilename(long).length, 180);
  assert.ok(truncateFilename(long).endsWith(".onnx"));

  let revokedAfter = null;
  let revokedUrl = null;
  const anchor = { href: "", download: "", click() {}, remove() {} };
  saveBlobAsDownload(new Blob(["x"]), "report.pdf", {
    createObjectURL: () => "blob:fake",
    revokeObjectURL: (url) => { revokedUrl = url; },
    setTimeoutFn: (callback, ms) => { revokedAfter = ms; callback(); },
    documentRef: { createElement: () => anchor, body: { appendChild() {} } },
  });
  assert.equal(revokedAfter, OBJECT_URL_REVOKE_DELAY_MS);
  assert.ok(revokedAfter >= 1000);
  assert.equal(revokedUrl, "blob:fake");
});

test("CR4-14: password byte limit, unicode email, image batch limits", () => {
  assert.equal(validatePassword("short"), "Use at least 8 characters.");
  assert.match(validatePassword("é".repeat(40)), /72 bytes/); // 80 UTF-8 bytes
  assert.equal(validatePassword("correct horse"), null);
  assert.equal(isValidEmail("user@münchen.example"), true);
  assert.equal(isValidEmail("user+tag@example.co.uk"), true);
  assert.equal(isValidEmail("user@example"), false);
  assert.equal(isValidEmail("user..x@example.com"), false);
  assert.match(validateImageBatch(Array.from({ length: 33 }, (_, i) => ({ name: `${i}.png`, size: 1 }))), /at most 32/);
  assert.match(validateImageBatch([{ name: "big.png", size: 26 * 1024 * 1024 }]), /larger than 10 MB/);
  assert.equal(validateImageBatch([{ name: "ok.png", size: 100 }]), null);
});

test("CR4-11: intent key is stable across retries, rotates on change/confirm", () => {
  let counter = 0;
  const intent = createIntentKey(() => `key-${++counter}`);
  const fingerprint = payloadFingerprint({ b: 1, a: [1, 2] });
  assert.equal(fingerprint, payloadFingerprint({ a: [1, 2], b: 1 }));
  assert.equal(intent.keyFor(fingerprint), "key-1");
  assert.equal(intent.keyFor(fingerprint), "key-1"); // manual retry after timeout
  assert.equal(intent.keyFor(payloadFingerprint({ a: [1, 3], b: 1 })), "key-2");
  intent.confirm();
  assert.equal(intent.keyFor(fingerprint), "key-3");
});

test("CR4-22: mutation guard drops late results for a previous context", () => {
  const guard = createMutationGuard();
  const first = guard.begin(mutationIdentity("user-1", "model-a"));
  assert.equal(guard.isCurrent(first, mutationIdentity("user-1", "model-a")), true);
  const second = guard.begin(mutationIdentity("user-1", "model-b"));
  assert.equal(guard.isCurrent(first), false);
  assert.equal(guard.isCurrent(second, mutationIdentity("user-1", "model-a")), false);
  guard.invalidate();
  assert.equal(guard.isCurrent(second), false);
});

test("CR4-27: post-login destination allowlist strips sensitive params", () => {
  assert.equal(safeAuthDestination("/design-preview"), "/workspace");
  assert.equal(safeAuthDestination("/workspace/results?session_id=abc&token=sekret"), "/workspace/results?session_id=abc");
  assert.equal(safeAuthDestination("//evil.example/workspace"), "/workspace");
  assert.equal(safeAuthDestination("/workspace"), "/workspace");
});

test("CR4-26: auth messages branch on stable codes, not bare status", () => {
  const duplicate = normalizeApiError(400, {
    detail: "Email already registered",
    error: { code: "email_already_registered" },
  });
  assert.match(authErrorMessage(duplicate, "register"), /already exists/);
  const other400 = normalizeApiError(400, { detail: "Something else", error: { code: "bad_request" } });
  assert.doesNotMatch(authErrorMessage(other400, "register"), /already exists/);
  const deactivated = normalizeApiError(403, {
    detail: "This account has been deactivated",
    error: { code: "account_deactivated" },
  });
  assert.match(authErrorMessage(deactivated, "login"), /deactivated/);
  const blocked = normalizeApiError(403, { detail: "Invalid CSRF token", error: { code: "permission_denied" } });
  assert.doesNotMatch(authErrorMessage(blocked, "login"), /verify your email/);
});

test("CR4-20: notebook/Google URLs are host-allowlisted per purpose", () => {
  assert.equal(isSafeNotebookHandoffUrl("https://colab.research.google.com/drive/x", "colab"), true);
  assert.equal(isSafeNotebookHandoffUrl("https://www.kaggle.com/code/u/n", "kaggle"), true);
  assert.equal(isSafeNotebookHandoffUrl("https://accounts.google.com/o/oauth2/v2/auth?x=1", "google-auth"), true);
  assert.equal(isSafeNotebookHandoffUrl("https://evil.example/phish", "colab"), false);
  assert.equal(isSafeNotebookHandoffUrl("https://colab.research.google.com.evil.example/", "colab"), false);
  assert.equal(isSafeNotebookHandoffUrl("https://www.kaggle.com/code/u/n", "colab"), false);
  assert.equal(isSafeNotebookHandoffUrl("https://accounts.google.com@evil.example/", "google-auth"), false);
});

test("CR4-08: only definitive invalid redirects to login; reverify is throttled", () => {
  assert.equal(verificationAction("verified"), "render");
  assert.equal(verificationAction("invalid"), "redirect-login");
  assert.equal(verificationAction("unavailable"), "show-retry");
  assert.equal(shouldReverify(null, 1000), true);
  assert.equal(shouldReverify(1000, 30_000), false);
  assert.equal(shouldReverify(1000, 1000 + 61_000), true);
});

test("CR4-13: pending upload metadata expires", () => {
  const values = new Map();
  const storage = {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: (key) => values.delete(key),
  };
  const selection = { fileName: "a.csv", fileSize: 1, fileLastModified: 1, name: "A", targetColumn: "y" };
  const operation = ensurePendingUpload(storage, "user-1", selection,
    () => "11111111-1111-4111-8111-111111111111");
  assert.ok(operation.savedAtMs > 0);
  assert.equal(readPendingUpload(storage, "user-1", operation.savedAtMs + 1000).idempotencyKey, operation.idempotencyKey);
  assert.equal(readPendingUpload(storage, "user-1", operation.savedAtMs + PENDING_UPLOAD_TTL_MS + 1), null);
  assert.equal(values.size, 0);
});

const { withIntentKey, clearIntentKeysForTests, isUncertainOutcome } =
  await import("../src/lib/idempotency.ts");
const { uploadTimeoutMs } = await import("../src/features/dashboard/upload-operation.ts");

test("CR4-11: uncertain retry reuses key; success/definitive 4xx rotates", async () => {
  clearIntentKeysForTests();
  let counter = 0;
  const createKey = () => `intent-${++counter}`;
  const seen = [];
  const timeout = Object.assign(new Error("t"), { name: "ApiTimeoutError" });
  await assert.rejects(() => withIntentKey("op", "fp", async (key) => {
    seen.push(key); throw timeout;
  }, createKey));
  const result = await withIntentKey("op", "fp", async (key) => {
    seen.push(key); return "done";
  }, createKey);
  assert.equal(result, "done");
  assert.deepEqual(seen, ["intent-1", "intent-1"]);
  // After confirmed success a deliberate repeat is a new operation.
  await withIntentKey("op", "fp", async (key) => { seen.push(key); }, createKey);
  assert.equal(seen[2], "intent-2");
  // Definitive 422 clears; 503 keeps.
  const bad = Object.assign(new Error("v"), { name: "ApiError", status: 422 });
  await assert.rejects(() => withIntentKey("op2", "fp", async () => { throw bad; }, createKey));
  assert.equal(isUncertainOutcome(bad), false);
  assert.equal(isUncertainOutcome(Object.assign(new Error("x"), { name: "ApiError", status: 503 })), true);
  assert.equal(isUncertainOutcome(timeout), true);
});

test("CR4-12: upload timeout scales with size", () => {
  assert.equal(uploadTimeoutMs(0), 120_000);
  assert.ok(uploadTimeoutMs(200 * 1024 * 1024) > 800_000);
  assert.equal(uploadTimeoutMs(10 * 1024 * 1024 * 1024), 30 * 60 * 1000);
});

const { buildRunsHistoryQuery } =
  await import("../src/features/runs/runs-history-state.ts");
const { dashboardGreeting, dashboardWeeklyActivity } =
  await import("../src/features/dashboard/dashboard-state.ts");

test("CR4-09/24: page validator and shared error message with request-id", () => {
  assert.equal(assertPage({ items: [], total: 0 }).total, 0);
  assert.throws(() => assertPage({ items: [] }));
  assert.throws(() => assertPage([{ id: 1 }]));
  const err = new ApiError("boom", 500, null, "internal_error", { requestId: "req-9" });
  assert.match(apiErrorMessage(err, "fallback"), /request req-9/);
  assert.equal(apiErrorMessage(new Error("raw"), "fallback"), "fallback");
});

test("CR4-28: runs date bounds carry the local UTC offset", () => {
  const query = buildRunsHistoryQuery({
    page: 1, pageSize: 25, status: "", dateFrom: "2026-01-01", dateTo: "",
    search: "", sortBy: "created_at", sortOrder: "desc",
  });
  const params = new URLSearchParams(query);
  assert.equal(params.get("date_from"), "2026-01-01");
  assert.equal(
    params.get("tz_offset_minutes"),
    String(-new Date().getTimezoneOffset()),
  );
  const noDates = buildRunsHistoryQuery({
    page: 1, pageSize: 25, status: "", dateFrom: "", dateTo: "",
    search: "", sortBy: "created_at", sortOrder: "desc",
  });
  assert.equal(new URLSearchParams(noDates).get("tz_offset_minutes"), null);
});

test("CR4-23: dashboard greeting/weekly helpers are wired, boundaries hold", () => {
  assert.equal(dashboardGreeting(9), "Good morning");
  assert.equal(dashboardGreeting(20), "Good evening");
  const buckets = dashboardWeeklyActivity([], new Date(2026, 0, 7, 12));
  assert.equal(buckets.length, 7);
  assert.ok(buckets.every((bucket) => bucket.value === 0));
});
