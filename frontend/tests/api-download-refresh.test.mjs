import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const sourceDirectory = fileURLToPath(new URL("../src/", import.meta.url));
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (!specifier.startsWith("@/")) return nextResolve(specifier, context);
    return {
      url: pathToFileURL(resolve(sourceDirectory, `${specifier.slice(2)}.ts`)).href,
      shortCircuit: true,
    };
  },
});

const {
  ApiError,
  apiDownloadFile,
  apiRequest,
  clearRefreshCoordinatorForTests,
  refreshApiSession,
} = await import("../src/lib/api/client.ts");

class MemoryStorage {
  values = new Map();

  getItem(key) {
    return this.values.get(key) ?? null;
  }

  removeItem(key) {
    this.values.delete(key);
  }

  setItem(key, value) {
    this.values.set(key, value);
  }
}

let originalFetch;
let originalWindow;
let originalNavigator;

beforeEach(() => {
  clearRefreshCoordinatorForTests();
  originalFetch = globalThis.fetch;
  originalWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  originalNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: { localStorage: new MemoryStorage() },
  });
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      locks: {
        request: async (_name, _options, callback) => callback({ mode: "exclusive" }),
      },
    },
  });
});

afterEach(() => {
  clearRefreshCoordinatorForTests();
  globalThis.fetch = originalFetch;
  if (originalWindow) Object.defineProperty(globalThis, "window", originalWindow);
  else delete globalThis.window;
  if (originalNavigator) Object.defineProperty(globalThis, "navigator", originalNavigator);
  else delete globalThis.navigator;
});

function response(status, body = "", headers = {}) {
  return new Response(body, { status, headers });
}

function refreshedSession(accessToken = "fresh-token") {
  return response(200, JSON.stringify({ access_token: accessToken }), {
    "Content-Type": "application/json",
  });
}

function assertApiStatus(status) {
  return (error) => error instanceof ApiError && error.status === status;
}

test("download succeeds without refreshing the session", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    return response(200, "csv contents", {
      "Content-Type": "text/csv",
      "Content-Disposition": "attachment; filename=direct.csv",
    });
  };

  const file = await apiDownloadFile("/artifacts/42/export.csv?format=raw", { token: "old-token" });

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "http://localhost:8100/api/artifacts/42/export.csv?format=raw");
  assert.equal(new Headers(calls[0].init.headers).get("Authorization"), "Bearer old-token");
  assert.equal(calls[0].init.credentials, "include");
  assert.equal(new Headers(calls[0].init.headers).get("Accept"), "application/octet-stream");
  assert.equal(file.filename, "direct.csv");
  assert.equal(file.blob.type, "text/csv");
  assert.equal(await file.blob.text(), "csv contents");
});

test("a 401 refreshes once, retries with a fresh request, and preserves the file", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    if (calls.length === 1) return response(401, "expired");
    if (calls.length === 2) return refreshedSession("renewed-token");
    return response(200, "report bytes", {
      "Content-Type": "application/pdf",
      "Content-Disposition": "attachment; filename*=UTF-8''monthly%20report.pdf",
    });
  };

  const file = await apiDownloadFile("/artifacts/session/report?run_id=run-1", { token: "expired-token" });

  assert.equal(calls.length, 3);
  assert.equal(calls[0].url, calls[2].url);
  assert.equal(new Headers(calls[0].init.headers).get("Authorization"), "Bearer expired-token");
  assert.equal(new Headers(calls[2].init.headers).get("Authorization"), "Bearer renewed-token");
  assert.notEqual(calls[0].init, calls[2].init);
  assert.equal(file.filename, "monthly report.pdf");
  assert.equal(file.blob.type, "application/pdf");
  assert.equal(await file.blob.text(), "report bytes");
});

test("CR4-01: an unavailable refresh surfaces retryable 503, not a logout 401", async () => {
  let calls = 0;
  globalThis.fetch = async () => {
    calls += 1;
    return calls === 1 ? response(401, "expired") : response(503, "refresh unavailable");
  };

  await assert.rejects(
    () => apiDownloadFile("/reports/latest", { token: "expired-token" }),
    assertApiStatus(503),
  );
  assert.equal(calls, 2);
});

test("a second 401 is returned and does not start another refresh", async () => {
  let calls = 0;
  globalThis.fetch = async () => {
    calls += 1;
    if (calls === 1 || calls === 3) return response(401, "expired");
    return refreshedSession("renewed-token");
  };

  await assert.rejects(
    () => apiDownloadFile("/models/7/download", { token: "expired-token" }),
    assertApiStatus(401),
  );
  assert.equal(calls, 3);
});

test("a 403 does not trigger session refresh", async () => {
  let calls = 0;
  globalThis.fetch = async () => {
    calls += 1;
    return response(403, "forbidden");
  };

  await assert.rejects(
    () => apiDownloadFile("/models/7/download", { token: "active-token" }),
    assertApiStatus(403),
  );
  assert.equal(calls, 1);
});

test("concurrent downloads share one refresh and each retry once", async () => {
  let refreshCalls = 0;
  let releaseRefresh;
  let signalRefreshStarted;
  const refreshStarted = new Promise((resolveStarted) => { signalRefreshStarted = resolveStarted; });
  const refreshGate = new Promise((resolveRefresh) => { releaseRefresh = resolveRefresh; });
  const attempts = new Map();
  const calls = [];

  globalThis.fetch = async (url, init) => {
    const requestUrl = String(url);
    calls.push({ url: requestUrl, init });
    if (requestUrl.endsWith("/auth/refresh")) {
      refreshCalls += 1;
      signalRefreshStarted();
      await refreshGate;
      return refreshedSession("shared-renewed-token");
    }

    const count = (attempts.get(requestUrl) ?? 0) + 1;
    attempts.set(requestUrl, count);
    if (count === 1) return response(401, "expired");
    return response(200, `${requestUrl} bytes`, {
      "Content-Type": "application/octet-stream",
      "Content-Disposition": "attachment; filename=shared.bin",
    });
  };

  const downloads = Promise.all([
    apiDownloadFile("/artifacts/first", { token: "expired-token" }),
    apiDownloadFile("/artifacts/second", { token: "expired-token" }),
  ]);
  await refreshStarted;
  assert.equal(refreshCalls, 1);
  releaseRefresh();

  const files = await downloads;
  assert.equal(refreshCalls, 1);
  assert.equal(calls.length, 5);
  assert.deepEqual(files.map((file) => file.filename), ["shared.bin", "shared.bin"]);
  assert.deepEqual(await Promise.all(files.map((file) => file.blob.text())), [
    "http://localhost:8100/api/artifacts/first bytes",
    "http://localhost:8100/api/artifacts/second bytes",
  ]);
  const retryCalls = calls.filter(({ init }) =>
    new Headers(init.headers).get("Authorization") === "Bearer shared-renewed-token");
  assert.equal(retryCalls.length, 2);
});

test("CR4-02: explicit token wins after a refresh; tokenless requests send no bearer", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith("/auth/refresh")) return refreshedSession("user-a-token");
    return response(200, JSON.stringify({ ok: true }), {
      "Content-Type": "application/json",
    });
  };

  const refreshed = await refreshApiSession();
  assert.equal(refreshed.status, "authenticated");

  // A request carrying a different explicit token must use that token,
  // never the previously refreshed one.
  await apiRequest("/auth/me", { token: "user-b-token" });
  assert.equal(
    new Headers(calls.at(-1).init.headers).get("Authorization"),
    "Bearer user-b-token",
  );

  // Public auth requests (no token) must not inherit a stale bearer.
  await apiRequest("/auth/login", { method: "POST", body: { email: "b@example.test" } });
  assert.equal(new Headers(calls.at(-1).init.headers).get("Authorization"), null);
});

function jwtForSubject(subject, expiresAtSeconds = 4_102_444_800) {
  const encode = (value) => Buffer.from(JSON.stringify(value)).toString("base64url");
  return `${encode({ alg: "HS256", typ: "JWT" })}.${encode({ sub: subject, exp: expiresAtSeconds })}.signature`;
}

test("Gate 4: a refresh for a different account never retries the download", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith("/auth/refresh")) {
      return refreshedSession(jwtForSubject("user-b"));
    }
    return response(401, "expired");
  };

  await assert.rejects(
    () => apiDownloadFile("/auth/account/export", { token: jwtForSubject("user-a", 1) }),
    assertApiStatus(401),
  );
  // Initial download + refresh only: no retry carrying user-b's token,
  // which would have returned user-b's account export to user-a's click.
  assert.equal(calls.length, 2);
});

test("Gate 4: a refresh for the same account still retries the download", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith("/auth/refresh")) {
      return refreshedSession(jwtForSubject("user-a"));
    }
    if (calls.length === 1) return response(401, "expired");
    return response(200, "own export", { "Content-Type": "application/json" });
  };

  const file = await apiDownloadFile("/auth/account/export", {
    token: jwtForSubject("user-a", 1),
  });
  assert.equal(await file.blob.text(), "own export");
  assert.equal(calls.length, 3);
});

test("Gate 4: a refresh for a different account never retries an API request", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith("/auth/refresh")) {
      return refreshedSession(jwtForSubject("user-b"));
    }
    return response(401, JSON.stringify({ detail: "expired" }), {
      "Content-Type": "application/json",
    });
  };

  await assert.rejects(
    () => apiRequest("/sessions", { token: jwtForSubject("user-a", 1) }),
    assertApiStatus(401),
  );
  assert.equal(calls.length, 2);
});
