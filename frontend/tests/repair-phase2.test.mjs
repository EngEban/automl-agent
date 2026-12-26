import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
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

const {
  ApiError,
  apiRequest,
  clearRefreshCoordinatorForTests,
  resolveCurrentAccessToken,
  setAuthCurrentTokenGetter,
} = await import("../src/lib/api/client.ts");
const { createPollLoop } = await import("../src/lib/polling.ts");
const { createAuthEpoch } = await import(
  "../src/features/auth/auth-session-state.ts"
);
const { hasOlderAgentMessages, mergeAgentMessages } = await import(
  "../src/features/agent-workspace/agent-message-state.ts"
);
const { openRunEventStream } = await import(
  "../src/features/agent-workspace/run-monitoring.ts"
);

class MemoryStorage {
  values = new Map();
  getItem(key) { return this.values.get(key) ?? null; }
  removeItem(key) { this.values.delete(key); }
  setItem(key, value) { this.values.set(key, value); }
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

function jwt(subject, exp) {
  const encode = (value) => Buffer.from(JSON.stringify(value))
    .toString("base64url");
  return `${encode({ alg: "none" })}.${encode({ sub: subject, exp })}.sig`;
}

// --- CR4-01 -------------------------------------------------------------

test("CR4-01: unkeyed POST replays after refresh instead of logging out", async () => {
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith("/auth/refresh")) {
      return response(200, JSON.stringify({ access_token: "fresh" }), {
        "Content-Type": "application/json",
      });
    }
    if (calls.filter((c) => c.url.endsWith("/runs/standard")).length === 1) {
      return response(401, "expired");
    }
    return response(202, JSON.stringify({ run_id: "r1" }), {
      "Content-Type": "application/json",
    });
  };
  const result = await apiRequest("/runs/standard", {
    method: "POST",
    token: "expired",
    body: { session_id: "s1" },
  });
  assert.equal(result.run_id, "r1");
  const posts = calls.filter((c) => c.url.endsWith("/runs/standard"));
  assert.equal(posts.length, 2);
  assert.equal(
    new Headers(posts[1].init.headers).get("Authorization"),
    "Bearer fresh",
  );
});

test("CR4-01: blocked refresh surfaces 503, session preserved", async () => {
  globalThis.fetch = async (url) => {
    if (String(url).endsWith("/auth/refresh")) return response(403, "csrf");
    return response(401, "expired");
  };
  await assert.rejects(
    () => apiRequest("/runs/standard", {
      method: "POST", token: "expired", body: {},
    }),
    (error) => error instanceof ApiError && error.status === 503
      && error.code === "session_refresh_unavailable",
  );
});

// --- CR4-05 -------------------------------------------------------------

test("CR4-05: only a fresher same-subject token is substituted", () => {
  const identity = jwt("user-1", 1000);
  const fresher = jwt("user-1", 2000);
  const otherUser = jwt("user-2", 3000);
  setAuthCurrentTokenGetter(() => fresher);
  assert.equal(resolveCurrentAccessToken(identity), fresher);
  setAuthCurrentTokenGetter(() => otherUser);
  assert.equal(resolveCurrentAccessToken(identity), identity);
  setAuthCurrentTokenGetter(() => fresher);
  assert.equal(resolveCurrentAccessToken("not-a-jwt"), "not-a-jwt");
  setAuthCurrentTokenGetter(() => identity);
  assert.equal(resolveCurrentAccessToken(fresher), fresher);
});

// --- CR4-03 -------------------------------------------------------------

test("CR4-03: epoch supersedes stale async completions", () => {
  const epoch = createAuthEpoch();
  const restore = epoch.begin();
  const login = epoch.begin();
  assert.equal(epoch.isCurrent(restore), false);
  assert.equal(epoch.isCurrent(login), true);
  epoch.begin(); // invalidation
  assert.equal(epoch.isCurrent(login), false);
});

// --- CR4-04 -------------------------------------------------------------

test("CR4-04: message windows merge without dropping older pages", () => {
  const message = (id, at) => ({
    id, role: "user", content: id, created_at: at,
  });
  const latest = [message("m3", "2026-01-03"), message("m4", "2026-01-04")];
  const older = [message("m1", "2026-01-01"), message("m2", "2026-01-02")];
  const merged = mergeAgentMessages(latest, older);
  assert.deepEqual(merged.map((m) => m.id), ["m1", "m2", "m3", "m4"]);
  const refreshed = mergeAgentMessages(merged, [
    message("m4", "2026-01-04"), message("m5", "2026-01-05"),
  ]);
  assert.deepEqual(
    refreshed.map((m) => m.id),
    ["m1", "m2", "m3", "m4", "m5"],
  );
  assert.equal(hasOlderAgentMessages(latest), false);
  assert.equal(
    hasOlderAgentMessages(Array.from({ length: 200 }, (_, i) => message(`x${i}`, "2026-01-01"))),
    true,
  );
});

// --- CR4-06 -------------------------------------------------------------

test("CR4-06: poll loop survives unchanged progress and transient errors", async () => {
  const timers = [];
  const delays = [];
  const setTimeoutFn = (callback, ms) => {
    delays.push(ms);
    const handle = { callback, cleared: false };
    timers.push(handle);
    return handle;
  };
  const clearTimeoutFn = (handle) => { handle.cleared = true; };
  const flush = async () => {
    const handle = timers.shift();
    assert.ok(handle, "expected a scheduled poll");
    handle.callback();
    await new Promise((resolveTick) => setImmediate(resolveTick));
    await new Promise((resolveTick) => setImmediate(resolveTick));
  };

  let attempts = 0;
  const errors = [];
  const loop = createPollLoop({
    intervalMs: 1000,
    maxConsecutiveErrors: 3,
    setTimeoutFn,
    clearTimeoutFn,
    run: async () => {
      attempts += 1;
      if (attempts === 2) throw new Error("transient");
      return attempts < 4; // unchanged progress, then terminal
    },
    onError: (error) => errors.push(error.message),
  });
  loop.start();
  await flush(); // attempt 1: unchanged, reschedules
  await flush(); // attempt 2: transient error, backs off
  await flush(); // attempt 3: recovered
  await flush(); // attempt 4: terminal
  assert.equal(attempts, 4);
  assert.deepEqual(errors, ["transient"]);
  assert.equal(loop.running, false);
  assert.ok(delays.includes(1000));
});

test("CR4-06: poll loop gives up after bounded consecutive errors", async () => {
  const timers = [];
  let attempts = 0;
  let gaveUp = false;
  const loop = createPollLoop({
    intervalMs: 100,
    maxConsecutiveErrors: 2,
    setTimeoutFn: (callback) => {
      const handle = { callback };
      timers.push(handle);
      return handle;
    },
    clearTimeoutFn: () => undefined,
    run: async () => {
      attempts += 1;
      throw new Error("down");
    },
    onGiveUp: () => { gaveUp = true; },
  });
  loop.start();
  for (let i = 0; i < 2; i += 1) {
    timers.shift().callback();
    await new Promise((resolveTick) => setImmediate(resolveTick));
    await new Promise((resolveTick) => setImmediate(resolveTick));
  }
  assert.equal(attempts, 2);
  assert.equal(gaveUp, true);
  assert.equal(loop.running, false);
});

// --- CR4-07 -------------------------------------------------------------

test("CR4-07: SSE blocked refresh is reconnectable, not a 401 logout", async () => {
  globalThis.fetch = async (url) => {
    if (String(url).endsWith("/auth/refresh")) return response(403, "csrf");
    return response(401, "expired");
  };
  await assert.rejects(
    () => openRunEventStream(
      "expired", "00000000-0000-4000-8000-000000000001", null,
      new AbortController().signal,
    ),
    (error) => error.status === undefined,
  );
});

test("CR4-07: SSE open succeeds after refresh with the fresh token", async () => {
  const authorizations = [];
  globalThis.fetch = async (url, init) => {
    if (String(url).endsWith("/auth/refresh")) {
      return response(200, JSON.stringify({ access_token: "fresh" }), {
        "Content-Type": "application/json",
      });
    }
    authorizations.push(new Headers(init.headers).get("Authorization"));
    if (authorizations.length === 1) return response(401, "expired");
    return response(200, "id: 1\ndata: {}\n\n", {
      "Content-Type": "text/event-stream",
    });
  };
  const stream = await openRunEventStream(
    "expired", "00000000-0000-4000-8000-000000000001", null,
    new AbortController().signal,
  );
  assert.equal(stream.status, 200);
  assert.deepEqual(authorizations, ["Bearer expired", "Bearer fresh"]);
  await stream.body.cancel();
});
