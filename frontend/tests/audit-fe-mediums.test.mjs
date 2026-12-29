import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

// Same @/ alias hook as repair-phase6-core.test.mjs.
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
  assertArray,
  assertFields,
  assertListLike,
  assertPage,
  assertRecord,
} = await import("../src/lib/api/response-validation.ts");
const { extractResetTokenFromUrl } = await import(
  "../src/features/auth/auth-recovery.ts"
);
const {
  authSessionIdFromToken,
  broadcastAuthSessionInvalidation,
  shouldApplyAuthSessionInvalidation,
} = await import("../src/features/auth/auth-session-state.ts");

function fakeJwt(payload) {
  const encode = (value) =>
    Buffer.from(JSON.stringify(value)).toString("base64url");
  return `${encode({ alg: "none" })}.${encode(payload)}.signature`;
}

// FE-M1: hero/agent robot is the identity video loop, OG is a
// tracked SVG, and no source references the removed webp files.
// Identity batch: page illustrations are the identity WebP set.
test("FE-M1: no missing webp references; OG and identity webp exist", () => {
  const root = new URL("../", import.meta.url);
  for (const rel of [
    "public/images/og-melyron.svg",
    "public/images/identity/datasets.webp",
    "public/images/identity/results-analytics.webp",
    "public/images/identity/reports.webp",
    "public/images/identity/ai-network.webp",
    "public/images/identity/workflow.webp",
    "public/images/identity/dataset-empty.webp",
    "src/components/shared/melyron-robot-video.tsx",
    "public/images/identity/melyron-robot-idle-loop.mp4",
    "public/images/identity/melyron-robot-poster.webp",
  ]) {
    assert.equal(existsSync(new URL(rel, root)), true, rel);
  }
  const layout = readFileSync(new URL("src/app/layout.tsx", root), "utf8");
  assert.match(layout, /\/images\/og-melyron\.png/); // FRESH-F5: PNG for scrapers
  assert.doesNotMatch(layout, /\.webp/);
  for (const rel of [
    "src/features/onboarding/landing-page.tsx",
    "src/features/agent-workspace/agent-workspace-page.tsx",
  ]) {
    const source = readFileSync(new URL(rel, root), "utf8");
    assert.match(source, /MelyronRobotVideo/);
    assert.doesNotMatch(source, /01-hero|03-ai-workspace/);
  }
});

// FE-M2: fragment preferred, legacy query accepted, both stripped,
// other parameters (next) preserved.
test("FE-M2: reset token extraction strips token, keeps next", () => {
  assert.deepEqual(
    extractResetTokenFromUrl("?next=%2Fworkspace", "#reset_token=abc"),
    { token: "abc", search: "?next=%2Fworkspace", hash: "" },
  );
  assert.deepEqual(
    extractResetTokenFromUrl("?reset_token=xyz&next=%2Fworkspace", ""),
    { token: "xyz", search: "?next=%2Fworkspace", hash: "" },
  );
  // Fragment wins over a stale query token; both are removed.
  assert.deepEqual(
    extractResetTokenFromUrl("?reset_token=old", "#reset_token=new"),
    { token: "new", search: "", hash: "" },
  );
  assert.deepEqual(extractResetTokenFromUrl("?next=%2F", ""), {
    token: null,
    search: "?next=%2F",
    hash: "",
  });
  assert.deepEqual(extractResetTokenFromUrl("?reset_token=", ""), {
    token: null,
    search: "",
    hash: "",
  });
});

test("FE-M2: login form reads token client-side, page never passes it", () => {
  const root = new URL("../", import.meta.url);
  const page = readFileSync(new URL("src/app/login/page.tsx", root), "utf8");
  assert.doesNotMatch(page, /params\.reset_token|resetToken=/);
  const form = readFileSync(
    new URL("src/features/auth/login-form.tsx", root),
    "utf8",
  );
  assert.match(form, /extractResetTokenFromUrl/);
  assert.match(form, /history\.replaceState/);
  assert.doesNotMatch(form, /router\.replace\("\/login"\)/);
});

// FE-M3: shallow-contract holes from the audit are closed.
test("FE-M3: validators reject {}, [null], Infinity, NaN, empty ids", () => {
  assert.throws(() => assertRecord({}));
  assert.throws(() => assertRecord([]));
  assert.deepEqual(assertRecord({ id: "x" }), { id: "x" });

  assert.throws(() => assertArray([null]));
  assert.throws(() => assertArray([{ id: 1 }, undefined]));
  assert.deepEqual(assertArray([]), []);
  assert.throws(() => assertListLike({ items: [null] }));
  assert.throws(() => assertListLike([null]));

  assert.throws(() => assertPage({ items: [], total: Infinity }));
  assert.throws(() => assertPage({ items: [], total: NaN }));
  assert.throws(() => assertPage({ items: [], total: -1 }));
  assert.throws(() => assertPage({ items: [], total: 1.5 }));
  assert.throws(() => assertPage({ items: [null], total: 1 }));
  assert.equal(assertPage({ items: [{ id: 1 }], total: 1 }).total, 1);

  assert.throws(() =>
    assertFields({ total: Infinity }, { total: "number" }));
  assert.throws(() => assertFields({ id: "" }, { id: "nonempty-string" }));
  assert.throws(() => assertFields({ rows: [null] }, { rows: "array" }));
  assert.deepEqual(
    assertFields({ id: "x", total: 2 }, { id: "nonempty-string", total: "number" }),
    { id: "x", total: 2 },
  );
});

test("FE-M3: empty refresh token is not accepted as a session", () => {
  const client = readFileSync(
    new URL("../src/lib/api/client.ts", import.meta.url),
    "utf8",
  );
  assert.match(client, /access_token\.trim\(\)\.length === 0/);
});

test("FE-M3: previously unvalidated high-value clients now validate", () => {
  const root = new URL("../", import.meta.url);
  const expectations = {
    "src/features/account/account-api.ts": 7,
    "src/features/settings/ai-providers/api.ts": 9,
    "src/features/agent-workspace/feature-selection-benchmark-api.ts": 5,
    "src/features/agent-workspace/feature-selection-recommendation-api.ts": 4,
    "src/features/agent-workspace/agent-api.ts": 11,
  };
  for (const [rel, minimum] of Object.entries(expectations)) {
    const source = readFileSync(new URL(rel, root), "utf8");
    const count = source.split("validateResponse").length - 1;
    assert.ok(count >= minimum, `${rel}: ${count} < ${minimum}`);
  }
});

// FE-M4: stale logout/invalidation must not kill a newer session.
test("FE-M4: sid extraction and invalidation targeting", () => {
  const oldToken = fakeJwt({ sub: "u1", sid: "session-old" });
  const newToken = fakeJwt({ sub: "u1", sid: "session-new" });
  assert.equal(authSessionIdFromToken(oldToken), "session-old");
  assert.equal(authSessionIdFromToken("not-a-jwt"), null);
  assert.equal(authSessionIdFromToken(null), null);
  assert.equal(authSessionIdFromToken(fakeJwt({ sub: "u1" })), null);

  const stale = { type: "session-invalidated", sessionId: "session-old" };
  assert.equal(shouldApplyAuthSessionInvalidation(stale, newToken), false);
  assert.equal(shouldApplyAuthSessionInvalidation(stale, oldToken), true);
  // Legacy untagged broadcast and unknown current sid keep old behaviour.
  assert.equal(
    shouldApplyAuthSessionInvalidation({ type: "session-invalidated" }, newToken),
    true,
  );
  assert.equal(shouldApplyAuthSessionInvalidation(stale, null), true);
  assert.equal(shouldApplyAuthSessionInvalidation({ type: "x" }, newToken), false);
});

test("FE-M4: broadcast carries the invalidated sid; logout is epoch-guarded", () => {
  const sent = [];
  broadcastAuthSessionInvalidation(
    () => ({ postMessage: (m) => sent.push(m), close: () => {} }),
    "session-old",
  );
  assert.deepEqual(sent, [
    { type: "session-invalidated", sessionId: "session-old" },
  ]);

  const provider = readFileSync(
    new URL("../src/features/auth/auth-provider.tsx", import.meta.url),
    "utf8",
  );
  assert.match(provider, /const epoch = epochRef\.current\.current\(\);\n    const stillCurrent/);
  assert.match(provider, /if \(stillCurrent\(\)\) invalidateConfirmedSession\(\)/);
  assert.match(provider, /shouldApplyAuthSessionInvalidation/);
});
