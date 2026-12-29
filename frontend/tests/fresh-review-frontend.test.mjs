import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

// Same @/ alias hook as audit-fe-mediums.test.mjs.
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
  authSubjectFromToken,
  authTokenIdentityMismatch,
} = await import("../src/features/auth/auth-session-state.ts");
const {
  assertItemsFields,
  assertNestedItemsFields,
  assertPageItems,
} = await import("../src/lib/api/response-validation.ts");
const { translate } = await import("../src/features/i18n/locale.ts");
const { loadDashboard } = await import(
  "../src/features/dashboard/dashboard-api.ts"
);

function tokenWithClaims(claims) {
  const encode = (value) =>
    Buffer.from(JSON.stringify(value)).toString("base64url");
  return `${encode({ alg: "none" })}.${encode(claims)}.sig`;
}

function source(relative) {
  return readFileSync(new URL(`../${relative}`, import.meta.url), "utf8");
}

test("F1: subject or sid change is an identity mismatch, opaque is not", () => {
  const mine = tokenWithClaims({ sub: "user-1", sid: "session-1" });
  assert.equal(authSubjectFromToken(mine), "user-1");
  assert.equal(
    authTokenIdentityMismatch(mine, tokenWithClaims({ sub: "user-1", sid: "session-1" })),
    false,
  );
  // Cross-tab account switch.
  assert.equal(
    authTokenIdentityMismatch(mine, tokenWithClaims({ sub: "user-2", sid: "session-2" })),
    true,
  );
  // Same account, re-login in another tab (new sid).
  assert.equal(
    authTokenIdentityMismatch(mine, tokenWithClaims({ sub: "user-1", sid: "session-2" })),
    true,
  );
  assert.equal(authTokenIdentityMismatch(mine, "opaque-token"), false);
  assert.equal(authTokenIdentityMismatch(null, mine), false);
});

test("F1: provider invalidates on mismatch and run stream refuses retry", () => {
  const provider = source("src/features/auth/auth-provider.tsx");
  assert.match(provider, /authTokenIdentityMismatch\(/);
  assert.match(provider, /invalidateConfirmedSession\(\);\s*\n\s*return false;/);
  const monitoring = source("src/features/agent-workspace/run-monitoring.ts");
  assert.match(monitoring, /authTokenIdentityMismatch\(token, refreshed\.access_token\)/);
});

test("F3: nested item fields are spot-validated", () => {
  assert.deepEqual(
    assertItemsFields([{ id: "a", name: "x" }], { id: "nonempty-string", name: "string" }),
    [{ id: "a", name: "x" }],
  );
  assert.throws(
    () => assertItemsFields([{ id: "a" }, "drifted"], { id: "nonempty-string" }),
    /./,
  );
  assert.throws(
    () => assertItemsFields([{ name: "no id" }], { id: "nonempty-string" }),
    /./,
  );
  assert.throws(
    () => assertPageItems(
      { items: [{ id: 7 }], total: 1 },
      { id: "nonempty-string" },
    ),
    /./,
  );
  assert.throws(
    () => assertNestedItemsFields(
      { total: 1, activity: [{ id: "a" }, null] },
      { total: "number", activity: "array" },
      { activity: { id: "nonempty-string" } },
    ),
    /./,
  );
});

test("F3: catalog, upload, rerun, notebook-handoff, register mode validate", () => {
  assert.match(source("src/features/agent-workspace/model-catalog-api.ts"), /assertItemsFields/);
  assert.match(source("src/features/dashboard/dashboard-api.ts"), /dataset_meta: "object"/);
  assert.match(source("src/features/runs/runs-history-api.ts"), /status_url: "string"/);
  const handoff = source("src/features/results/notebook-handoff-api.ts");
  assert.match(handoff, /authorization_url: "nonempty-string"/);
  assert.match(handoff, /revocation_unconfirmed: "boolean"/);
  assert.match(handoff, /url: "nonempty-string", provider: "string", reused: "boolean"/);
  assert.match(source("src/features/auth/register-form.tsx"), /mode: "nonempty-string"/);
  assert.match(source("src/features/auth/auth-provider.tsx"), /message: "nonempty-string"/);
});

test("F12: dashboard keeps the half that loaded (allSettled)", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url) =>
    String(url).includes("/dashboard/summary")
      ? new Response(JSON.stringify({ detail: "boom" }), {
          status: 500,
          headers: { "content-type": "application/json" },
        })
      : new Response(
          JSON.stringify([
            { id: "s1", name: "Data", status: "ready", created_at: "2026-01-01" },
          ]),
          { status: 200, headers: { "content-type": "application/json" } },
        );
  try {
    const result = await loadDashboard("token");
    assert.equal(result.sessions.length, 1);
    assert.equal(result.summary, null);
    assert.ok(result.partialError);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("F2/F6/F14: coarse-pointer inputs, font preload, themeColor array", () => {
  const css = source("src/app/globals.css");
  assert.match(css, /@media \(pointer: coarse\)/);
  assert.match(css, /font-size: 16px !important/);
  assert.match(css, /\.helper-copy \{[^}]*font-size: 12px/);
  const layout = source("src/app/layout.tsx");
  assert.equal((layout.match(/preload: false/g) ?? []).length, 3);
  assert.match(layout, /prefers-color-scheme: light/);
  assert.match(layout, /prefers-color-scheme: dark/);
  assert.match(layout, /og-melyron\.png/);
});

test("F5: workspace/auth noindex and PNG assets exist with real dimensions", () => {
  for (const file of [
    "src/app/workspace/layout.tsx",
    "src/app/login/page.tsx",
    "src/app/register/page.tsx",
  ]) {
    assert.match(source(file), /robots: \{ index: false, follow: false \}/, file);
  }
  const pngSize = (relative) => {
    const bytes = readFileSync(new URL(`../${relative}`, import.meta.url));
    assert.equal(bytes.subarray(1, 4).toString("ascii"), "PNG", relative);
    return [bytes.readUInt32BE(16), bytes.readUInt32BE(20)];
  };
  assert.deepEqual(pngSize("public/images/og-melyron.png"), [1200, 630]);
  assert.deepEqual(pngSize("public/assets/brand/icon-192.png"), [192, 192]);
  assert.deepEqual(pngSize("public/assets/brand/icon-512.png"), [512, 512]);
  assert.deepEqual(pngSize("public/assets/brand/icon-maskable-512.png"), [512, 512]);
  assert.match(source("src/app/manifest.ts"), /icon-maskable-512\.png/);
});

test("F4: shell/protected/error strings exist in Arabic and English", () => {
  for (const key of [
    "shell.appNavigation",
    "shell.primaryNavigation",
    "shell.breadcrumb",
    "shell.themePreference",
    "shell.closeNavigation",
    "common.closeDialog",
    "protected.unreachable",
    "protected.checkingSession",
    "error.title",
    "landing.navLabel",
  ]) {
    assert.ok(translate("en", key).length > 0, key);
    assert.match(translate("ar", key), /[\u0600-\u06FF]/, key);
  }
  const shell = source("src/components/layout/app-shell.tsx");
  assert.doesNotMatch(shell, /aria-label="(Application|Primary|Breadcrumb|Theme|Close|Open|Expand|Collapse)/);
  assert.match(shell, /dir="auto" className="bidi-isolate">\{accountLabel\}/);
  assert.doesNotMatch(source("src/features/auth/protected-route.tsx"), /We couldn/);
});

test("F7/F8/F11/F13: search keyboard+stale, skip fallback, reset cache, landing placeholder", () => {
  const search = source("src/features/search/global-search.tsx");
  assert.match(search, /ArrowDown/);
  assert.match(search, /aria-activedescendant/);
  assert.match(search, /requestRef\.current \+= 1/);
  assert.match(search, /setHits\(\[\]\);\n\s+setActiveIndex\(-1\);/);
  const localeProvider = source("src/features/i18n/locale-provider.tsx");
  assert.match(localeProvider, /getElementById\("main-content"\)/);
  assert.match(source("src/features/auth/protected-route.tsx"), /id="workspace-content"/);
  const login = source("src/features/auth/login-form.tsx");
  assert.match(login, /subscribeResetToken/);
  assert.match(login, /capturedResetTokenCache = undefined/);
  const landing = source("src/features/onboarding/landing-page.tsx");
  assert.match(landing, /authPending/);
  assert.match(landing, /aria-busy="true"/);
});
