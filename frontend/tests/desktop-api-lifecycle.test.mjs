import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

// Batch 07 (Frontend Runtime & API Lifecycle): root-cause fixes for
// CSRF stale-token shadowing, duplicate session-restore mints,
// polling that froze during a sidecar restart, a stale worker-health
// banner, an unbounded run-stream reconnect loop, and desktop
// transport copy that blamed the user's internet connection.

const root = new URL("../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, root), "utf8");

const {
  resolveCsrfToken,
  desktopAwareNetworkMessage,
  desktopAwareTimeoutMessage,
} = await import("../src/lib/runtime.ts");
const { createSingleFlight } = await import(
  "../src/features/auth/auth-session-state.ts"
);
const { shouldResetReconnectBudget, RECONNECT_BUDGET_RESET_MS } =
  await import("../src/lib/polling.ts");
const { ApiNetworkError, ApiTimeoutError } = await import(
  "../src/lib/api/errors.ts"
);

test("csrf: readable cookie wins over the in-memory copy (cross-tab rotation)", () => {
  // Web: another tab refreshed and rotated the cookie; the stored
  // copy is stale and must not shadow it (that 403'd every renewal).
  assert.equal(
    resolveCsrfToken("automl_csrf=fresh-token; other=1", "stale-token"),
    "fresh-token",
  );
  assert.equal(
    resolveCsrfToken("other=1; automl_csrf=a%20b", "stale-token"),
    "a b",
  );
});

test("csrf: in-memory copy is the desktop fallback when cookie is unreadable", () => {
  assert.equal(resolveCsrfToken("", "header-token"), "header-token");
  assert.equal(resolveCsrfToken(null, "header-token"), "header-token");
  assert.equal(resolveCsrfToken("other=1", "header-token"), "header-token");
  assert.equal(resolveCsrfToken("automl_csrf=", "header-token"), "header-token");
  assert.equal(resolveCsrfToken("", null), null);
  assert.equal(resolveCsrfToken(null, "  "), null);
});

test("client sends csrf via resolveCsrfToken, never stored-first", () => {
  const client = read("src/lib/api/client.ts");
  assert.match(client, /resolveCsrfToken\(document\.cookie, getCsrfToken\(\)\)/);
  assert.doesNotMatch(client, /const storedCsrf = getCsrfToken\(\)/);
});

test("session invalidation clears the in-memory csrf copy", () => {
  const provider = read("src/features/auth/auth-provider.tsx");
  assert.match(provider, /setCsrfToken\(null\)/);
});

test("restore is single-flight: concurrent callers share one mint", async () => {
  let calls = 0;
  const flight = createSingleFlight(async () => {
    calls += 1;
    await new Promise((resolve) => setTimeout(resolve, 10));
    return calls;
  });
  const [a, b, c] = await Promise.all([flight(), flight(), flight()]);
  assert.equal(calls, 1);
  assert.deepEqual([a, b, c], [1, 1, 1]);
  // After settling, the next call starts a fresh attempt.
  assert.equal(await flight(), 2);
  assert.equal(calls, 2);
});

test("single-flight propagates failure and recovers for the next call", async () => {
  let calls = 0;
  const flight = createSingleFlight(async () => {
    calls += 1;
    if (calls === 1) throw new Error("boom");
    return "ok";
  });
  await assert.rejects(flight(), /boom/);
  assert.equal(await flight(), "ok");
});

test("auth provider wires restore through createSingleFlight", () => {
  const provider = read("src/features/auth/auth-provider.tsx");
  assert.match(provider, /createSingleFlight\(restoreSessionOnce\)/);
  assert.match(provider, /const restoreSessionOnce = useCallback/);
});

test("desktop transport copy blames the local backend, not the connection", () => {
  assert.match(desktopAwareNetworkMessage(true), /local Melyron backend/);
  assert.doesNotMatch(desktopAwareNetworkMessage(true), /Check your connection/);
  assert.equal(
    desktopAwareNetworkMessage(false),
    "The service could not be reached. Check your connection and try again.",
  );
  assert.match(desktopAwareTimeoutMessage(true), /local Melyron backend/);
  assert.equal(
    desktopAwareTimeoutMessage(false),
    "The request took longer than expected.",
  );
  assert.match(new ApiNetworkError(true).message, /local Melyron backend/);
  assert.match(new ApiTimeoutError(1000, true).message, /local Melyron backend/);
  // Default (web/test) copy is unchanged.
  assert.match(new ApiNetworkError().message, /Check your connection/);
});

test("reconnect budget resets only after a sustained connection", () => {
  assert.equal(shouldResetReconnectBudget(0), false);
  assert.equal(shouldResetReconnectBudget(1000), false);
  assert.equal(shouldResetReconnectBudget(RECONNECT_BUDGET_RESET_MS - 1), false);
  assert.equal(shouldResetReconnectBudget(RECONNECT_BUDGET_RESET_MS), true);
  assert.equal(shouldResetReconnectBudget(10 * 60_000), true);
  assert.equal(shouldResetReconnectBudget(Number.NaN), false);
});

test("run monitor no longer resets reconnects on the first frame", () => {
  const monitor = read("src/features/agent-workspace/use-run-monitor.ts");
  assert.match(monitor, /shouldResetReconnectBudget\(Date\.now\(\) - connectedAt\)/);
  assert.doesNotMatch(monitor, /async \(frame\) => \{\s*reconnects = 0;/);
});

test("long-running polls outlast a sidecar restart and report give-up", () => {
  const image = read("src/features/image/image-panels.tsx");
  assert.match(image, /maxConsecutiveErrors: 40/);
  assert.match(image, /onGiveUp:/);
  assert.match(image, /live updates stopped/);

  const importStatus = read("src/features/datasets/import-job-status.tsx");
  assert.match(importStatus, /maxConsecutiveErrors: 30/);
  assert.match(importStatus, /onGiveUp:/);

  const reports = read("src/features/reports/reports-page.tsx");
  assert.match(reports, /maxConsecutiveErrors: 30/);

  const versions = read("src/features/datasets/dataset-versions-imports-panel.tsx");
  assert.match(versions, /maxConsecutiveErrors: 30/);
  assert.match(versions, /listDatasetImportJobs\(token, controller\.signal\)/);
  assert.match(versions, /onGiveUp:/);

  const benchmarkState = read(
    "src/features/agent-workspace/feature-selection-benchmark-state.ts",
  );
  assert.match(benchmarkState, /BENCHMARK_POLL_MAX_ERRORS = 30/);
  const benchmarkPanel = read(
    "src/features/agent-workspace/feature-selection-benchmark-panel.tsx",
  );
  assert.match(benchmarkPanel, /pollErrors >= BENCHMARK_POLL_MAX_ERRORS/);
  assert.match(benchmarkPanel, /Live status updates stopped/);
});

test("worker-health banner clears on failed probe and never overlaps", () => {
  const shell = read("src/components/layout/app-shell.tsx");
  assert.match(shell, /let inFlight = false;/);
  assert.match(shell, /if \(inFlight\) return;/);
  // Failed/non-ok probe clears the notice instead of leaving a
  // stale worker claim up through a backend restart.
  assert.match(shell, /if \(!response\.ok\) throw new Error/);
  assert.match(shell, /catch \{[\s\S]*?setNotice\(null\);/);
});

test("no feature code hardcodes an API origin (runtime adapter is the source)", () => {
  // Scope 1 audit guard: every request goes through client.ts /
  // getApiBaseUrl / desktopApiBaseUrl. The only absolute URLs in
  // feature code are user-facing external destinations (Colab /
  // Kaggle) and placeholders, never an API base.
  for (const rel of [
    "src/features/agent-workspace/run-monitoring.ts",
    "src/components/layout/app-shell.tsx",
  ]) {
    const source = read(rel);
    assert.doesNotMatch(source, /https?:\/\/(?!127\.0\.0\.1|localhost)[a-z0-9.-]+\/api\b/);
  }
  const monitoring = read("src/features/agent-workspace/run-monitoring.ts");
  assert.match(monitoring, /fetch\(`\$\{getApiBaseUrl\(\)\}\/runs\//);
});
