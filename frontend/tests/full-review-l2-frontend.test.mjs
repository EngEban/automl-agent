import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

// Same @/ alias hook as full-review-h3-frontend.test.mjs.
const sourceDirectory = fileURLToPath(new URL("../src/", import.meta.url));
const rootDirectory = fileURLToPath(new URL("../", import.meta.url));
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

const read = (path) => readFileSync(join(rootDirectory, path), "utf8");
const { latestAgentAnnouncement } = await import(
  "../src/features/agent-workspace/agent-message-state.ts"
);
const { validSupportEmail } = await import("../src/lib/validation.ts");
const { registrationModeFromError, authErrorMessage } = await import(
  "../src/features/auth/auth-utils.ts"
);
const { readComparisonRows, sortComparisonRows, metricLabel } = await import(
  "../src/features/results/results-helpers.ts"
);

// --- FE-20: announce newest only -------------------------------------------

test("FE-20: announcement carries only the newest unseen message", () => {
  const messages = [
    { id: "1", role: "user", content: "hi", created_at: "2026-01-01T00:00:00Z" },
    { id: "2", role: "assistant", content: "hello", created_at: "2026-01-01T00:00:01Z" },
  ];
  // First render / history load: nothing announced.
  assert.equal(latestAgentAnnouncement(messages, undefined), null);
  // Already announced: nothing new.
  assert.equal(latestAgentAnnouncement(messages, "2"), null);
  const next = latestAgentAnnouncement(
    [...messages, { id: "3", role: "assistant", content: "done", created_at: "2026-01-01T00:00:02Z" }],
    "2",
  );
  assert.deepEqual(next, { id: "3", text: "Agent: done" });
});

test("FE-20: message list is a log with a separate status region", () => {
  const source = read("src/features/agent-workspace/agent-message-list.tsx");
  assert.match(source, /role="log"/);
  assert.match(source, /role="status"/);
  assert.doesNotMatch(source, /className="agent-message-list" aria-live="polite"/);
});

// --- FE-21 / FE-27: support copy + mailto validation ------------------------

test("FE-27: support email rejects mailto injection", () => {
  assert.equal(validSupportEmail("support@example.com"), "support@example.com");
  assert.equal(validSupportEmail(" support@example.com "), "support@example.com");
  assert.equal(validSupportEmail("a?subject=x@example.com"), null);
  assert.equal(validSupportEmail("a&body=x@example.com"), null);
  assert.equal(validSupportEmail("not-an-email"), null);
  assert.equal(validSupportEmail(""), null);
  assert.equal(validSupportEmail(undefined), null);
});

test("FE-21: copy failure is surfaced and state resets", () => {
  const source = read("src/features/legal/legal-page.tsx");
  assert.match(source, /"idle" \| "copied" \| "failed"/);
  assert.match(source, /role="alert"/);
  assert.match(source, /scheduleCopyReset/);
  assert.match(source, /validSupportEmail\(process\.env\.NEXT_PUBLIC_SUPPORT_EMAIL\)/);
});

// --- FE-19: composite download busy/error -----------------------------------

test("FE-19: composite downloads have busy state and clear errors", () => {
  const source = read("src/features/results/composite-run-results.tsx");
  assert.match(source, /busyDownload/);
  assert.match(source, /setError\(""\);\s*\n\s*setBusyDownload/);
  assert.match(source, /loading=\{busyDownload === "coordinates"\}/);
  assert.match(source, /disabled=\{busyDownload !== null\}/);
});

// --- FE-22 / FE-26: playground rows + key -----------------------------------

test("FE-22/FE-26: stable row IDs and user-keyed state, no token in key", () => {
  const source = read("src/features/models/composite-playground-panel.tsx");
  assert.match(source, /const listKey = `\$\{userId\}:\$\{sessionId\}`/);
  assert.doesNotMatch(source, /listKey = `[^`]*\$\{token\}/);
  assert.match(source, /key=\{row\.id\}/);
  assert.match(source, /errors\[`\$\{row\.id\}:\$\{field\.name\}`\]/);
  assert.doesNotMatch(source, /errors\[`\$\{index\}:/);
  const page = read("src/features/models/model-playground-page.tsx");
  assert.match(page, /<CompositePlaygroundPanel[^>]*userId=\{user\?\.id \?\? ""\}/s);
});

// --- FE-23 / FE-24: legend + scatter semantics ------------------------------

test("FE-23: dashboard legend is not a button", () => {
  const source = read("src/features/dashboard/dashboard-sections.tsx");
  assert.doesNotMatch(source, /<button[^>]*dashboard-legend-item/);
  assert.match(source, /<span className="dashboard-legend-item"/);
});

test("FE-24: scatter svg is a group, points are pointer-only", () => {
  const source = read(
    "src/features/results/visualization/dimensionality-reduction-visualization-panel.tsx",
  );
  assert.match(source, /role="group" aria-label=\{`Bounded fitted component scatter plot/);
  assert.doesNotMatch(source, /role="img" aria-label="Bounded fitted component scatter plot"/);
  assert.match(source, /<circle key=\{point\.row_index\} aria-hidden="true" focusable="false"/);
});

// --- FE-25: registration mode ------------------------------------------------

test("FE-25: backend gate failures map back to mode and message", () => {
  const closed = Object.assign(new Error("closed"), {
    name: "ApiError",
    status: 403,
    code: "permission_denied",
    body: { detail: "Registration is currently closed. Melyron is in private Beta." },
  });
  assert.equal(registrationModeFromError(closed), "closed");
  assert.match(authErrorMessage(closed, "register", "en"), /private Beta/);
  const invite = Object.assign(new Error("invite"), {
    name: "ApiError",
    status: 403,
    code: "permission_denied",
    body: { detail: "A valid Beta invite code is required to register." },
  });
  assert.equal(registrationModeFromError(invite), "invite");
  assert.equal(registrationModeFromError(new Error("boom")), null);
});

test("FE-25: unknown mode disables submit and offers retry", () => {
  const source = read("src/features/auth/register-form.tsx");
  assert.match(source, /registrationMode === "unknown" \|\| registrationMode === "unavailable" \|\| registrationMode === "closed"\) return/);
  assert.match(source, /result\.mode === "open" \|\| result\.mode === "invite" \|\| result\.mode === "closed"/);
  assert.doesNotMatch(source, /: "open"\);/);
  assert.match(source, /setModeAttempt/);
});

// --- ML-16/ML-22 frontend surfaces -------------------------------------------

test("ML-16: baseline row never ranks above candidates", () => {
  const rows = readComparisonRows({
    results: [
      { model: "Dummy baseline (majority class)", Accuracy: 0.99, is_baseline: true },
      { model: "LogisticRegression", Accuracy: 0.8, is_baseline: false },
    ],
  });
  assert.equal(rows[0].isBaseline, true);
  const sorted = sortComparisonRows(rows, "Accuracy");
  assert.equal(sorted[0].model, "LogisticRegression");
  assert.equal(sorted[1].isBaseline, true);
});

test("ML-22: Balanced_Accuracy label and scoring surfaces", () => {
  assert.equal(metricLabel("Balanced_Accuracy"), "Balanced accuracy");
  assert.match(read("src/types/api.ts"), /"Balanced_Accuracy"/);
  assert.match(
    read("src/features/agent-workspace/analysis-studio-settings.tsx"),
    /Balanced accuracy \(maximize\)/,
  );
});
