import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  resultsReportsHref,
  validResultsReportsId,
} from "../src/features/results/results-reports-routing.ts";

test("legacy route migration retains session, run, and additional query context without a view", () => {
  const href = resultsReportsHref({
    session_id: "session-123",
    run_id: "run-456",
    focus: ["evaluation", "artifacts"],
  });
  const url = new URL(href, "https://melyron.test");

  assert.equal(url.pathname, "/workspace/results");
  assert.equal(url.searchParams.has("view"), false);
  assert.equal(url.searchParams.get("session_id"), "session-123");
  assert.equal(url.searchParams.get("run_id"), "run-456");
  assert.deepEqual(url.searchParams.getAll("focus"), ["evaluation", "artifacts"]);
});

test("canonical Results URL strips the legacy view while preserving dataset and run context", () => {
  const href = resultsReportsHref(
    new URLSearchParams("session_id=session-123&run_id=run-456&view=results"),
  );
  const url = new URL(href, "https://melyron.test");

  assert.equal(url.searchParams.has("view"), false);
  assert.equal(url.searchParams.get("session_id"), "session-123");
  assert.equal(url.searchParams.get("run_id"), "run-456");
});

test("shared session and run query values retain UUID validation", () => {
  assert.equal(validResultsReportsId("123e4567-e89b-12d3-a456-426614174000"), "123e4567-e89b-12d3-a456-426614174000");
  assert.equal(validResultsReportsId("not-a-session-id"), null);
  assert.equal(validResultsReportsId(null), null);
});

test("the legacy Reports route redirects to the unified Results page", () => {
  const route = readFileSync(
    new URL("../src/app/workspace/reports/reports-route-client.tsx", import.meta.url),
    "utf8",
  );
  assert.match(route, /set\("tab", "reports"\)/);
  assert.match(route, /resultsReportsHref/);
});

test("PUX-13: the unified page tabs Results and Reports with one context", () => {
  const page = readFileSync(new URL("../src/features/results/results-reports-page.tsx", import.meta.url), "utf8");
  assert.match(page, /<ResultsPage[\s\S]*initialRunId=\{runId\}/);
  assert.match(page, /<ReportsPage[\s\S]*contextRunId=\{runId\}/);
  assert.match(page, /onContextChange=\{updateContext\}/);
  assert.match(page, /role="tablist"/);
  assert.match(page, /Reports & exports/);
});

test("report selection and report downloads retain the selected run ID", () => {
  const api = readFileSync(new URL("../src/features/reports/reports-api.ts", import.meta.url), "utf8");
  const page = readFileSync(new URL("../src/features/reports/reports-page.tsx", import.meta.url), "utf8");
  const resultApi = readFileSync(new URL("../src/features/results/results-api.ts", import.meta.url), "utf8");
  const resultsPage = readFileSync(new URL("../src/features/results/results-page.tsx", import.meta.url), "utf8");
  assert.match(api, /artifact\.run_id === runId/);
  assert.match(api, /run_id=\$\{encodeURIComponent\(runId\)\}/);
  assert.match(page, /controller\.signal, report\.runId/);
  assert.match(page, /className="reports-pdf-frame"/);
  assert.match(resultApi, /const query = runId/);
  assert.match(resultApi, /artifact\/\$\{encodeURIComponent\(artifactId\)\}\/download/);
  assert.match(resultsPage, /selectedRunId \?\? undefined/);
  assert.match(resultsPage, /Not associated with a specific Run/);
  assert.match(resultsPage, /Unavailable for \$\{selectedRunId/);
});
