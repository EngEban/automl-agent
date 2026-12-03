import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  resultsReportsHref,
  resultsReportsSection,
  validResultsReportsId,
} from "../src/features/results/results-reports-routing.ts";

test("legacy Results and Reports destinations select their corresponding unified section", () => {
  assert.equal(resultsReportsSection(undefined), "results");
  assert.equal(resultsReportsSection("results"), "results");
  assert.equal(resultsReportsSection("reports"), "reports");
  assert.equal(resultsReportsSection(["reports", "results"]), "reports");
});

test("legacy route migration retains session, run, and additional query context", () => {
  const href = resultsReportsHref({
    session_id: "session-123",
    run_id: "run-456",
    focus: ["evaluation", "artifacts"],
  }, "reports");
  const url = new URL(href, "https://melyron.test");

  assert.equal(url.pathname, "/workspace/results");
  assert.equal(url.searchParams.get("view"), "reports");
  assert.equal(url.searchParams.get("session_id"), "session-123");
  assert.equal(url.searchParams.get("run_id"), "run-456");
  assert.deepEqual(url.searchParams.getAll("focus"), ["evaluation", "artifacts"]);
});

test("section navigation preserves the existing URL query and updates only the section", () => {
  const href = resultsReportsHref(
    new URLSearchParams("session_id=session-123&run_id=run-456&view=results"),
    "reports",
  );
  const url = new URL(href, "https://melyron.test");

  assert.equal(url.searchParams.get("view"), "reports");
  assert.equal(url.searchParams.get("session_id"), "session-123");
  assert.equal(url.searchParams.get("run_id"), "run-456");
});

test("shared session and run query values retain UUID validation", () => {
  assert.equal(validResultsReportsId("123e4567-e89b-12d3-a456-426614174000"), "123e4567-e89b-12d3-a456-426614174000");
  assert.equal(validResultsReportsId("not-a-session-id"), null);
  assert.equal(validResultsReportsId(null), null);
});

test("the legacy Reports route redirects into the unified page with the Reports section selected", () => {
  const route = readFileSync(new URL("../src/app/workspace/reports/page.tsx", import.meta.url), "utf8");
  assert.match(route, /redirect\(resultsReportsHref\(params, "reports"\)\)/);
});

test("visited result and report sections remain mounted across tab switches", () => {
  const page = readFileSync(new URL("../src/features/results/results-reports-page.tsx", import.meta.url), "utf8");
  assert.match(page, /visitedSections\.results &&/);
  assert.match(page, /visitedSections\.reports &&/);
  assert.match(page, /hidden=\{section !== "results"\}/);
  assert.match(page, /hidden=\{section !== "reports"\}/);
  assert.match(page, /window\.addEventListener\("popstate"/);
});
