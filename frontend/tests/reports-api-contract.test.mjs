import assert from "node:assert/strict";
import test from "node:test";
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

const { generateSessionReport } = await import("../src/features/reports/reports-api.ts");
const { ApiError } = await import("../src/lib/api/client.ts");

test("Reports API requests and results use the standard report contract", async () => {
  let request;
  globalThis.fetch = async (url, init) => {
    request = { url: String(url), init };
    return new Response(JSON.stringify({
      report_id: "session-1",
      run_id: "run-1",
      artifact_id: "artifact-1",
      report_mode: "standard",
      status: "success",
      formats: ["pdf"],
      download_filenames: { pdf: "dataset_report.pdf" },
      generated_at: "2026-01-01T00:00:00Z",
      error_code: null,
      message: null,
    }), { status: 200, headers: { "Content-Type": "application/json" } });
  };

  const result = await generateSessionReport("access-token", "session-1", "run-1");

  assert.equal(request.url, "http://localhost:8100/api/artifacts/session-1/report");
  assert.equal(new Headers(request.init.headers).get("Authorization"), "Bearer access-token");
  assert.deepEqual(JSON.parse(request.init.body), { report_mode: "standard", run_id: "run-1" });
  assert.equal(result.report_mode, "standard");
  assert.equal(result.artifact_id, "artifact-1");
});

test("Reports API preserves the backend 422 for an unsupported report mode", async () => {
  globalThis.fetch = async () => new Response(JSON.stringify({
    detail: [{ loc: ["body", "report_mode"], msg: "Only standard report generation is supported." }],
    error: { code: "validation_error", message: "The request could not be completed." },
  }), { status: 422, headers: { "Content-Type": "application/json" } });

  await assert.rejects(
    () => generateSessionReport("access-token", "session-1"),
    (error) => error instanceof ApiError && error.status === 422,
  );
});

// --- Gate 5: Report API contract consistency -------------------------------

const {
  downloadSessionReport,
  getLatestSessionReport,
  getLatestSessionReports,
} = await import("../src/features/reports/reports-api.ts");
const { ApiResponseError } = await import("../src/lib/api/errors.ts");
const { clearIntentKeysForTests } = await import("../src/lib/idempotency.ts");

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function generationBody(overrides = {}) {
  return {
    report_id: "session-x",
    run_id: "run-x",
    artifact_id: "artifact-x",
    report_mode: "standard",
    status: "success",
    formats: ["pdf"],
    download_filenames: { pdf: "dataset_report.pdf" },
    generated_at: "2026-01-01T00:00:00Z",
    error_code: null,
    message: null,
    ...overrides,
  };
}

test("Reports API maps the backend 502 generation failure to a failed result", async () => {
  clearIntentKeysForTests();
  globalThis.fetch = async () => jsonResponse(generationBody({
    status: "failed",
    formats: [],
    download_filenames: {},
    artifact_id: null,
    error_code: "report_generation_failed",
    message: "The standard PDF report could not be generated.",
  }), 502);

  const result = await generateSessionReport("access-token", "session-502", "run-502");
  assert.equal(result.status, "failed");
  assert.deepEqual(result.formats, []);
  assert.equal(result.error_code, "report_generation_failed");
  assert.equal(result.report_id, "session-502");
});

test("Reports API sends an intent idempotency key reused after a network failure", async () => {
  clearIntentKeysForTests();
  const keys = [];
  let attempt = 0;
  globalThis.fetch = async (_url, init) => {
    keys.push(new Headers(init.headers).get("Idempotency-Key"));
    attempt += 1;
    if (attempt === 1) throw new TypeError("network down");
    return jsonResponse(generationBody({ report_id: "session-idem" }));
  };

  await assert.rejects(
    () => generateSessionReport("access-token", "session-idem", "run-idem"),
  );
  const result = await generateSessionReport("access-token", "session-idem", "run-idem");
  assert.equal(result.status, "success");
  assert.ok(keys[0]);
  assert.equal(keys[1], keys[0]);

  // A confirmed success rotates the key for a deliberate regeneration.
  await generateSessionReport("access-token", "session-idem", "run-idem");
  assert.notEqual(keys[2], keys[0]);
});

test("Reports API rejects incoherent or malformed generation results", async () => {
  clearIntentKeysForTests();
  for (const body of [
    generationBody({ status: "success", formats: [], download_filenames: {} }),
    generationBody({ status: "html_only", formats: ["pdf", "html"] }),
    generationBody({ formats: ["csv"], download_filenames: { csv: "r.csv" } }),
    { status: "success" },
  ]) {
    globalThis.fetch = async () => jsonResponse(body);
    await assert.rejects(
      () => generateSessionReport("access-token", `session-bad-${Math.random()}`),
      (error) => error instanceof ApiResponseError,
    );
  }
});

test("Latest reports validates the aggregated shape instead of masking drift", async () => {
  const session = {
    id: "session-latest", name: "ds", status: "reported",
    created_at: "2026-01-01T00:00:00Z",
  };
  globalThis.fetch = async () => jsonResponse({ items: "not-an-array" });
  await assert.rejects(
    () => getLatestSessionReports("access-token", [session]),
    (error) => error instanceof ApiResponseError,
  );

  globalThis.fetch = async () => jsonResponse({
    items: [{
      session_id: "session-latest",
      report: {
        id: "artifact-1", session_id: "session-latest",
        artifact_type: "report", formats: ["html"],
        download_filenames: { html: "dataset_report.html" },
        generation_status: "html_only", run_id: "run-1",
        created_at: "2026-01-02T00:00:00Z",
      },
    }],
  });
  const records = await getLatestSessionReports("access-token", [session]);
  assert.equal(records.length, 1);
  assert.equal(records[0].generationStatus, "html_only");
  assert.deepEqual(records[0].formats, ["html"]);
});

test("Single-session latest without a run uses the aggregated endpoint", async () => {
  const session = {
    id: "session-single", name: "ds", status: "reported",
    created_at: "2026-01-01T00:00:00Z",
  };
  let requestedUrl;
  globalThis.fetch = async (url) => {
    requestedUrl = String(url);
    return jsonResponse({ items: [{ session_id: "session-single", report: null }] });
  };
  assert.equal(await getLatestSessionReport("access-token", session), null);
  assert.match(requestedUrl, /\/artifacts\/reports\/latest\?session_ids=session-single$/);
});

test("Report download targets the format route with the run scope", async () => {
  let requestedUrl;
  globalThis.fetch = async (url) => {
    requestedUrl = String(url);
    return new Response("<!doctype html><html></html>", {
      status: 200,
      headers: {
        "Content-Type": "text/html",
        "Content-Disposition": 'attachment; filename="dataset_report.html"',
      },
    });
  };
  const file = await downloadSessionReport(
    "access-token", "session-dl", "html", undefined, "run-dl",
  );
  assert.match(requestedUrl, /\/artifacts\/session-dl\/report-html\?run_id=run-dl$/);
  assert.equal(file.filename, "dataset_report.html");
});
