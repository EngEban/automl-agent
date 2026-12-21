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
