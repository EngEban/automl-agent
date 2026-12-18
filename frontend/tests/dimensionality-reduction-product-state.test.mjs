import assert from "node:assert/strict";
import test from "node:test";

import { dimensionalityReductionRegistryEntry } from "../src/features/models/dimensionality-reduction-state.ts";
import { buildRunsHistoryQuery, dimensionalityReductionNavigation, runHistoryResultLinks } from "../src/features/runs/runs-history-state.ts";

const run = {
  id: "run-one", session_id: "session-one", task_type: "dimensionality_reduction", operation_kind: "targetless",
  dimensionality_reduction_summary: { model_artifact_id: "model-one" },
};
const model = {
  id: "model-one", run_id: "run-one", session_id: "session-one", artifact_kind: "fitted_model",
  task_type: "dimensionality_reduction", manifest_schema_version: 3, dependency_compatibility: "verified",
  new_row_operations: ["transform"], capabilities: { transform: true, inverse_transform: true }, inverse_transform_available: true,
};

test("registry selects the recorded model for the same run and session", () => {
  const other = { ...model, id: "model-two", run_id: "run-two" };
  assert.equal(dimensionalityReductionRegistryEntry(run, [other, model]).model, model);
  assert.equal(dimensionalityReductionRegistryEntry(run, [{ ...model, run_id: "run-two" }]).model, undefined);
  assert.equal(dimensionalityReductionRegistryEntry(run, [{ ...model, session_id: "session-two" }]).compatible, false);
  assert.equal(dimensionalityReductionRegistryEntry(run, []).compatible, false);
});

test("registry actions require recorded compatible capabilities", () => {
  assert.equal(dimensionalityReductionRegistryEntry(run, [model]).inverse, true);
  assert.equal(dimensionalityReductionRegistryEntry(run, [{ ...model, dependency_compatibility: "incompatible" }]).compatible, false);
  assert.equal(dimensionalityReductionRegistryEntry(run, [{ ...model, capabilities: { transform: true, inverse_transform: false } }]).inverse, false);
  assert.equal(dimensionalityReductionRegistryEntry(run, [{ ...model, manifest_schema_version: 2 }]).compatible, false);
});

test("history and navigation retain the selected run and model", () => {
  const query = new URLSearchParams(buildRunsHistoryQuery({ page: 2, pageSize: 10, status: "", dateFrom: "", dateTo: "", search: "",
    sortBy: "created_at", sortOrder: "desc", taskType: "dimensionality_reduction", hasTargetlessModel: true, runId: run.id, sessionId: run.session_id }));
  assert.equal(query.get("task_type"), "dimensionality_reduction");
  assert.equal(query.get("run_id"), run.id);
  assert.equal(query.get("session_id"), run.session_id);
  assert.equal(query.get("has_targetless_model"), "true");
  const links = dimensionalityReductionNavigation(run.session_id, run.id, model.id, true);
  assert.match(links.visualizationHref, /run_id=run-one#dimensionality-reduction-visualization$/);
  assert.match(links.playgroundHref, /dr_model_id=model-one&dr_mode=inverse_transform/);
  assert.equal(dimensionalityReductionNavigation(run.session_id, run.id).playgroundHref, null);
  assert.equal(runHistoryResultLinks(run)[0].label, "Dimensionality reduction results");
});
