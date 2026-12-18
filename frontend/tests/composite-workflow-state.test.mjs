import assert from "node:assert/strict";
import test from "node:test";
import {
  compositeModelCandidates, compositePredictionAvailable, compositeStageArtifact, compositeVisualizationRefs, currentComposition,
} from "../src/features/results/composite-workflow-state.ts";
import { compositeHistoryNavigation } from "../src/features/runs/runs-history-state.ts";

const composition = {
  run_id: "run", session_id: "session", status: "completed",
  stages: [
    { stage: "dimensionality_reduction", status: "completed", artifacts: { result_artifact_id: "dr-result" } },
    { stage: "clustering", status: "completed", artifacts: { result_artifact_id: "cluster-result" } },
  ],
};
const run = { id: "run", session_id: "session", status: "succeeded", composition_provenance: composition };

test("partial failures retain stage status and never open a completed projection", () => {
  const failed = { ...run, status: "failed", composition_provenance: { ...composition, status: "failed",
    stages: [composition.stages[0], { ...composition.stages[1], status: "failed" }] } };
  assert.equal(currentComposition(failed, "run").stages[0].status, "completed");
  assert.equal(compositeVisualizationRefs(failed, "run"), null);
});

test("visualization and artifact navigation use the selected run and exact stage IDs", () => {
  assert.deepEqual(compositeVisualizationRefs(run, "run"), { drResultId: "dr-result", clusteringResultId: "cluster-result" });
  assert.equal(compositeVisualizationRefs(run, "other"), null);
  assert.equal(currentComposition({ ...run, session_id: "other" }, "run"), null);
  const artifacts = [{ id: "dr-result", run_id: "other" }, { id: "cluster-result", run_id: "run" }];
  assert.equal(compositeStageArtifact(artifacts, "run", "dr-result"), null);
  assert.equal(compositeStageArtifact(artifacts, "run", "cluster-result").id, "cluster-result");
});

test("discovery only lists explicitly marked reduction stages", () => {
  const artifacts = [
    { id: "a", artifact_kind: "fitted_model", composition_stage: "dimensionality_reduction", run_id: "run" },
    { id: "b", artifact_kind: "fitted_model", composition_stage: "clustering", run_id: "run" },
    { id: "c", artifact_kind: "fitted_model", run_id: "standalone" },
  ];
  assert.deepEqual(compositeModelCandidates(artifacts).map((item) => item.id), ["a"]);
});

test("composite navigation preserves run identity", () => {
  const links = compositeHistoryNavigation({ id: "run", session_id: "session" });
  assert.match(links.visualizationHref, /session_id=session&run_id=run#dimensionality-reduction-visualization$/);
  assert.match(links.playgroundHref, /composite_session_id=session&composite_run_id=run$/);
});

test("prediction requires both recorded models and results", () => {
  const complete = { ...run, composition_provenance: { ...composition, stages: [
    { ...composition.stages[0], artifacts: { model_artifact_id: "dm", result_artifact_id: "dr-result" } },
    { ...composition.stages[1], artifacts: { model_artifact_id: "cm", result_artifact_id: "cluster-result" } },
  ] } };
  const artifacts = [
    { id: "dm", run_id: "run", dependency_compatibility: "verified", new_row_operations: ["transform"] },
    { id: "cm", run_id: "run", dependency_compatibility: "verified", new_row_operations: ["predict"] },
    { id: "dr-result", run_id: "run" }, { id: "cluster-result", run_id: "run" },
  ];
  assert.equal(compositePredictionAvailable(complete, artifacts), true);
  assert.equal(compositePredictionAvailable(complete, artifacts.slice(0, 3)), false);
  assert.equal(compositePredictionAvailable(complete, artifacts.map((a) => a.id === "cm" ? { ...a, new_row_operations: [] } : a)), false);
});
