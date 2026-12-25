import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const require = createRequire(import.meta.url);
function loadModule(path) {
  const file = resolve(path);
  const source = ts.transpileModule(readFileSync(file, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS },
  }).outputText;
  const loaded = { exports: {} };
  const localRequire = (name) => name.startsWith(".")
    ? loadModule(resolve(dirname(file), name.endsWith(".ts") ? name : name + ".ts")) : require(name);
  runInNewContext(source, { module: loaded, exports: loaded.exports, require: localRequire });
  return loaded.exports;
}
const { buildCompositionOptions } = loadModule("src/features/agent-workspace/analysis-studio-composition-state.ts");
const { compositeProjectionMatches, clusterColor } = loadModule("src/features/results/visualization/dimensionality-reduction-visualization-state.ts");
const dr = {
  id: "dimensionality_reduction.pca", task_type: "dimensionality_reduction",
  new_row_operations: ["transform"], parameter_schemas: [
    { name: "n_components", value_type: "integer", minimum: 1, maximum: 10, allowed_values: [], allow_none: false },
  ],
};
const cluster = {
  id: "clustering.kmeans", task_type: "clustering", training_operations: ["fit_predict"],
  parameter_schemas: [{ name: "n_clusters", value_type: "integer", minimum: 2, maximum: 20, allowed_values: [], allow_none: false }],
};

test("explicit ordered composition uses independent catalog parameters", () => {
  const result = buildCompositionOptions("session", ["b", "a"], dr, { n_components: "2" }, cluster, { n_clusters: "3" }, "", undefined, 100);
  assert.equal(result.operation_kind, "targetless_composition");
  assert.equal(result.stages[0].stage, "dimensionality_reduction");
  assert.equal(result.stages[1].stage, "clustering");
  assert.equal(result.stages[0].output_component_count, 2);
  assert.equal(result.stages[1].estimator_parameters.n_clusters, 3);
  assert.equal(result.stages[1].evaluation.max_metric_rows, 100);
  assert.equal(result.feature_columns.join(","), "b,a");
});

test("invalid stage parameters and missing capabilities prevent submission", () => {
  assert.equal(buildCompositionOptions("s", ["x"], dr, { n_components: "0" }, cluster, { n_clusters: "2" }, ""), null);
  assert.equal(buildCompositionOptions("s", ["x"], dr, { n_components: "2" }, cluster, { n_clusters: "1" }, ""), null);
  assert.equal(buildCompositionOptions("s", ["x"], { ...dr, new_row_operations: [] }, { n_components: "2" }, cluster, { n_clusters: "2" }, ""), null);
  assert.equal(buildCompositionOptions("s", ["x"], dr, { n_components: "2" }, cluster, { n_clusters: "2" }, "", undefined, 2001), null);
  const nmf = { ...dr, id: "dimensionality_reduction.nmf" };
  assert.equal(buildCompositionOptions("s", ["x"], nmf, { n_components: "2" }, cluster, { n_clusters: "2" }, ""), null);
});

test("projection requires exact stage identities and integer labels including noise", () => {
  const expected = { drResultId: "dr", clusteringResultId: "cluster" };
  const sample = { result_artifact_id: "dr", clustering_result_artifact_id: "cluster", data: [{ cluster_id: -1 }, { cluster_id: 2 }] };
  assert.equal(compositeProjectionMatches(sample, expected), true);
  assert.equal(compositeProjectionMatches({ ...sample, clustering_result_artifact_id: "other" }, expected), false);
  assert.equal(compositeProjectionMatches({ ...sample, data: [{}] }, expected), false);
  assert.notEqual(clusterColor(-1), clusterColor(0));
});
