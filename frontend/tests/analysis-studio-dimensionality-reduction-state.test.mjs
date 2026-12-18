import assert from "node:assert/strict";
import test from "node:test";

import { buildDimensionalityReductionExecutionOptions } from "../src/features/agent-workspace/analysis-studio-dimensionality-reduction-state.ts";

const pca = {
  id: "dimensionality_reduction.pca",
  task_type: "dimensionality_reduction",
  parameter_schemas: [
    { name: "n_components", value_type: "integer", minimum: 1, maximum: 10, allowed_values: [], allow_none: false },
    { name: "svd_solver", value_type: "string", minimum: null, maximum: null, allowed_values: ["arpack", "full"], allow_none: false },
  ],
};

test("DR request requires explicit task catalog entry, features, and valid parameters", () => {
  const result = buildDimensionalityReductionExecutionOptions(
    pca,
    ["first", "second"],
    { n_components: "2", svd_solver: "arpack" },
  );
  assert.equal(result.task_type, "dimensionality_reduction");
  assert.deepEqual(result.feature_columns, ["first", "second"]);
  assert.deepEqual(result.estimator_parameters, { n_components: 2, svd_solver: "arpack" });
  assert.equal(buildDimensionalityReductionExecutionOptions(pca, [], { n_components: "2", svd_solver: "arpack" }), null);
  assert.equal(buildDimensionalityReductionExecutionOptions(pca, ["x"], { n_components: "0", svd_solver: "arpack" }), null);
  assert.equal(buildDimensionalityReductionExecutionOptions({ ...pca, task_type: "clustering" }, ["x"], { n_components: "2", svd_solver: "arpack" }), null);
});

test("NMF requires an explicit persisted nonnegative preprocessing choice", () => {
  const nmf = {
    id: "dimensionality_reduction.nmf",
    task_type: "dimensionality_reduction",
    parameter_schemas: [
      { name: "n_components", value_type: "integer", minimum: 1, maximum: 10, allowed_values: [], allow_none: false },
      { name: "solver", value_type: "string", minimum: null, maximum: null, allowed_values: ["cd", "mu"], allow_none: false },
      { name: "beta_loss", value_type: "string", minimum: null, maximum: null, allowed_values: ["frobenius", "kullback-leibler"], allow_none: false },
    ],
  };
  const values = { n_components: "2", solver: "cd", beta_loss: "frobenius" };
  assert.equal(buildDimensionalityReductionExecutionOptions(nmf, ["x", "y"], values), null);
  const request = buildDimensionalityReductionExecutionOptions(nmf, ["x", "y"], values, "minmax");
  assert.deepEqual(request.preprocessing, { nonnegative_transform: "minmax" });
  assert.equal(buildDimensionalityReductionExecutionOptions(
    nmf,
    ["x", "y"],
    { ...values, solver: "cd", beta_loss: "kullback-leibler" },
    "minmax",
  ), null);
});
