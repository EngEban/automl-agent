import assert from "node:assert/strict";
import test from "node:test";

import { canAssignNewClusters, parseClusterAssignmentInput } from "../src/features/models/cluster-assignment-state.ts";

const kmeansArtifact = {
  dependency_compatibility: "verified",
  supported_operations: ["fit", "fit_predict", "predict"],
  output_semantics: { predict: "cluster_assignment" },
  feature_schema: { income: "float64", age: "float64" },
  feature_schema_truncated: false,
};

test("only verified artifacts with manifest-declared cluster assignment can accept new rows", () => {
  assert.equal(canAssignNewClusters(kmeansArtifact), true);
  assert.equal(canAssignNewClusters({ ...kmeansArtifact, supported_operations: ["fit_predict"] }), false);
  assert.equal(canAssignNewClusters({ ...kmeansArtifact, output_semantics: { predict: "class_label" } }), false);
  assert.equal(canAssignNewClusters({ ...kmeansArtifact, dependency_compatibility: "unverified" }), false);
  assert.equal(canAssignNewClusters({ ...kmeansArtifact, feature_schema_truncated: true }), false);
  assert.equal(canAssignNewClusters({ ...kmeansArtifact, feature_schema: {} }), false);
});

test("new-row input parser enforces bounded arrays and exact fitted feature names", () => {
  assert.deepEqual(parseClusterAssignmentInput(
    '[{"age": 42, "income": 71000}]', ["income", "age"],
  ), { ok: true, records: [{ age: 42, income: 71000 }] });
  assert.match(parseClusterAssignmentInput("{bad", ["income", "age"]).error, /valid JSON/);
  assert.match(parseClusterAssignmentInput("[]", ["income", "age"]).error, /between 1 and 1,000/);
  assert.match(parseClusterAssignmentInput('[{"income": 2}]', ["income", "age"]).error, /exactly these fitted features/);
  assert.match(parseClusterAssignmentInput('[{"income": 2, "age": 3, "secret": 1}]', ["income", "age"]).error, /exactly these fitted features/);
  const tooMany = JSON.stringify(Array.from({ length: 1001 }, () => ({ income: 2, age: 3 })));
  assert.match(parseClusterAssignmentInput(tooMany, ["income", "age"]).error, /between 1 and 1,000/);
});
