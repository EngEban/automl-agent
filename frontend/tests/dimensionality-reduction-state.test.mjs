import assert from "node:assert/strict";
import test from "node:test";

import { isVerifiedDimensionalityReductionModel, parseDimensionalityReductionInput } from "../src/features/models/dimensionality-reduction-state.ts";

test("Playground requires verified Manifest V3 transform capability", () => {
  const artifact = {
    artifact_kind: "fitted_model",
    task_type: "dimensionality_reduction",
    manifest_schema_version: 3,
    dependency_compatibility: "verified",
    new_row_operations: ["transform"],
  };
  assert.equal(isVerifiedDimensionalityReductionModel(artifact), true);
  assert.equal(isVerifiedDimensionalityReductionModel({ ...artifact, manifest_schema_version: 2 }), false);
  assert.equal(isVerifiedDimensionalityReductionModel({ ...artifact, dependency_compatibility: "incompatible" }), false);
  assert.equal(isVerifiedDimensionalityReductionModel({ ...artifact, new_row_operations: [] }), false);
});

test("transform input enforces the exact ordered feature contract and finite values", () => {
  assert.deepEqual(
    parseDimensionalityReductionInput('[{"right":2,"left":"A"}]', ["left", "right"], "transform"),
    { ok: true, records: [{ left: "A", right: 2 }] },
  );
  assert.equal(parseDimensionalityReductionInput('[{"left":1,"extra":2}]', ["left", "right"], "transform").ok, false);
  assert.equal(parseDimensionalityReductionInput('[{"left":1e999,"right":2}]', ["left", "right"], "transform").ok, false);
  assert.equal(parseDimensionalityReductionInput("[]", ["left"], "transform").ok, false);
});

test("inverse transform input requires exact finite numeric components", () => {
  assert.deepEqual(
    parseDimensionalityReductionInput('[{"PC1":1.25,"PC2":-2}]', ["PC1", "PC2"], "inverse_transform"),
    { ok: true, records: [{ PC1: 1.25, PC2: -2 }] },
  );
  assert.equal(parseDimensionalityReductionInput('[{"PC1":"1","PC2":2}]', ["PC1", "PC2"], "inverse_transform").ok, false);
  assert.equal(parseDimensionalityReductionInput('[{"PC1":1,"PC2":2,"PC3":3}]', ["PC1", "PC2"], "inverse_transform").ok, false);
});
