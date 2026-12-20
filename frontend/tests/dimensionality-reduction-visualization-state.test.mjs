import assert from "node:assert/strict";
import test from "node:test";
import { clusterColor, finiteValues, projectionDisplayState, projectionRange, selectComponent } from "../src/features/results/visualization/dimensionality-reduction-visualization-state.ts";

test("cluster colors use distinct Carbon & Citrus series tokens and a separate neutral for noise", () => {
  const clusterColors = Array.from({ length: 8 }, (_, index) => clusterColor(index));
  assert.equal(new Set(clusterColors).size, 8);
  assert.equal(clusterColor(-1), "var(--text-muted)");
  assert.ok(!clusterColors.includes(clusterColor(-1)));
});

test("component selection keeps axes distinct and supports a single component", () => {
  const initial = { x: 0, y: null };
  assert.deepEqual(selectComponent(3, initial, "x", 1), { x: 1, y: 0 });
  assert.deepEqual(selectComponent(3, initial, "y", 2), { x: 0, y: 2 });
  assert.deepEqual(selectComponent(3, { x: 1, y: 2 }, "y", 1), { x: 2, y: 1 });
  assert.deepEqual(selectComponent(1, initial, "x", 0), initial);
  assert.deepEqual(selectComponent(1, initial, "y", 0), initial);
  assert.deepEqual(selectComponent(3, initial, "x", 3), initial);
});

test("projection ranges handle empty and constant samples", () => {
  assert.deepEqual(projectionRange([]), [0, 1]);
  assert.deepEqual(projectionRange([2, 2]), [1.5, 2.5]);
  assert.deepEqual(projectionRange([4, -2, 1]), [-2, 4]);
  assert.deepEqual(finiteValues([0, NaN, Infinity, "2", 0.5]), [0, 0.5]);
});

test("projection display distinguishes stale, error, empty, strip and scatter states", () => {
  assert.equal(projectionDisplayState("new", { key: "old", error: "old error" }), "loading");
  assert.equal(projectionDisplayState("run", { key: "run", error: "unavailable" }), "error");
  assert.equal(projectionDisplayState("run", { key: "run", data: { data: [], component_names: ["PC1"] } }), "empty");
  assert.equal(projectionDisplayState("run", { key: "run", data: { data: [{}], component_names: ["PC1"] } }), "single");
  assert.equal(projectionDisplayState("run", { key: "run", data: { data: [{}], component_names: ["PC1", "PC2"] } }), "scatter");
});
