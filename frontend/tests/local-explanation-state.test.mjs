import test from "node:test";
import assert from "node:assert/strict";
import { topLocalContributions } from "../src/features/models/local-explanation-state.ts";

test("local contribution groups rank upward and downward effects independently", () => {
  const result = topLocalContributions([
    { feature_name: "small-positive", contribution: 0.2, relative_contribution: 10 },
    { feature_name: "large-negative", contribution: -0.8, relative_contribution: 40 },
    { feature_name: "large-positive", contribution: 0.7, relative_contribution: 35 },
    { feature_name: "small-negative", contribution: -0.1, relative_contribution: 5 },
  ]);

  assert.deepEqual(result.positive.map((item) => item.feature_name), ["large-positive", "small-positive"]);
  assert.deepEqual(result.negative.map((item) => item.feature_name), ["large-negative", "small-negative"]);
});

test("local contribution display excludes zero and invalid effects", () => {
  const result = topLocalContributions([
    { feature_name: "zero", contribution: 0, relative_contribution: 0 },
    { feature_name: "invalid", contribution: Number.NaN, relative_contribution: 10 },
    { feature_name: "invalid-relative", contribution: 2, relative_contribution: Number.POSITIVE_INFINITY },
  ]);

  assert.deepEqual(result, { positive: [], negative: [] });
});
