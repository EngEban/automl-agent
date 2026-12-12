import assert from "node:assert/strict";
import test from "node:test";

import {
  defaultCorrelationFeatures,
  parsePositiveBinWidth,
  toggleCorrelationFeature,
  visualizationQueryParams,
  visualizationReadouts,
} from "../src/features/results/visualization/visualization-state.ts";

test("bin width validation rejects blank, non-finite, and non-positive values", () => {
  for (const value of ["", "   ", "NaN", "Infinity", "0", "-1"]) {
    assert.equal(parsePositiveBinWidth(value), undefined);
  }
  assert.equal(parsePositiveBinWidth("0.25"), 0.25);
});

function response(chart_type, meta = {}, data = [], overrides = {}) {
  return {
    session_id: "session-one",
    run_id: null,
    row_count: 100,
    sample_count: 100,
    sampled: false,
    target_column: null,
    task_type: null,
    columns: [],
    available_charts: [],
    chart_type,
    x: null,
    y: null,
    group: null,
    size: null,
    data,
    meta,
    limitations: [],
    ...overrides,
  };
}

test("correlation feature selection toggles values and enforces its maximum", () => {
  let selected = [];
  for (let index = 0; index < 14; index += 1) {
    selected = toggleCorrelationFeature(selected, `feature-${index}`, 12);
  }
  const limited = [...selected];
  const removed = toggleCorrelationFeature(selected, "feature-0", 12);

  assert.equal(selected.length, 12);
  assert.deepEqual(toggleCorrelationFeature(selected, "feature-12", 12), selected);
  assert.equal(removed.length, 11);
  assert.equal(removed.includes("feature-0"), false);
  assert.deepEqual(selected, limited);
});

test("correlation defaults use only numeric features and respect the requested cap", () => {
  const columns = [
    { name: "category", kind: "categorical" },
    { name: "a", kind: "numeric" },
    { name: "b", kind: "numeric" },
    { name: "c", kind: "numeric" },
  ];

  assert.deepEqual(defaultCorrelationFeatures(columns, 2), ["a", "b"]);
});

test("visualization query parameters preserve filters and an explicit empty feature selection", () => {
  const params = visualizationQueryParams({
    chart: "scatter",
    x: "height",
    y: "weight",
    group: "segment",
    size: "confidence",
    xMin: 0,
    yMax: 12.5,
    groupA: "A",
    groupB: "B",
    limit: 2000,
    runId: "run-1",
  });
  const emptyCorrelation = visualizationQueryParams({ chart: "correlation", features: [] });
  const namedCorrelation = visualizationQueryParams({ chart: "correlation", features: ["with,comma", "with spaces"] });

  assert.equal(params.get("x_min"), "0");
  assert.equal(params.get("y_max"), "12.5");
  assert.equal(params.get("group_a"), "A");
  assert.equal(params.get("group_b"), "B");
  assert.equal(params.get("size"), "confidence");
  assert.equal(params.get("run_id"), "run-1");
  assert.equal(emptyCorrelation.has("features"), true);
  assert.equal(emptyCorrelation.get("features"), "");
  assert.deepEqual(namedCorrelation.getAll("features"), ["with,comma", "with spaces"]);
});

test("histogram and density readouts derive from the current response statistics", () => {
  const first = response("histogram", {
    histogram_mode: "density",
    area: 1,
    statistics: { n: 8, mean: 12.5, standard_deviation: 3.25 },
  });
  const second = response("density", {
    area: 0.98,
    statistics: {
      n: 20,
      mean: 4,
      standard_deviation: 2,
      mean_ci_95: { lower: 3, upper: 5 },
    },
  });

  assert.deepEqual(visualizationReadouts(first), [
    { label: "n", value: "8" },
    { label: "Mean", value: "12.5" },
    { label: "Standard deviation", value: "3.25" },
    { label: "Area", value: "1" },
  ]);
  assert.deepEqual(visualizationReadouts(second), [
    { label: "n", value: "20" },
    { label: "Mean", value: "4" },
    { label: "Standard deviation", value: "2" },
    { label: "Area", value: "0.98" },
    { label: "95% CI for mean", value: "3 to 5" },
  ]);
});

test("scatter readouts include filtered A/B counts and only valid correlations", () => {
  const result = response("scatter", {
    statistics: { n: 5, x_mean: 3, y_mean: 4 },
    comparison: { group_a: "A", group_b: "B" },
    group_statistics: {
      A: { n: 2, correlation: null },
      B: { n: 3, correlation: 0.75 },
    },
  });

  assert.deepEqual(visualizationReadouts(result), [
    { label: "n", value: "5" },
    { label: "X mean", value: "3" },
    { label: "Y mean", value: "4" },
    { label: "A · n", value: "2" },
    { label: "B · n", value: "3" },
    { label: "B · Pearson r", value: "0.75" },
  ]);
});

test("scatter readouts omit category comparisons when A/B is not selected", () => {
  const result = response("scatter", {
    statistics: { n: 4 },
    comparison: null,
    group_statistics: { A: { n: 2, correlation: 1 }, B: { n: 2, correlation: -1 } },
  });

  assert.deepEqual(visualizationReadouts(result), [{ label: "n", value: "4" }]);
});

test("box and correlation readouts are contextual and empty charts do not show stale statistics", () => {
  const box = response("box", { statistics: { n: 6, mean: 19, standard_deviation: 1.5 } }, [
    { group: "All rows", median: 19, outlier_count: 1, count: 6 },
  ]);
  const correlation = response("correlation", { columns: ["x", "y"], sample_count: 100 });
  const empty = response("density", { statistics: { n: 0, mean: null, standard_deviation: null } });

  assert.deepEqual(visualizationReadouts(box), [
    { label: "n", value: "6" },
    { label: "Median · All rows", value: "19" },
    { label: "Outliers · All rows", value: "1" },
  ]);
  assert.deepEqual(visualizationReadouts(correlation), [
    { label: "Selected features", value: "2" },
    { label: "Rows represented", value: "100" },
  ]);
  assert.deepEqual(visualizationReadouts(empty), [{ label: "n", value: "0" }]);
});
