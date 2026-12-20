import assert from "node:assert/strict";
import test from "node:test";

import {
  buildBatchPredictionCsv,
  MAX_BATCH_CSV_ROWS,
  parseBatchCsv,
  parseBatchCsvFile,
} from "../src/features/models/batch-prediction-state.ts";
import { formatPlaygroundResult } from "../src/features/models/model-playground-state.ts";

test("CSV parser preserves quoted commas, line breaks, escaping, and row order", () => {
  const parsed = parseBatchCsv('\uFEFFid,note\r\n1,"hello, world"\r\n2,"line one\nline ""two"""\r\n');
  assert.deepEqual(parsed.columns, ["id", "note"]);
  assert.deepEqual(parsed.rows, [["1", "hello, world"], ["2", 'line one\nline "two"']]);
  assert.deepEqual(parsed.rowErrors, {});
});

test("streaming file parser handles chunk boundaries and applies the row limit", async () => {
  const file = new File(['id,note\r\n1,"a""b"\r\n2,"two\nlines"\r\n'], "rows.csv", { type: "text/csv" });
  const parsed = await parseBatchCsvFile(file);
  assert.deepEqual(parsed.rows, [["1", 'a"b'], ["2", "two\nlines"]]);
});

test("ragged CSV rows remain present and receive row-specific errors", () => {
  const parsed = parseBatchCsv("a,b\n1\n2,3,extra\n");
  assert.deepEqual(parsed.columns, ["a", "b", "Unheaded column 1"]);
  assert.deepEqual(parsed.rows, [["1", "", ""], ["2", "3", "extra"]]);
  assert.equal(Object.keys(parsed.rowErrors).length, 2);
});

test("CSV parser rejects duplicate headers and files over the row limit", () => {
  assert.throws(() => parseBatchCsv("id,id\n1,2\n"), /headers must be unique/);
  assert.throws(() => parseBatchCsv("id\n1\n2\n", 1), /more than/i);
  assert.equal(MAX_BATCH_CSV_ROWS, 10_000);
});

test("CSV export appends collision-safe result columns and preserves failed row order", () => {
  const csv = buildBatchPredictionCsv(
    ["id", "Prediction"],
    [["1", "original, value"], ["2", "second"]],
    [
      { prediction: "yes", classProbabilities: "no=0.2; yes=0.8", status: "success", error: "" },
      { prediction: "", classProbabilities: "", status: "failed", error: "Invalid date, check value" },
    ],
  );
  const parsed = parseBatchCsv(csv);
  assert.deepEqual(parsed.columns, ["id", "Prediction", "Row number", "Prediction (2)", "Class probabilities", "Prediction status", "Prediction error"]);
  assert.deepEqual(parsed.rows[0], ["1", "original, value", "1", "yes", "no=0.2; yes=0.8", "success", ""]);
  assert.deepEqual(parsed.rows[1], ["2", "second", "2", "", "", "failed", "Invalid date, check value"]);
});

test("batch classification output maps probabilities to backend class labels", () => {
  const formatted = formatPlaygroundResult({ task_type: "classification", probability_available: true }, {
    predictions: ["approved"],
    class_labels: ["rejected", "approved"],
    probabilities: [[0.125, 0.875]],
    model_version_id: "model-1",
    model_name: "Classifier",
  });
  assert.deepEqual(formatted.classProbabilities?.map(({ label, probability }) => [label, probability]), [
    ["rejected", 0.125],
    ["approved", 0.875],
  ]);
});
