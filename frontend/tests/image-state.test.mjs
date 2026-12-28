import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";

import {
  classDistribution,
  confusionCells,
  curvePolyline,
  epochHistoryFromEvents,
  filterSessionsByModality,
  formatPercent,
  imageQualityNotes,
  isTerminalRunStatus,
  recommendedImageConfig,
  sessionModality,
  topConfusions,
  validateImageConfig,
} from "../src/features/image/image-state.ts";
import { buildModelRegistryQuery } from "../src/features/models/model-registry-state.ts";

const meta = {
  schema_version: 1,
  kind: "image_classification_dataset",
  classes: [
    { name: "cats", count: 90 },
    { name: "dogs", count: 10 },
  ],
  total_images: 100,
  total_bytes: 1234,
  format_counts: { png: 100 },
  dimensions: {
    min_width: 64, max_width: 128, mean_width: 96,
    min_height: 64, max_height: 128, mean_height: 96,
  },
  imbalance_ratio: 9,
  duplicate_group_count: 1,
  duplicate_image_count: 2,
  cross_class_duplicate_count: 1,
  dataset_fingerprint: "a".repeat(64),
  manifest_filename: "image_manifest.json",
  preview: [{ class_name: "cats", relative_path: "cats/a.png" }],
};

test("modality defaults to tabular and filters sessions", () => {
  const sessions = [
    { id: "1", modality: "image" },
    { id: "2", modality: "tabular" },
    { id: "3" },
  ];
  assert.equal(sessionModality(sessions[2]), "tabular");
  assert.deepEqual(filterSessionsByModality(sessions, "image").map((s) => s.id), ["1"]);
  assert.deepEqual(filterSessionsByModality(sessions, "tabular").map((s) => s.id), ["2", "3"]);
  assert.equal(filterSessionsByModality(sessions, "all").length, 3);
});

test("class distribution shares and quality notes", () => {
  const rows = classDistribution(meta);
  assert.equal(rows[0].share, 0.9);
  assert.equal(rows[1].count, 10);
  const notes = imageQualityNotes(meta).join(" ");
  assert.match(notes, /imbalanced \(9\.0:1\)/);
  assert.match(notes, /more than one class/);
});

test("recommended config uses pretrained weights for small datasets", () => {
  const config = recommendedImageConfig(meta);
  assert.equal(config.architecture, "mobilenet_v3_small");
  assert.equal(config.class_weighting, "balanced");
  assert.equal(config.pretrained, true);
  assert.equal(config.pretrained_weights, "MobileNet_V3_Small_Weights.IMAGENET1K_V1");
  assert.deepEqual(validateImageConfig(config), []);

  const large = recommendedImageConfig({
    ...meta, total_images: 9000, imbalance_ratio: 1,
    classes: [{ name: "a", count: 4500 }, { name: "b", count: 4500 }],
  });
  assert.equal(large.architecture, "efficientnet_b0");
  assert.equal(large.class_weighting, "none");
});

test("config validation bounds and explicit pretrained", () => {
  const config = recommendedImageConfig(meta);
  assert.ok(validateImageConfig({ ...config, epochs: 201 }).length > 0);
  assert.ok(validateImageConfig({ ...config, batch_size: 0 }).length > 0);
  assert.ok(
    validateImageConfig({ ...config, pretrained: true, pretrained_weights: null })
      .some((message) => message.includes("match the selected architecture")),
  );
  assert.deepEqual(
    validateImageConfig({ ...config, pretrained: true, pretrained_weights: "MobileNet_V3_Small_Weights.IMAGENET1K_V1" }),
    [],
  );
});

test("epoch history parsed from recorded run events only", () => {
  const events = [
    { event_type: "run.started", payload: {} },
    {
      event_type: "image.epoch",
      payload: { history: { epoch: 1, train_loss: 0.5, train_accuracy: 0.8, val_loss: 0.6, val_accuracy: 0.75 } },
    },
    {
      event_type: "image.epoch",
      payload: { history: { epoch: 0, train_loss: 0.9, train_accuracy: 0.6, val_loss: null, val_accuracy: null } },
    },
  ];
  const history = epochHistoryFromEvents(events);
  assert.deepEqual(history.map((point) => point.epoch), [0, 1]);
  assert.equal(history[0].valLoss, null);
  assert.equal(isTerminalRunStatus("succeeded"), true);
  assert.equal(isTerminalRunStatus("running"), false);
});

test("confusion cells, top confusions, curves, percent formatting", () => {
  const evaluation = {
    class_names: ["cats", "dogs"],
    confusion_matrix: [[8, 2], [1, 9]],
  };
  const cells = confusionCells(evaluation);
  assert.equal(cells[0][0].diagonal, true);
  assert.equal(cells[0][1].count, 2);
  assert.deepEqual(topConfusions(evaluation), [
    { actual: "cats", predicted: "dogs", count: 2 },
    { actual: "dogs", predicted: "cats", count: 1 },
  ]);
  assert.equal(curvePolyline([{ x: 0, y: 0 }, { x: 1, y: 1 }], 100, 50), "0.0,50.0 100.0,0.0");
  assert.equal(formatPercent(0.876), "87.6%");
  assert.equal(formatPercent(null), "—");
});

test("registry query carries modality and image task type", () => {
  const query = buildModelRegistryQuery({
    page: 1, pageSize: 25, search: "", taskType: "image_classification",
    modality: "image", sortBy: "created_at", sortOrder: "desc",
  });
  assert.match(query, /modality=image/);
  assert.match(query, /task_type=image_classification/);
});

test("image panels are mounted in existing pages, not a parallel section", () => {
  const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
  assert.match(read("../src/features/datasets/datasets-page.tsx"), /ImageTrainingPanel/);
  assert.match(read("../src/features/datasets/datasets-page.tsx"), /ModalitySwitch/);
  assert.match(read("../src/features/models/model-playground-page.tsx"), /ImagePlaygroundPanel/);
  assert.match(read("../src/features/models/model-registry-page.tsx"), /ModalitySwitch/);
  assert.match(read("../src/features/models/model-version-detail-page.tsx"), /ImageEvaluationPanel/);
  assert.match(read("../src/features/results/results-page.tsx"), /ImageResultsPanel/);
  assert.match(read("../src/features/image/image-api.ts"), /\/sessions\/image-upload/);
  assert.match(read("../src/features/image/image-api.ts"), /\/runs\/image/);
  assert.match(read("../src/features/image/image-api.ts"), /\/predict\/image\//);
});
