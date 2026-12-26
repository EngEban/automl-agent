import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";

import {
  buildAsyncImportRequest,
  canCancelImportJob,
  canRetryImportJob,
  isActiveImportJob,
  supportsAsyncImport,
} from "../src/features/datasets/dataset-lifecycle-state.ts";
import {
  defaultOnnxModelId,
  gradCamModelVersionId,
  imageModelIdentityLabel,
  runSelectionSummary,
} from "../src/features/image/image-state.ts";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");

test("async import support mirrors backend SUPPORTED matrix", () => {
  for (const source of ["url", "kaggle", "uci", "sample", "upload"]) {
    assert.equal(supportsAsyncImport("image", source), true, `image ${source}`);
  }
  for (const source of ["url", "kaggle", "upload"]) {
    assert.equal(supportsAsyncImport("tabular", source), true, `tabular ${source}`);
  }
  assert.equal(supportsAsyncImport("tabular", "uci"), false);
  assert.equal(supportsAsyncImport("tabular", "sample"), false);
});

test("async import request is allowlisted per source", () => {
  assert.deepEqual(
    buildAsyncImportRequest({
      modality: "tabular", sourceKind: "url", name: " churn ",
      reference: "https://example.com/data.csv", targetColumn: "churned",
    }),
    { request: { name: "churn", target_column: "churned", url: "https://example.com/data.csv" } },
  );
  assert.deepEqual(
    buildAsyncImportRequest({
      modality: "image", sourceKind: "kaggle", name: "cats",
      reference: "owner/cats", targetColumn: "ignored",
    }),
    { request: { name: "cats", kaggle_ref: "owner/cats" } },
  );
  assert.deepEqual(
    buildAsyncImportRequest({ modality: "image", sourceKind: "sample", name: "shapes" }),
    { request: { name: "shapes" } },
  );
  assert.match(
    buildAsyncImportRequest({ modality: "tabular", sourceKind: "uci", name: "x", reference: "17" }).error,
    /not supported/,
  );
  assert.match(
    buildAsyncImportRequest({ modality: "tabular", sourceKind: "url", name: "x", reference: "ftp://x" }).error,
    /HTTP/,
  );
  assert.match(
    buildAsyncImportRequest({ modality: "image", sourceKind: "uci", name: "x", reference: " " }).error,
    /UCI/,
  );
});

test("import job lifecycle helpers", () => {
  assert.equal(isActiveImportJob({ status: "queued" }), true);
  assert.equal(isActiveImportJob({ status: "cancelling" }), true);
  assert.equal(isActiveImportJob({ status: "succeeded" }), false);
  assert.equal(canCancelImportJob({ status: "running" }), true);
  assert.equal(canCancelImportJob({ status: "cancelling" }), false);
  assert.equal(canRetryImportJob({ status: "failed" }), true);
  assert.equal(canRetryImportJob({ status: "cancelled" }), true);
  assert.equal(canRetryImportJob({ status: "running" }), false);
});

test("Grad-CAM model comes from recorded errors, never latest model", () => {
  assert.equal(gradCamModelVersionId({ model_version_id: "mv-1" }), "mv-1");
  assert.equal(gradCamModelVersionId({ model_version_id: null }), null);
  assert.equal(gradCamModelVersionId(null), null);
  const panels = read("../src/features/image/image-panels.tsx");
  assert.doesNotMatch(panels, /latestModel/);
  assert.match(panels, /gradCamModelVersionId\(errors\)/);
  assert.match(panels, /getImageGradCam\(token, errorModelId/);
});

test("ONNX export shows and uses the selected model identity", () => {
  const models = [
    { id: "archived-1", lifecycle_status: "archived" },
    { id: "active-2", lifecycle_status: "candidate" },
  ];
  assert.equal(defaultOnnxModelId(models), "active-2");
  assert.equal(defaultOnnxModelId([models[0]]), "archived-1");
  assert.equal(defaultOnnxModelId([]), "");
  assert.equal(
    imageModelIdentityLabel({
      id: "mv-9", model_name: "cats", version: 3,
      image_architecture: "resnet18", lifecycle_status: "archived",
    }),
    "cats v3 · resnet18 · archived · mv-9",
  );
  const panels = read("../src/features/image/image-panels.tsx");
  assert.match(panels, /label="ONNX export model"/);
  assert.match(panels, /Export target: \{imageModelIdentityLabel\(onnxModel\)\}/);
  assert.match(panels, /exportImageModelOnnx\(token, onnxModel\.id\)/);
});

test("run comparison surfaces selection_* metrics when present", () => {
  assert.equal(
    runSelectionSummary({
      selection_split: "val", selection_macro_f1: 0.81234,
      selection_accuracy: 0.9, selection_sample_count: 120,
    }),
    "selection split val · selection macro F1 0.812 · selection accuracy 0.900 · selection samples 120",
  );
  assert.equal(runSelectionSummary({ selection_macro_f1: null }), null);
  assert.equal(runSelectionSummary(null), null);
  const panels = read("../src/features/image/image-panels.tsx");
  assert.match(panels, /runSelectionSummary\(row\.metrics\)/);
  const api = read("../src/features/image/image-api.ts");
  assert.match(api, /selection_macro_f1/);
});

test("versions/imports panel is shared by tabular and image details", () => {
  const page = read("../src/features/datasets/datasets-page.tsx");
  assert.match(page, /<DatasetVersionsImportsPanel/);
  assert.match(page, /modality=\{isImage \? "image" : "tabular"\}/);
  // Mounted outside the image-only branch (after FeatureExplorationPanel).
  assert.ok(
    page.indexOf("<DatasetVersionsImportsPanel")
      > page.indexOf("<FeatureExplorationPanel"),
  );
  const panel = read("../src/features/datasets/dataset-versions-imports-panel.tsx");
  assert.match(panel, /listDatasetVersions/);
  assert.match(panel, /createDatasetVersion/);
  assert.match(panel, /listDatasetImportJobs/);
  assert.match(panel, /cancelDatasetImportJob/);
  assert.match(panel, /retryDatasetImportJob/);
});

test("async import creation is wired in existing dialogs, sync preserved", () => {
  const dialog = read("../src/features/datasets/dataset-import-dialog.tsx");
  assert.match(dialog, /createDatasetImportJob/);
  assert.match(dialog, /Run in background \(asynchronous import job\)/);
  assert.match(dialog, /<ImportJobStatus/);
  // Synchronous paths remain.
  assert.match(dialog, /createSessionFromUrl/);
  assert.match(dialog, /createSessionFromUCI/);
  assert.match(dialog, /createSessionFromKaggle/);

  const page = read("../src/features/datasets/datasets-page.tsx");
  assert.match(page, /createDatasetImportUploadJob/);
  assert.match(page, /modality: "image"/);
  assert.match(page, /uploadImageDataset/); // sync image path preserved

  const upload = read("../src/features/dashboard/upload-dataset-dialog.tsx");
  assert.match(upload, /createDatasetImportUploadJob/);
  assert.match(upload, /modality: "tabular"/);
  assert.match(upload, /uploadDatasetSession/); // sync upload preserved

  const api = read("../src/features/datasets/dataset-api.ts");
  assert.match(api, /"\/sessions\/import-jobs"/);
  assert.match(api, /"\/sessions\/import-jobs\/upload"/);
  assert.match(api, /Idempotency-Key/);
});
