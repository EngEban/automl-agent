import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  NOTEBOOK_PROVIDERS,
  notebookExportLabel,
  notebookExportNotice,
} from "../src/features/results/notebook-export-state.ts";

test("notebook export actions are labelled for download, Colab, and Kaggle", () => {
  assert.equal(notebookExportLabel("download"), "Download Notebook");
  assert.equal(notebookExportLabel("colab"), "Open in Colab");
  assert.equal(notebookExportLabel("kaggle"), "Open in Kaggle");
});

test("provider handoff is explicit that nothing was sent automatically", () => {
  assert.equal(NOTEBOOK_PROVIDERS.colab.url, "https://colab.research.google.com/");
  assert.equal(NOTEBOOK_PROVIDERS.kaggle.url, "https://www.kaggle.com/code");
  assert.match(notebookExportNotice("colab"), /not sent to Google automatically/);
  assert.match(notebookExportNotice("colab"), /Upload notebook/);
  assert.match(notebookExportNotice("kaggle"), /not sent to Kaggle automatically/);
  assert.match(notebookExportNotice("kaggle"), /Add Input/);
});

test("results page wires export with loading, failure, and duplicate guards", () => {
  const page = readFileSync(
    new URL("../src/features/results/results-page.tsx", import.meta.url),
    "utf8",
  );
  const api = readFileSync(
    new URL("../src/features/results/results-api.ts", import.meta.url),
    "utf8",
  );
  assert.match(api, /runs\/\$\{encodeURIComponent\(runId\)\}\/notebook\/export/);
  assert.match(page, /handleNotebookExport/);
  assert.match(page, /Preparing notebook/);
  assert.match(page, /Export failed: this run does not have complete saved reproducibility metadata/);
  assert.match(page, /disabled=\{Boolean\(downloadingArtifact\)\}/);
  assert.match(page, /window\.open\(NOTEBOOK_PROVIDERS\[environment\]\.url, "_blank", "noopener,noreferrer"\)/);
  assert.match(page, /dataset is never uploaded automatically/);
});
