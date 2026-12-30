import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const page = read("../src/features/datasets/datasets-page.tsx");
const importer = read("../src/features/datasets/dataset-import-dialog.tsx");
const featurePanel = read("../src/features/datasets/feature-exploration-panel.tsx");
const styles = read("../src/app/globals.css");
const datasetStyles = styles.slice(styles.lastIndexOf("/* UI-04.1 — Dataset library"));

test("dataset library uses the prototype's search, lifecycle switch, table, and loaded-result hierarchy", () => {
  assert.match(page, /label={`Search \$\{archivedView \? "archived" : "active"\} datasets`}/);
  assert.match(page, /role="group" aria-label="Dataset lifecycle filter"/);
  assert.match(page, /aria-pressed={!archivedView}/);
  assert.match(page, /aria-pressed={archivedView}/);
  assert.match(page, /role="region" aria-label="Dataset sessions table" tabIndex={0}/);
  assert.match(page, /<th scope="col">Source<\/th>/);
  assert.match(page, /<th scope="col">Status<\/th>/);
  assert.match(page, /<th scope="col">Created<\/th>/);
  assert.match(page, /filteredSessions\.length\.toLocaleString\(intlLocale\(currentLocale\(\)\)\).*sessions\.length\.toLocaleString\(intlLocale\(currentLocale\(\)\)\)/s);
  assert.doesNotMatch(page, /Rows × columns/);
});

test("dataset row actions retain use, detail, rename, archive or restore, results, and guarded deletion", () => {
  assert.match(page, /workspace\/agent\?session_id=/);
  assert.match(page, /openSessionDetails\(session\.id\)/);
  assert.match(page, /beginRename\(session\)/);
  assert.match(page, /beginLifecycleAction\(session, "archive"\)/);
  assert.match(page, /beginLifecycleAction\(session, "restore"\)/);
  assert.match(page, /workspace\/results\?session_id=/);
  assert.match(page, /beginDelete\(session\)/);
  assert.match(page, /canConfirmDatasetDelete\(deletePreview, deleteConfirmation\)/);
});

test("import source tabs keep the four existing paths and feature analysis uses Carbon & Citrus chart tokens", () => {
  for (const source of ["Upload file", "From URL", "UCI repository", "Kaggle"]) {
    assert.ok(importer.includes(source), `expected import option ${source}`);
  }
  assert.match(importer, /role="group" aria-label="Import source"/);
  assert.match(importer, /onClick=\{openFileUpload\}/);
  assert.match(importer, /onClose\(\);\s*onUpload\(\)/);
  assert.match(importer, /selectSource\("url"\)/);
  assert.match(importer, /selectSource\("uci"\)/);
  assert.match(importer, /selectSource\("kaggle"\)/);
  assert.match(importer, /Retries are safe/);
  assert.match(featurePanel, /\/sessions\/\$\{encodeURIComponent\(session\.id\)\}\/feature-analysis/);
  assert.match(featurePanel, /var\(--chart-1\)/);
  assert.match(featurePanel, /var\(--chart-2\)/);
});

test("dataset presentation uses existing theme, focus, and responsive tokens", () => {
  assert.match(datasetStyles, /background: var\(--brand-lemon\)/);
  assert.match(datasetStyles, /color: var\(--text-primary\)/);
  assert.match(datasetStyles, /outline: 2px solid var\(--focus-ring\)/);
  assert.match(datasetStyles, /background: var\(--surface\)/);
  assert.match(datasetStyles, /var\(--font-family-mono\)/);
  assert.match(datasetStyles, /@media \(max-width: 760px\)/);
  assert.match(datasetStyles, /@media \(max-width: 560px\)/);
});
