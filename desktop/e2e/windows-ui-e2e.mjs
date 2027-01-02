// True UI end-to-end test for the installed Melyron Windows app.
//
// Drives the real Tauri window through tauri-driver (WebDriver ->
// msedgedriver -> WebView2), exactly like a user: first-run name,
// dataset upload through the dialog (real file input, real fetch
// from the tauri.localhost origin, so CORS/preflight regressions
// fail here), Standard AutoML training, completion, and the PDF
// report download. The API-level runtime smoke cannot see this
// class of failure because it never goes through the webview.
//
// No npm dependencies: Node 24 fetch + the WebDriver HTTP protocol.

import { mkdir, mkdtemp, readdir, readFile, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { uploadOutcomeFromText } from "./upload-outcome.mjs";
import {
  imageRunOutcome,
  isStablePdf,
  parseRunIds,
  runOutcome,
} from "./run-outcome.mjs";
import {
  corruptImageDatasetZip,
  imageDatasetZip,
  predictionPng,
} from "./image-fixture.mjs";
import { startProviderStub } from "./provider-stub.mjs";

const DRIVER = process.env.TAURI_DRIVER_URL ?? "http://127.0.0.1:4444";
const APP_PATH = required("MELYRON_APP_PATH");
const CSV_PATH = required("MELYRON_E2E_CSV");
const DIAG_DIR = process.env.MELYRON_E2E_DIAG ?? ".";
const DOWNLOADS_DIR = process.env.MELYRON_E2E_DOWNLOADS ?? "";
const ELEMENT_KEY = "element-6066-11e4-a52e-4f735466cecf";
const startedAt = Date.now();
const evidence = { steps: [], result: "running" };

function required(name) {
  const value = process.env[name];
  if (!value) throw new Error(`Missing required env ${name}`);
  return value;
}

function log(step) {
  const elapsed = Math.round((Date.now() - startedAt) / 1000);
  console.log(`[windows-ui-e2e +${elapsed}s] ${step}`);
  evidence.steps.push({ step, elapsedSeconds: elapsed });
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let sessionId = null;

async function wd(method, path, body) {
  const response = await fetch(`${DRIVER}${path}`, {
    method,
    headers: { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error(`WebDriver ${method} ${path} -> HTTP ${response.status}: ${text.slice(0, 500)}`);
  }
  if (!response.ok || parsed.value?.error) {
    const detail = parsed.value?.message ?? text.slice(0, 500);
    throw new Error(`WebDriver ${method} ${path} failed: ${detail}`);
  }
  return parsed.value;
}

const exec = (script, args = []) =>
  wd("POST", `/session/${sessionId}/execute/sync`, { script, args });

const bodyText = () => exec("return document.body ? document.body.innerText : ''");

async function findByXpath(xpath) {
  try {
    const element = await wd("POST", `/session/${sessionId}/element`, {
      using: "xpath",
      value: xpath,
    });
    return element[ELEMENT_KEY];
  } catch {
    return null;
  }
}

const buttonByText = (text) =>
  findByXpath(
    `//button[contains(normalize-space(.), ${JSON.stringify(text)}) and not(@disabled)]`,
  );

async function click(elementId, label) {
  log(`Click: ${label}`);
  await wd("POST", `/session/${sessionId}/element/${elementId}/click`, {});
}

async function type(elementId, text, label) {
  log(`Type ${label}: ${text}`);
  await wd("POST", `/session/${sessionId}/element/${elementId}/click`, {});
  await wd("POST", `/session/${sessionId}/element/${elementId}/value`, { text });
}

// Poll a condition instead of sleeping fixed amounts; on timeout,
// fail with the visible page text so the CI log shows what the
// user would have seen.
async function waitFor(label, timeoutSeconds, probe) {
  const deadline = Date.now() + timeoutSeconds * 1000;
  let lastError = null;
  while (Date.now() < deadline) {
    try {
      const value = await probe();
      if (value) return value;
    } catch (error) {
      lastError = error;
    }
    await sleep(2000);
  }
  const text = await bodyText().catch(() => "(page text unavailable)");
  throw new Error(
    `Timed out after ${timeoutSeconds}s waiting for: ${label}` +
      (lastError ? ` (last error: ${lastError.message})` : "") +
      `\n--- visible page text ---\n${text.slice(0, 4000)}`,
  );
}

const waitForButton = (text, timeoutSeconds = 120) =>
  waitFor(`button "${text}"`, timeoutSeconds, () => buttonByText(text));

const waitForText = (pattern, timeoutSeconds, label) =>
  waitFor(label ?? `text ${pattern}`, timeoutSeconds, async () => {
    const text = await bodyText();
    return pattern.test(text) ? text : null;
  });

async function screenshot(name) {
  try {
    const base64 = await wd("GET", `/session/${sessionId}/screenshot`);
    await mkdir(DIAG_DIR, { recursive: true });
    await writeFile(join(DIAG_DIR, name), Buffer.from(base64, "base64"));
    log(`Screenshot saved: ${name}`);
  } catch (error) {
    console.warn(`Screenshot failed: ${error.message}`);
  }
}

// Set a React-controlled input/select value the way React expects.
async function setFieldValue(selectorDescription, finderScript, value) {
  const ok = await exec(
    `const el = (${finderScript});
     if (!el) return false;
     const proto = el.tagName === 'SELECT'
       ? window.HTMLSelectElement.prototype
       : window.HTMLInputElement.prototype;
     const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
     setter.call(el, ${JSON.stringify(value)});
     el.dispatchEvent(new Event('input', { bubbles: true }));
     el.dispatchEvent(new Event('change', { bubbles: true }));
     return el.value === ${JSON.stringify(value)};`,
  );
  if (!ok) throw new Error(`Could not set ${selectorDescription} to ${value}`);
  log(`Set ${selectorDescription} = ${value}`);
}

// The Agent Workspace does not auto-select a freshly uploaded
// dataset, and its session control is the DatasetPicker search +
// result buttons, not a <select>. Until the user picks the
// session there, Analysis Studio renders but every start button
// stays disabled (the exact timeout this journey hit in CI:
// "Train without an AI key" text present, button never enabled).
// Select it the way a user does: search the picker, click the
// penguins result, then require the Train button to enable.
async function selectUploadedDataset() {
  const alreadySelected = await findByXpath(
    "//div[contains(@class,'dataset-picker')]//button[@aria-pressed='true' and contains(normalize-space(.), 'penguins')]",
  );
  if (alreadySelected) {
    log("Uploaded dataset already selected in DatasetPicker");
    return;
  }
  const searchInput = await waitFor("dataset picker search input", 120, () =>
    findByXpath("//input[@placeholder='Search all owned datasets']"),
  );
  await type(searchInput, "penguins", "dataset picker search");
  const result = await waitFor("penguins dataset picker result", 120, () =>
    findByXpath(
      "//div[contains(@class,'dataset-picker')]//button[contains(normalize-space(.), 'penguins') and not(@disabled)]",
    ),
  );
  await click(result, "Select penguins dataset session");
  await waitFor("dataset session selected (Train button enabled)", 120, async () => {
    const pressed = await findByXpath(
      "//div[contains(@class,'dataset-picker')]//button[@aria-pressed='true' and contains(normalize-space(.), 'penguins')]",
    );
    const train = await buttonByText("Train without an AI key");
    return pressed && train ? true : null;
  });
  log("Uploaded dataset selected through DatasetPicker");
}


// Snapshot the run-monitor panel: its own text plus every run id
// the DOM exposes (monitor code title, results/reports links).
// Success is bound to a run id that did not exist before the
// start click (run-outcome.mjs); generic "Completed" page text
// from a previous run can never pass.
async function monitorSnapshot() {
  const snap = await exec(
    `const panel = document.querySelector('.run-monitor-panel');
     return {
       monitorText: panel ? panel.innerText : '',
       codeTitles: [...document.querySelectorAll('.run-monitor-panel code[title]')]
         .map((el) => el.getAttribute('title')),
       hrefs: [...document.querySelectorAll('a[href*="run_id="]')]
         .map((el) => el.getAttribute('href')),
     };`,
  );
  return { monitorText: snap.monitorText, runIds: parseRunIds(snap) };
}

async function waitForRunOutcome(beforeIds, label) {
  const outcome = await waitFor(`${label} terminal outcome (new run id)`, 900, async () => {
    const snap = await monitorSnapshot();
    return runOutcome({ beforeIds, currentIds: snap.runIds, monitorText: snap.monitorText });
  });
  if (outcome.kind !== "success") {
    throw new Error(`${label} run ${outcome.runId} did not succeed: ${outcome.detail}`);
  }
  log(`${label} proven for run ${outcome.runId}`);
  return outcome.runId;
}

async function main() {
  log(`Creating WebDriver session for installed app: ${APP_PATH}`);
  const session = await wd("POST", "/session", {
    capabilities: {
      alwaysMatch: {
        browserName: "wry",
        "tauri:options": { application: APP_PATH },
      },
    },
  });
  sessionId = session.sessionId;
  if (!sessionId) throw new Error("tauri-driver returned no sessionId");

  // Performance profiling for the whole journey: long tasks are
  // the main-thread stalls a user feels as lag, independent of
  // how much RAM the machine has.
  await exec(
    `window.__e2eLongTasks = [];
     try {
       new PerformanceObserver((list) => {
         for (const entry of list.getEntries()) {
           window.__e2eLongTasks.push(Math.round(entry.duration));
         }
       }).observe({ entryTypes: ['longtask'] });
     } catch {}
     return true;`,
  ).catch(() => {});

  // First launch is slow: sidecar cold start + local session boot.
  await waitForText(
    /What should we call you\?|Import dataset|Dashboard/,
    300,
    "app shell (name prompt or dashboard)",
  );
  await screenshot("01-launched.png");

  // First-run name prompt (name-only entry, no email/password).
  const nameInput = await findByXpath("//input[@placeholder='Your name']");
  if (nameInput) {
    await type(nameInput, "E2E Tester", "display name");
    await click(await waitForButton("Start", 30), "Start (save name)");
  } else {
    log("No name prompt (returning user); continuing");
  }

  // Dashboard -> import dialog -> file upload dialog.
  await click(await waitForButton("Import dataset", 180), "Import dataset");
  await click(
    await waitForButton("Continue to file upload", 60),
    "Continue to file upload",
  );
  await waitForText(/Upload tabular dataset/, 60, "upload dialog");

  // Real file selection through the file input.
  const fileInput = await waitFor("file input", 60, () =>
    findByXpath("//input[@type='file']"),
  );
  log(`Selecting CSV file: ${CSV_PATH}`);
  await wd("POST", `/session/${sessionId}/element/${fileInput}/value`, {
    text: CSV_PATH,
  });

  // Dataset name auto-fills from the file name; set the target.
  const targetInput = await findByXpath(
    "//input[contains(@placeholder, 'churned')]",
  );
  if (targetInput) await type(targetInput, "species", "target column");
  await screenshot("02-upload-form.png");

  await click(
    await waitForButton("Create dataset session", 60),
    "Create dataset session",
  );

  // The regression gate: the upload fetch leaves the webview
  // origin, so a CORS/preflight break surfaces here as the
  // "could not confirm" error instead of success. The saved-retry
  // label is the in-flight state, not a failure (upload-outcome.mjs).
  const uploadOutcome = await waitFor(
    "upload success or explicit error",
    240,
    async () => uploadOutcomeFromText(await bodyText()),
  );
  if (uploadOutcome !== "success") {
    throw new Error(`Dataset upload failed in the UI: ${uploadOutcome}`);
  }
  log("Upload proven through the real UI");
  await screenshot("03-upload-success.png");
  await click(await waitForButton("Done", 30), "Done");

  // Open the Agent Workspace (Analysis Studio) for this session.
  const agentLink = await waitFor("Agent Workspace sidebar link", 60, () =>
    findByXpath(
      "//nav[contains(@class,'sidebar-navigation')]//a[@href='/workspace/agent']",
    ),
  );
  await click(agentLink, "Agent Workspace");
  await waitForText(/Train without an AI key/, 180, "Analysis Studio");

  // Pick the uploaded session through the DatasetPicker (search +
  // result button); without this the Train button stays disabled.
  await selectUploadedDataset();
  const hasSpeciesOption = await waitFor("species target option", 120, async () => {
    const found = await exec(
      `return [...document.querySelectorAll('select option')]
         .some((o) => o.value === 'species' || o.textContent.trim() === 'species');`,
    );
    return found ? true : null;
  });
  if (hasSpeciesOption) {
    await setFieldValue(
      "target column select",
      `[...document.querySelectorAll('select')].find((s) =>
         [...s.options].some((o) => o.value === 'species'))`,
      "species",
    );
  }
  await screenshot("04-analysis-studio.png");

  const beforeStandard = (await monitorSnapshot()).runIds;
  await click(
    await waitForButton("Train without an AI key", 120),
    "Train without an AI key (Standard AutoML)",
  );
  evidence.standardRunId = await waitForRunOutcome(beforeStandard, "Standard AutoML");
  await screenshot("05-training-complete.png");

  // Reports page: a real PDF report must be listed and downloadable.
  // There is no Reports item in the sidebar; it is reached from the
  // run monitor's result links. Batch 06 navigation honesty: that
  // link must exist and be clicked — direct navigation is never a
  // substitute for a missing UI element.
  const reportsLink = await waitFor("Reports link in run monitor", 60, () =>
    findByXpath("//a[starts-with(@href, '/workspace/reports')]"),
  );
  await click(reportsLink, "Reports (run monitor link)");
  await waitForText(/report/i, 120, "reports page");
  const downloadButton = await waitForButton("Download PDF", 120);
  await screenshot("06-reports.png");

  if (DOWNLOADS_DIR) {
    const before = new Set(await readdir(DOWNLOADS_DIR).catch(() => []));
    await click(downloadButton, "Download report");
    const pdf = await waitFor("downloaded PDF file", 120, async () => {
      const names = await readdir(DOWNLOADS_DIR).catch(() => []);
      for (const name of names) {
        if (before.has(name) || !/\.pdf$/i.test(name)) continue;
        const path = join(DOWNLOADS_DIR, name);
        const info = await stat(path);
        if (info.size > 0) return { name, path, size: info.size };
      }
      return null;
    });
    // Download must be complete: size stable across a re-stat and
    // no partial-download sibling left behind; an HTML error page
    // saved as .pdf fails the signature check (isStablePdf).
    await sleep(2000);
    const settled = await stat(pdf.path);
    const partials = (await readdir(DOWNLOADS_DIR).catch(() => []))
      .filter((name) => /\.(crdownload|part|download)$/i.test(name));
    const header = (await readFile(pdf.path)).subarray(0, 5).toString("latin1");
    if (partials.length > 0) {
      throw new Error(`Report download left partial files: ${partials.join(", ")}`);
    }
    if (!isStablePdf({ sizeBefore: pdf.size, sizeAfter: settled.size, header })) {
      throw new Error(
        `Downloaded report is not a stable real PDF (header ${header}, ${pdf.size} -> ${settled.size} bytes)`,
      );
    }
    evidence.report = {
      file: pdf.name, sizeBytes: settled.size, signature: header,
      runId: evidence.standardRunId ?? null,
    };
    log(`PDF report download proven: ${pdf.name} (${pdf.size} bytes)`);
  } else {
    log("DOWNLOADS_DIR not set; report download click skipped");
  }

  await featureTour();
  await displayTour();
  await extraAnalysisModes();
  await imageJourney();
  await agentJourney();
  await restartPersistence();

  evidence.result = "passed";
  log("Windows UI E2E passed");
}

// --- Batch 05b helpers -------------------------------------------------
// Exact-text button (the contains-match buttonByText would also
// match e.g. "Predict one record" when looking for "Predict"),
// optionally scoped to the open <dialog> (the image/provider
// dialogs reuse page-level labels like "Add image dataset").
const exactButton = (text, { inDialog = false } = {}) =>
  findByXpath(
    `${inDialog ? "//dialog[@open]" : ""}//button[normalize-space(.)=${JSON.stringify(text)} and not(@disabled)]`,
  );

const waitForExactButton = (text, timeoutSeconds = 120, options) =>
  waitFor(`button "${text}"`, timeoutSeconds, () => exactButton(text, options));

// Finder script for a labelled field (TextInput/SelectField render
// <label htmlFor> + control; CheckboxField wraps its input).
const fieldFinder = (label) =>
  `(() => {
     const wanted = ${JSON.stringify(label)};
     const labels = [...document.querySelectorAll('label')];
     const match = labels.find((l) =>
       l.textContent.trim().replace(/\\s*\\*$/, '') === wanted);
     if (!match) return null;
     if (match.htmlFor) {
       const byId = document.getElementById(match.htmlFor);
       if (byId) return byId;
     }
     return match.querySelector('input, select, textarea')
       ?? match.closest('.field')?.querySelector('input, select, textarea')
       ?? null;
   })()`;

async function setLabelledField(label, value) {
  await waitFor(`field "${label}"`, 120, async () => {
    const found = await exec(`return Boolean(${fieldFinder(label)});`);
    return found ? true : null;
  });
  await setFieldValue(`field "${label}"`, fieldFinder(label), value);
}

async function labelledFieldValue(label) {
  return exec(
    `const el = ${fieldFinder(label)};
     return el ? (el.type === 'checkbox' ? el.checked : el.value) : null;`,
  );
}

// Tag a labelled file input so WebDriver can address it exactly
// (several file inputs can share a page).
async function fileInputByLabel(label) {
  const tag = `e2e-${label.toLowerCase().replaceAll(/[^a-z0-9]+/g, "-")}`;
  await waitFor(`file input "${label}"`, 120, async () => {
    const tagged = await exec(
      `const el = ${fieldFinder(label)};
       if (!el) return false;
       el.dataset.e2eTag = ${JSON.stringify(tag)};
       return true;`,
    );
    return tagged ? true : null;
  });
  return findByXpath(`//input[@data-e2e-tag='${tag}']`);
}

async function selectFileByLabel(label, path) {
  const input = await fileInputByLabel(label);
  log(`Selecting file for "${label}": ${path}`);
  await wd("POST", `/session/${sessionId}/element/${input}/value`, { text: path });
}

async function closeOpenDialog() {
  const close = await findByXpath(
    "//dialog[@open]//button[contains(@aria-label, 'Close')]",
  );
  if (close) {
    await click(close, "Close dialog");
    await waitFor("dialog closed", 30, async () => {
      const stillOpen = await findByXpath("//dialog[@open]");
      return stillOpen ? null : true;
    });
  }
}

// Snapshot the image training card only (heading-anchored), so
// generic "completed" text elsewhere in the details dialog can
// never satisfy the image oracle.
async function imagePanelSnapshot() {
  const snap = await exec(
    `const heading = [...document.querySelectorAll('h3')]
       .find((h) => h.textContent.trim() === 'Train image classifier');
     // The training panel is a <section class="card">; scoping to
     // it keeps the session-reference code title and other panels'
     // status words out of the oracle.
     const root = heading?.closest('section.card') ?? document.body;
     return {
       panelText: root.innerText ?? '',
       codeTitles: [...root.querySelectorAll('code[title]')]
         .map((el) => el.getAttribute('title')),
       hrefs: [],
     };`,
  );
  return { panelText: snap.panelText, runIds: parseRunIds(snap) };
}

async function waitForImageOutcome(beforeIds, expect, label, timeoutSeconds) {
  const outcome = await waitFor(
    `${label} terminal outcome (new run id)`,
    timeoutSeconds,
    async () => {
      const snap = await imagePanelSnapshot();
      return imageRunOutcome({
        beforeIds,
        currentIds: snap.runIds,
        panelText: snap.panelText,
        expect,
      });
    },
  );
  if (outcome.kind !== "success") {
    throw new Error(`${label} run ${outcome.runId} did not reach ${expect}: ${outcome.detail}`);
  }
  log(`${label} proven for run ${outcome.runId} (${outcome.epochCount} epoch(s) recorded)`);
  return outcome;
}

// Batch 05b (D): the full image-classification journey in the
// installed window — corrupt ZIP rejected, preview counts,
// duplicate counted, extraction/class distribution/preview in the
// details dialog, smallest CPU training (MobileNetV3 Small,
// 1 epoch, 32px, pretrained OFF asserted before start), terminal
// completion bound to a new run id with recorded epochs,
// prediction on a fixture image, then a second run cancelled
// through the UI. Fixture is generated at runtime (image-fixture
// .mjs): 2 classes x 12 unique 32x32 PNGs + 1 duplicate copy.
async function imageJourney() {
  const dir = await mkdtemp(join(tmpdir(), "melyron-e2e-image-"));
  const goodZip = join(dir, "e2e-shapes.zip");
  const corruptZip = join(dir, "e2e-shapes-corrupt.zip");
  const predictPath = join(dir, "predict-circle.png");
  await writeFile(goodZip, imageDatasetZip());
  await writeFile(corruptZip, corruptImageDatasetZip());
  await writeFile(predictPath, predictionPng());

  await gotoRoute("/workspace/datasets", "Datasets (image)", /Add image dataset/i);
  await click(await waitForExactButton("Add image dataset"), "Add image dataset");
  await waitForText(/Add image classification dataset/, 60, "image upload dialog");

  // Corrupt image: backend import rejects the whole archive, so
  // the UI must show the import error and create nothing.
  await setLabelledField("Dataset name", "e2e-shapes-corrupt");
  await selectFileByLabel("Image ZIP archive", corruptZip);
  await click(
    await waitForExactButton("Add image dataset", 60, { inDialog: true }),
    "Add image dataset (corrupt ZIP)",
  );
  await waitForText(
    /Import failed[\s\S]*corrupted or not a valid/i,
    120,
    "corrupt image import error",
  );
  log("Corrupt image ZIP rejected in UI with explicit error");
  await screenshot("15-image-corrupt-rejected.png");

  // Good fixture: preview first (counts after dedupe), then import.
  await setLabelledField("Dataset name", "e2e-shapes");
  await selectFileByLabel("Image ZIP archive", goodZip);
  await click(
    await waitForExactButton("Preview layout", 60, { inDialog: true }),
    "Preview layout",
  );
  await waitForText(
    /24 images · circles 12, squares 12/,
    120,
    "archive preview counts (24 images, circles 12, squares 12)",
  );
  log("Image archive preview proven: 24 images, circles 12, squares 12");
  await click(
    await waitForExactButton("Add image dataset", 60, { inDialog: true }),
    "Add image dataset (good ZIP)",
  );
  await waitForText(
    /“e2e-shapes” was added to your dataset sessions/,
    180,
    "image dataset created notice",
  );
  log("Image dataset import proven through the real UI");

  // Details dialog: extraction counts, classes, preview, duplicate.
  const details = await waitFor("e2e-shapes Details button", 120, () =>
    findByXpath(
      "//tr[contains(., 'e2e-shapes')]//button[normalize-space(.)='Details']",
    ),
  );
  await click(details, "e2e-shapes Details");
  await waitForText(/Train image classifier/, 180, "image training panel");
  const dialogText = await exec(
    "return document.querySelector('dialog[open]')?.innerText ?? ''",
  );
  for (const [pattern, label] of [
    [/Images\s*\n?24/, "24 images extracted"],
    [/Classes\s*\n?2/, "2 classes"],
    [/circles/, "circles class listed"],
    [/squares/, "squares class listed"],
    [/Duplicates: 1/, "duplicate copy counted (Duplicates: 1)"],
    [/Cross-class duplicates: 0/, "no cross-class duplicates"],
  ]) {
    if (!pattern.test(dialogText)) {
      throw new Error(`Image details missing ${label}: ${dialogText.slice(0, 2000)}`);
    }
  }
  const previewCount = await exec(
    `return [...document.querySelectorAll('dialog[open] img')]
       .filter((img) => /Example from class/.test(img.alt)).length;`,
  );
  if (!(previewCount > 0)) {
    throw new Error("Image preview thumbnails did not render in details dialog");
  }
  log(`Image details proven: counts/classes/duplicate + ${previewCount} previews`);
  await screenshot("16-image-details.png");

  // Smallest CPU training the UI allows: MobileNetV3 Small
  // (desktop default for <500 images), 1 epoch, 32px, batch 8,
  // device CPU, pretrained OFF (asserted: no weights download).
  const architecture = await labelledFieldValue("Architecture");
  if (architecture !== "mobilenet_v3_small") {
    await setLabelledField("Architecture", "mobilenet_v3_small");
  }
  await setLabelledField("Epochs (passes over your images)", "1");
  const summary = await findByXpath(
    "//dialog[@open]//summary[contains(normalize-space(.), 'Advanced training settings')]",
  );
  if (summary) await click(summary, "Advanced training settings");
  await setLabelledField("Image size", "32");
  await setLabelledField("Batch size", "8");
  await setLabelledField("Device", "cpu");
  const pretrained = await labelledFieldValue(
    "Use pretrained weights (explicit download)",
  );
  if (pretrained !== false) {
    throw new Error(
      `Pretrained weights must default OFF on desktop, got ${pretrained}`,
    );
  }
  log("Image config proven: mobilenet_v3_small, 1 epoch, 32px, CPU, pretrained OFF");

  const beforeImage = (await imagePanelSnapshot()).runIds;
  const imageStartedAt = Date.now();
  await click(
    await waitForExactButton("Start training", 60, { inDialog: true }),
    "Start training (image)",
  );
  const imageOutcome = await waitForImageOutcome(
    beforeImage,
    "completed",
    "Image training",
    900,
  );
  evidence.image = {
    runId: imageOutcome.runId,
    epochCount: imageOutcome.epochCount,
    trainingSeconds: Math.round((Date.now() - imageStartedAt) / 1000),
    storedImages: 24,
    classes: ["circles", "squares"],
    duplicateCopies: 1,
    pretrained: false,
  };
  await screenshot("17-image-training-complete.png");
  await closeOpenDialog();

  // Prediction on a fixture image through the Playground image mode.
  await gotoRoute("/workspace/playground", "Playground (image)", /playground|predict/i);
  const imageMode = await waitFor("Playground Image modality switch", 60, () =>
    findByXpath(
      "//div[@role='group' and @aria-label='Playground modality']" +
        "//button[normalize-space(.)='Image']",
    ),
  );
  await click(imageMode, "Playground Image mode");
  await waitForText(/Image model version/, 120, "image playground panel");
  const imageModelId = await waitFor("registered image model option", 120, async () => {
    const value = await exec(
      `const label = [...document.querySelectorAll('label')]
         .find((l) => l.textContent.trim() === 'Image model version');
       const select = label?.htmlFor
         ? document.getElementById(label.htmlFor) : null;
       if (!select) return null;
       const option = [...select.options].find((o) => o.value && !o.disabled);
       if (!option) return null;
       const setter = Object.getOwnPropertyDescriptor(
         window.HTMLSelectElement.prototype, 'value').set;
       setter.call(select, option.value);
       select.dispatchEvent(new Event('input', { bubbles: true }));
       select.dispatchEvent(new Event('change', { bubbles: true }));
       return option.value;`,
    );
    return value || null;
  });
  await selectFileByLabel("Image file", predictPath);
  await click(await waitForExactButton("Predict", 60), "Predict (image)");
  await waitFor("image prediction result", 180, async () => {
    const text = await bodyText();
    if (/Could not predict|Prediction failed/i.test(text)) {
      throw new Error(`Image prediction failed: ${text.slice(0, 1500)}`);
    }
    return /1\/1 succeeded/.test(text) &&
      /Predicted\s*(circles|squares)/.test(text) &&
      /confidence\s*\d/.test(text)
      ? true
      : null;
  });
  evidence.image.modelVersionId = imageModelId;
  evidence.image.prediction = true;
  log(`Image prediction proven with model ${imageModelId}`);
  await screenshot("18-image-prediction.png");

  // Cancel path: a second, long run cancelled through the UI,
  // bound to its own new run id. 100 epochs of 24 tiny images
  // cannot finish before the cancel click lands; if cancel were
  // broken this would time out instead of passing.
  await gotoRoute("/workspace/datasets", "Datasets (image cancel)", /e2e-shapes/i);
  const detailsAgain = await waitFor("e2e-shapes Details button (cancel)", 120, () =>
    findByXpath(
      "//tr[contains(., 'e2e-shapes')]//button[normalize-space(.)='Details']",
    ),
  );
  await click(detailsAgain, "e2e-shapes Details (cancel run)");
  await waitForText(/Train image classifier/, 180, "image training panel (cancel)");
  await setLabelledField("Epochs (passes over your images)", "100");
  const beforeCancel = (await imagePanelSnapshot()).runIds;
  await click(
    await waitForExactButton("Start training", 60, { inDialog: true }),
    "Start training (image, to cancel)",
  );
  await click(
    await waitForExactButton("Cancel run", 180, { inDialog: true }),
    "Cancel run (image)",
  );
  const cancelOutcome = await waitForImageOutcome(
    beforeCancel,
    "cancelled",
    "Image training cancel",
    300,
  );
  evidence.image.cancelledRunId = cancelOutcome.runId;
  await screenshot("19-image-cancelled.png");
  await closeOpenDialog();
}

// Batch 05b (I): Pipeline Agent execution through a real local
// provider profile pointed at an in-process OpenAI-compatible
// stub (provider-stub.mjs). No app code change, no backdoor, no
// real key: this is the shipped Ollama loopback path. Success
// run (inspect -> rerun_pipeline -> final) is bound to a new run
// id by the same monitor oracle; then the stub is switched to
// HTTP 500 and the failure must surface as a failed run with an
// understandable provider error, not a hang or fake success.
async function agentJourney() {
  const stub = await startProviderStub();
  try {
    await gotoRoute(
      "/workspace/settings/ai-providers",
      "AI Providers (stub)",
      /provider/i,
    );
    const addButton =
      (await exactButton("Add your first provider")) ??
      (await waitForExactButton("Add provider"));
    await click(addButton, "Add provider");
    await waitForText(/Add provider profile/, 60, "provider profile dialog");
    await setLabelledField("Provider", "ollama");
    await setLabelledField("Profile name", "E2E local stub");
    // qwen3 family: a model identifier the backend accepts for
    // native tool calling; the stub answers for any model.
    await setLabelledField("Model ID", "qwen3:e2e-stub");
    await setLabelledField("Base URL", stub.baseUrl);
    await click(
      await waitForExactButton("Add provider", 60, { inDialog: true }),
      "Add provider (submit stub profile)",
    );
    await waitForText(/E2E local stub/, 120, "stub provider profile listed");
    log(`Stub provider profile created against ${stub.baseUrl}`);

    await click(await waitForExactButton("Test connection", 60), "Test connection");
    await waitForText(/Connection test passed/, 180, "stub connection test passed");
    log("Provider connection + capability probes passed against stub");

    const activate = await exactButton("Activate for Pipeline");
    if (activate) {
      await click(activate, "Activate for Pipeline");
      await waitForText(/Pipeline provider activated|Active for Pipeline/, 120, "stub activated");
    } else {
      await waitForText(/Active for Pipeline/, 60, "stub already active for Pipeline");
    }
    await screenshot("20-provider-stub.png");

    // Agent success run on the penguins dataset.
    await gotoRoute("/workspace/agent", "Agent Workspace (agent run)", /Train without|ANALYSIS STUDIO/i, 180);
    await selectUploadedDataset();
    await setSpeciesTarget();
    const beforeAgent = (await monitorSnapshot()).runIds;
    const agentStartedAt = Date.now();
    await click(
      await waitForButton("Start with Agent", 120),
      "Start with Agent (stub provider)",
    );
    const agentRunId = await waitForRunOutcome(beforeAgent, "Pipeline Agent");
    const kinds = stub.requests.map((request) => request.kind);
    for (const required of ["probe-chat", "probe-tools", "probe-json", "agent-inspect", "agent-rerun", "agent-final"]) {
      if (!kinds.includes(required)) {
        throw new Error(
          `Stub never saw ${required}; saw: ${kinds.join(", ")}`,
        );
      }
    }
    evidence.agent = {
      runId: agentRunId,
      seconds: Math.round((Date.now() - agentStartedAt) / 1000),
      stubRequestKinds: kinds,
    };
    log(`Pipeline Agent execution proven for run ${agentRunId} via local stub`);
    await screenshot("21-agent-complete.png");

    // Failure path: stub returns HTTP 500; the run must fail
    // terminally with a provider error the user can understand.
    stub.setMode("error");
    const beforeFailure = (await monitorSnapshot()).runIds;
    await click(
      await waitForButton("Start with Agent", 120),
      "Start with Agent (stub forced error)",
    );
    const failure = await waitFor(
      "agent failure outcome (new run id)",
      300,
      async () => {
        const snap = await monitorSnapshot();
        return runOutcome({
          beforeIds: beforeFailure,
          currentIds: snap.runIds,
          monitorText: snap.monitorText,
        });
      },
    );
    if (failure.kind !== "error") {
      throw new Error(
        `Forced provider error unexpectedly succeeded: ${JSON.stringify(failure)}`,
      );
    }
    const pageText = await bodyText();
    if (!/provider|Ollama|connection|failed/i.test(pageText)) {
      throw new Error("Agent failure showed no understandable provider error");
    }
    evidence.agent.failureRunId = failure.runId;
    evidence.agent.failureDetail = failure.detail.slice(0, 500);
    log(`Pipeline Agent failure path proven for run ${failure.runId}`);
    await screenshot("22-agent-failure.png");
    stub.setMode("ok");
  } finally {
    await stub.close().catch(() => {});
  }
}

async function setSpeciesTarget() {
  const hasSpecies = await exec(
    `return [...document.querySelectorAll('select option')]
       .some((o) => o.value === 'species');`,
  );
  if (hasSpecies) {
    await setFieldValue(
      "target column select",
      `[...document.querySelectorAll('select')].find((s) =>
         [...s.options].some((o) => o.value === 'species'))`,
      "species",
    );
  }
}

// Persistence across a real app restart: delete the WebDriver
// session (closes the installed app) and create a fresh one
// against the same install + data directory. The name prompt
// must not return, and the image dataset, its model, and the
// stub provider profile must still be there.
async function restartPersistence() {
  log("Restarting installed app for persistence proof");
  await wd("DELETE", `/session/${sessionId}`).catch(() => {});
  sessionId = null;
  // Graceful sidecar shutdown + single-instance release can take
  // a while; retry session creation instead of racing it.
  let session = null;
  let lastError = null;
  for (let attempt = 0; attempt < 24 && !session; attempt += 1) {
    await sleep(5000);
    try {
      session = await wd("POST", "/session", {
        capabilities: {
          alwaysMatch: {
            browserName: "wry",
            "tauri:options": { application: APP_PATH },
          },
        },
      });
    } catch (error) {
      lastError = error;
      log(`Restart session attempt ${attempt + 1} not ready: ${error.message.slice(0, 200)}`);
    }
  }
  if (!session) {
    throw new Error(`App did not relaunch after restart: ${lastError?.message}`);
  }
  sessionId = session.sessionId;
  if (!sessionId) throw new Error("tauri-driver returned no sessionId on restart");
  await waitForText(/Import dataset|Dashboard|Melyron/, 300, "app shell after restart");
  const namePrompt = await findByXpath("//input[@placeholder='Your name']");
  if (namePrompt) {
    throw new Error("First-run name prompt returned after restart; entry not persisted");
  }
  await gotoRoute("/workspace/datasets", "Datasets (after restart)", /e2e-shapes/i, 180);
  // Image model persistence via the Playground image mode (the
  // registry list paginates; the playground lists every ready
  // image model version).
  await gotoRoute("/workspace/playground", "Playground (after restart)", /playground|predict/i, 180);
  const imageMode = await waitFor("Playground Image modality switch (restart)", 60, () =>
    findByXpath(
      "//div[@role='group' and @aria-label='Playground modality']" +
        "//button[normalize-space(.)='Image']",
    ),
  );
  await click(imageMode, "Playground Image mode (after restart)");
  await waitFor("image model option after restart", 120, async () => {
    const found = await exec(
      `const label = [...document.querySelectorAll('label')]
         .find((l) => l.textContent.trim() === 'Image model version');
       const select = label?.htmlFor
         ? document.getElementById(label.htmlFor) : null;
       return select && [...select.options].some((o) => o.value && !o.disabled)
         ? true : null;`,
    );
    return found ? true : null;
  });
  await gotoRoute(
    "/workspace/settings/ai-providers",
    "AI Providers (after restart)",
    /E2E local stub/,
    180,
  );
  evidence.restartPersistence = {
    imageDataset: true,
    imageModel: true,
    providerProfile: true,
    namePromptReturned: false,
  };
  log("Restart persistence proven: dataset, image model, provider profile");
  await screenshot("23-after-restart.png");
}

// Design + performance audit for one screen: horizontal overflow
// (the scroll/overflow class of bug), robot presentation when
// present (visible, square, no boxed background/border, video
// actually advancing), frame rate, long tasks, and heap. Hard
// failures: horizontal overflow, boxed/clipped robot, frozen
// robot video, or a frame rate so low the UI is unusable. The
// rest is recorded as evidence for lag diagnosis.
async function designAudit(label, { expectNoPageScroll = false } = {}) {
  const audit = await exec(
    `return new Promise((resolve) => {
       let frames = 0;
       const started = performance.now();
       const tick = () => {
         frames += 1;
         if (performance.now() - started < 1500) requestAnimationFrame(tick);
         else finish();
       };
       requestAnimationFrame(tick);
       function finish() {
         const doc = document.documentElement;
         const robot = document.querySelector(
           'video[data-variant], img[data-variant]');
         let robotInfo = null;
         if (robot) {
           const rect = robot.getBoundingClientRect();
           const style = getComputedStyle(robot);
           robotInfo = {
             tag: robot.tagName,
             width: Math.round(rect.width),
             height: Math.round(rect.height),
             visible: rect.width > 40 && rect.height > 40 &&
               rect.bottom > 0 && rect.top < innerHeight,
             borderWidth: style.borderTopWidth,
             background: style.backgroundColor,
             blendMode: style.mixBlendMode,
             paused: robot.tagName === 'VIDEO' ? robot.paused : null,
             currentTime: robot.tagName === 'VIDEO'
               ? Math.round(robot.currentTime * 10) / 10 : null,
             droppedFrames: robot.getVideoPlaybackQuality
               ? robot.getVideoPlaybackQuality().droppedVideoFrames : null,
           };
         }
         resolve({
           innerWidth, innerHeight,
           scrollWidth: doc.scrollWidth,
           scrollHeight: doc.scrollHeight,
           horizontalOverflow: doc.scrollWidth > innerWidth + 1,
           pageScrolls: doc.scrollHeight > innerHeight + 1,
           fps: Math.round(frames / ((performance.now() - started) / 1000)),
           longTasks: (window.__e2eLongTasks ?? []).slice(),
           heapMB: performance.memory
             ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null,
           domNodes: document.querySelectorAll('*').length,
           robot: robotInfo,
         });
       }
     });`,
  );
  evidence.design ??= {};
  evidence.design[label] = audit;
  log(
    `Design audit ${label}: fps=${audit.fps} overflowX=${audit.horizontalOverflow} ` +
      `pageScrolls=${audit.pageScrolls} longTasks=${audit.longTasks.length} ` +
      `heapMB=${audit.heapMB} robot=${JSON.stringify(audit.robot)}`,
  );
  if (audit.horizontalOverflow) {
    throw new Error(
      `${label}: horizontal overflow (scrollWidth ${audit.scrollWidth} > viewport ${audit.innerWidth})`,
    );
  }
  if (expectNoPageScroll && audit.pageScrolls) {
    throw new Error(
      `${label}: page scrolls on desktop (scrollHeight ${audit.scrollHeight} > viewport ${audit.innerHeight})`,
    );
  }
  if (audit.robot) {
    if (!audit.robot.visible) {
      throw new Error(`${label}: robot is not visibly rendered`);
    }
    if (Math.abs(audit.robot.width - audit.robot.height) > 4) {
      throw new Error(
        `${label}: robot is not square (${audit.robot.width}x${audit.robot.height})`,
      );
    }
    if (audit.robot.tag === "VIDEO" && audit.robot.paused) {
      throw new Error(`${label}: robot video is paused/frozen`);
    }
  }
  if (audit.fps < 8) {
    throw new Error(`${label}: frame rate unusable (${audit.fps} fps)`);
  }
  return audit;
}

// Batch 06 navigation honesty. Every route in this journey is
// reached by clicking a real, visible UI element — never by
// location.assign as a substitute for a missing nav item. A
// missing expected element is a FAIL, because that is exactly
// what a user would hit. Sidebar routes must be clicked in the
// sidebar itself (exact href; the old contains-match could click
// Datasets when asked for Overview, since /workspace/datasets
// contains /workspace) and must end up aria-current="page".
const SIDEBAR_HREFS = [
  "/workspace",
  "/workspace/datasets",
  "/workspace/agent",
  "/workspace/results",
  "/workspace/models",
  "/workspace/playground",
  "/workspace/runs",
  "/workspace/settings/ai-providers",
];

async function gotoRoute(href, label, expectPattern, timeoutSeconds = 120, options = {}) {
  const inSidebar = !options.anywhere && SIDEBAR_HREFS.includes(href);
  const xpath = inSidebar
    ? `//nav[contains(@class,'sidebar-navigation')]//a[@href='${href}']`
    : `//a[@href='${href}']`;
  const link = await waitFor(
    `${label} ${inSidebar ? "sidebar" : ""} link (${href}) — missing nav element is a failure`,
    60,
    () => findByXpath(xpath),
  );
  await click(link, label);
  const text = await waitForText(expectPattern, timeoutSeconds, `${label} page`);
  if (/could not confirm|Something went wrong|Application error/i.test(text)) {
    throw new Error(`${label} page shows an error state: ${text.slice(0, 1500)}`);
  }
  const pathname = await exec("return location.pathname");
  if (pathname !== href) {
    throw new Error(`${label}: clicked ${href} but landed on ${pathname}`);
  }
  if (inSidebar) {
    await waitFor(`${label} sidebar item aria-current=page`, 30, async () => {
      const current = await exec(
        `return document.querySelector(
           '.sidebar-navigation a[href=${JSON.stringify(href)}]')
           ?.getAttribute('aria-current') ?? null;`,
      );
      return current === "page" ? true : null;
    });
  }
  log(`Page proven: ${label} (clicked real ${inSidebar ? "sidebar" : ""} link, pathname + active state verified)`);
  await designAudit(label);
  return text;
}

// Scroll + clipping audit for one screen (Batch 06): the page
// bottom is reachable, the sidebar nav scrolls to its last item
// (or fits), nested scroll regions actually scroll, and no
// visible interactive element is clipped outside the viewport
// horizontally (elements inside a horizontal scroll container are
// reachable by scrolling that container, so they are exempt).
async function scrollAudit(label) {
  const audit = await exec(
    `return (() => {
       const doc = document.documentElement;
       const pageMax = Math.max(0, doc.scrollHeight - innerHeight);
       window.scrollTo(0, doc.scrollHeight);
       const pageBottomReached = pageMax === 0 || scrollY >= pageMax - 2;
       window.scrollTo(0, 0);
       let sidebar = null;
       const nav = document.querySelector('.sidebar-navigation');
       if (nav) {
         nav.scrollTop = nav.scrollHeight;
         const links = nav.querySelectorAll('a[href]');
         const last = links[links.length - 1];
         const navRect = nav.getBoundingClientRect();
         const lastRect = last ? last.getBoundingClientRect() : null;
         sidebar = {
           clientHeight: nav.clientHeight,
           scrollHeight: nav.scrollHeight,
           scrollable: nav.scrollHeight > nav.clientHeight + 1,
           lastItemReachable: Boolean(lastRect) &&
             lastRect.bottom <= navRect.bottom + 2 &&
             lastRect.top >= navRect.top - 2,
         };
         nav.scrollTop = 0;
       }
       const nested = [];
       for (const el of document.querySelectorAll('*')) {
         const style = getComputedStyle(el);
         if ((style.overflowY === 'auto' || style.overflowY === 'scroll') &&
             el.scrollHeight > el.clientHeight + 4 && el.clientHeight > 0) {
           const before = el.scrollTop;
           el.scrollTop = el.scrollHeight;
           nested.push({
             className: String(el.className).slice(0, 60),
             clientHeight: el.clientHeight,
             scrollHeight: el.scrollHeight,
             scrolled: el.scrollTop > before,
           });
           el.scrollTop = before;
         }
       }
       const inHScroller = (el) => {
         for (let p = el.parentElement; p; p = p.parentElement) {
           const s = getComputedStyle(p);
           if (s.overflowX === 'auto' || s.overflowX === 'scroll') return true;
         }
         return false;
       };
       const clipped = [];
       for (const el of document.querySelectorAll(
         'a[href], button, input, select, textarea, [role="button"]')) {
         const rect = el.getBoundingClientRect();
         const style = getComputedStyle(el);
         if (rect.width === 0 || rect.height === 0 ||
             style.visibility === 'hidden' || style.display === 'none' ||
             el.classList.contains('skip-link')) continue;
         if ((rect.right > innerWidth + 2 || rect.left < -2) &&
             !inHScroller(el)) {
           clipped.push({
             tag: el.tagName,
             text: (el.textContent ?? '').trim().slice(0, 40),
             left: Math.round(rect.left),
             right: Math.round(rect.right),
             innerWidth,
           });
         }
       }
       return {
         innerWidth, innerHeight,
         pageScrollHeight: doc.scrollHeight,
         pageBottomReached, sidebar, nested, clipped,
       };
     })();`,
  );
  evidence.scroll ??= {};
  evidence.scroll[label] = audit;
  log(
    `Scroll audit ${label}: ${audit.innerWidth}x${audit.innerHeight} ` +
      `pageBottom=${audit.pageBottomReached} sidebar=${JSON.stringify(audit.sidebar)} ` +
      `nested=${audit.nested.length} clipped=${audit.clipped.length}`,
  );
  if (!audit.pageBottomReached) {
    throw new Error(`${label}: page bottom unreachable (scroll trap)`);
  }
  if (audit.sidebar && !audit.sidebar.lastItemReachable) {
    throw new Error(`${label}: last sidebar item unreachable: ${JSON.stringify(audit.sidebar)}`);
  }
  const stuck = audit.nested.filter((region) => !region.scrolled);
  if (stuck.length > 0) {
    throw new Error(`${label}: nested scroll region(s) do not scroll: ${JSON.stringify(stuck)}`);
  }
  if (audit.clipped.length > 0) {
    throw new Error(
      `${label}: interactive element(s) clipped outside viewport: ${JSON.stringify(audit.clipped.slice(0, 8))}`,
    );
  }
  return audit;
}

// Resize the real window through WebDriver to a target *inner*
// (CSS) size, correcting for window chrome by measuring the
// outer/inner delta. Hard-fails when the achieved inner size is
// off by more than 24px, unless hard=false (1920x1080 may exceed
// the CI runner's display; then the achieved size is recorded as
// clamped/unverified instead of blaming the app).
async function resizeWindow(innerWidth, innerHeight, { hard = true } = {}) {
  let achieved = null;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const inner = await exec("return { w: innerWidth, h: innerHeight }");
    const rect = await wd("GET", `/session/${sessionId}/window/rect`);
    const chromeW = rect.width - inner.w;
    const chromeH = rect.height - inner.h;
    await wd("POST", `/session/${sessionId}/window/rect`, {
      width: Math.round(innerWidth + chromeW),
      height: Math.round(innerHeight + chromeH),
    });
    await sleep(700);
    achieved = await exec("return { w: innerWidth, h: innerHeight }");
    if (Math.abs(achieved.w - innerWidth) <= 4 &&
        Math.abs(achieved.h - innerHeight) <= 4) break;
  }
  const ok = Math.abs(achieved.w - innerWidth) <= 24 &&
    Math.abs(achieved.h - innerHeight) <= 24;
  log(
    `Window resize -> requested inner ${innerWidth}x${innerHeight}, ` +
      `achieved ${achieved.w}x${achieved.h}${ok ? "" : " (clamped)"}`,
  );
  if (!ok && hard) {
    throw new Error(
      `Window did not resize to ${innerWidth}x${innerHeight} (achieved ${achieved.w}x${achieved.h})`,
    );
  }
  return { requested: [innerWidth, innerHeight], achieved: [achieved.w, achieved.h], ok };
}

// Every workspace page and read-only feature, exercised after a
// real run exists so lists/details have real content. See
// COVERAGE.md for the full inventory and the explicit exclusions
// (external import sources, AI-provider agent, account pages that
// are intentionally hidden on desktop).
async function featureTour() {
  // Sidebar inventory (Batch 06): exactly the eight desktop items,
  // in journey order, each a real link; Account & Security absent.
  const sidebarHrefs = await exec(
    `return [...document.querySelectorAll('.sidebar-navigation a[href]')]
       .map((a) => a.getAttribute('href'));`,
  );
  if (JSON.stringify(sidebarHrefs) !== JSON.stringify(SIDEBAR_HREFS)) {
    throw new Error(
      `Sidebar inventory mismatch: ${JSON.stringify(sidebarHrefs)} != ${JSON.stringify(SIDEBAR_HREFS)}`,
    );
  }
  evidence.navigation = { sidebarHrefs };
  log(`Sidebar inventory proven: ${sidebarHrefs.join(", ")}`);

  await gotoRoute("/workspace", "Overview", /penguins|dataset|run/i, 60);
  await screenshot("06b-overview.png");
  await scrollAudit("Overview (default size)");

  await gotoRoute("/workspace/datasets", "Datasets", /penguins/i);
  await screenshot("07-datasets.png");

  await gotoRoute("/workspace/runs", "Runs", /Standard AutoML|succeeded|completed/i);
  await screenshot("08-runs.png");

  // History + refresh honesty (Batch 06): WebView2 back/forward
  // must walk the SPA history, and a real reload of a deep route
  // must restore the same screen with the desktop session intact
  // (initialization script re-injects the sidecar port + launch
  // secret; a blank page or name prompt here is an app defect).
  await wd("POST", `/session/${sessionId}/back`, {});
  await waitFor("back to Datasets", 60, async () => {
    const path = await exec("return location.pathname");
    const text = await bodyText();
    return path === "/workspace/datasets" && /penguins/i.test(text) ? true : null;
  });
  await wd("POST", `/session/${sessionId}/forward`, {});
  await waitFor("forward to Runs", 60, async () => {
    const path = await exec("return location.pathname");
    const text = await bodyText();
    return path === "/workspace/runs" && /Standard AutoML|succeeded|completed/i.test(text)
      ? true : null;
  });
  await wd("POST", `/session/${sessionId}/refresh`, {});
  await waitForText(
    /Standard AutoML|succeeded|completed/i, 180, "Runs after refresh (deep-route reload)",
  );
  const afterRefresh = await exec(
    `return { pathname: location.pathname,
              namePrompt: Boolean(document.querySelector(
                "input[placeholder='Your name']")),
              sidebar: Boolean(document.querySelector('.sidebar-navigation')) };`,
  );
  if (afterRefresh.pathname !== "/workspace/runs" ||
      afterRefresh.namePrompt || !afterRefresh.sidebar) {
    throw new Error(`Refresh lost the desktop session/route: ${JSON.stringify(afterRefresh)}`);
  }
  evidence.navigation.backForwardRefresh = afterRefresh;
  log("Back/forward + deep-route refresh proven, desktop session intact");
  await screenshot("08b-runs-after-refresh.png");

  await gotoRoute(
    "/workspace/results",
    "Results & reports",
    /score|accuracy|metric|result/i,
  );
  await screenshot("09-results.png");

  await gotoRoute("/workspace/models", "Models", /model/i);
  await screenshot("10-models.png");

  // Playground: open it and, when a predict action is offered for
  // the trained model, run one prediction with the defaults.
  await gotoRoute(
    "/workspace/playground",
    "Playground",
    /playground|predict|model/i,
  );
  // Single prediction is a hard requirement, never a partial pass:
  // select the trained model version, predict one record, and
  // require the Predicted result for a penguins species to appear
  // only after the click. A missing model/button/result fails.
  const modelSelected = await waitFor("registered model option", 120, async () => {
    const value = await exec(
      `const select = [...document.querySelectorAll('select')].find((s) =>
         [...s.options].some((o) => o.value && /penguins/i.test(o.textContent)));
       if (!select) return null;
       const option = [...select.options].find((o) => o.value && /penguins/i.test(o.textContent));
       const setter = Object.getOwnPropertyDescriptor(
         window.HTMLSelectElement.prototype, 'value').set;
       setter.call(select, option.value);
       select.dispatchEvent(new Event('input', { bubbles: true }));
       select.dispatchEvent(new Event('change', { bubbles: true }));
       return option.value;`,
    );
    return value || null;
  });
  log(`Playground model selected: ${modelSelected}`);
  const beforePredictText = await bodyText();
  const predictButton = await waitForButton("Predict one record", 120);
  await click(predictButton, "Predict one record (playground)");
  await waitFor("playground prediction result", 120, async () => {
    const text = await bodyText();
    const proven =
      text !== beforePredictText &&
      /Predicted/.test(text) &&
      /Adelie|Chinstrap|Gentoo/.test(text);
    if (/Prediction result unavailable|Prediction failed/i.test(text)) {
      throw new Error(`Playground prediction failed: ${text.slice(0, 1500)}`);
    }
    return proven ? true : null;
  });
  evidence.playground = { modelVersionId: modelSelected, predicted: true };
  log("Playground single prediction proven");
  await screenshot("11-playground.png");

  // AI Providers settings: page and form must render on desktop
  // (no real key is entered in CI).
  await gotoRoute(
    "/workspace/settings/ai-providers",
    "AI Providers settings",
    /provider|api key/i,
  );
  await screenshot("12-ai-providers.png");

  // Desktop rules: no account/security page, no login/register.
  const accountLink = await findByXpath(
    "//a[contains(@href, '/workspace/settings/account')]",
  );
  if (accountLink) {
    throw new Error("Account & Security link must be hidden on desktop");
  }
  log("Desktop rule proven: Account & Security hidden");

  // Overview last, with real content from the journey.
  await gotoRoute("/workspace", "Overview", /penguins|dataset|run/i);
  await screenshot("13-overview.png");

  // Legal/support + landing, reached only through real links
  // (Batch 06): user menu -> Support, legal nav -> Terms/Privacy/
  // Support, brand/Home -> landing, landing CTA -> workspace.
  // Privacy/Terms have no link on workspace screens, so the old
  // direct-navigation fallback hid that fact; this path is the
  // one a user actually has.
  const userMenu = await waitFor("user menu trigger", 60, () =>
    findByXpath("//summary[contains(@class,'user-menu-trigger')]"),
  );
  await click(userMenu, "Open user menu");
  const supportLink = await waitFor("Support link in user menu", 60, () =>
    findByXpath("//nav[contains(@class,'user-menu-links')]//a[@href='/support']"),
  );
  await click(supportLink, "Support (user menu)");
  await waitForText(/support|feedback|help/i, 60, "Support page");
  await scrollAudit("Support (default size)");
  for (const [href, label, pattern] of [
    ["/terms", "Terms", /terms/i],
    ["/privacy", "Privacy", /privacy/i],
    ["/support", "Support (legal nav)", /support|feedback|help/i],
  ]) {
    await gotoRoute(href, label, pattern, 60, { anywhere: true });
    await screenshot(`13-${label.toLowerCase().replaceAll(/[^a-z]+/g, "-")}.png`);
  }
  const homeLink = await waitFor("Home/brand link on legal page", 60, () =>
    findByXpath("//a[@href='/']"),
  );
  await click(homeLink, "Home (landing)");
  await waitForText(/Melyron|AutoML/i, 120, "landing page");
  await screenshot("13-landing.png");
  // Landing: exactly one screen at the default window size, no
  // page scroll, floating square robot (designAudit checks it).
  await designAudit("Landing", { expectNoPageScroll: true });
  await gotoRoute(
    "/workspace", "Overview (landing CTA)", /penguins|dataset|run/i, 60,
    { anywhere: true },
  );
}

// Batch 06 display tour: every main screen at the minimum window
// (900x600 — sidebar must stay visible and clickable there, not
// collapse into the web mobile drawer), 1280x720, an attempted
// 1920x1080, maximize/restore/minimize, and CSS-zoom equivalence
// for 125%/150% DPI (real DPI cannot be set on the CI runner;
// zoom shrinks the CSS viewport the same way, and the evidence
// labels it equivalence, not DPI proof). Screenshots per screen
// at min + default sizes land in the diagnostics artifact.
async function displayTour() {
  const screens = [
    ["/workspace", "Overview", /penguins|dataset|run/i],
    ["/workspace/datasets", "Datasets", /penguins/i],
    ["/workspace/agent", "Agent Workspace", /ANALYSIS STUDIO|Train without/i],
    ["/workspace/results", "Results & reports", /score|accuracy|metric|result/i],
    ["/workspace/models", "Models", /model/i],
    ["/workspace/playground", "Playground", /playground|predict|model/i],
    ["/workspace/runs", "Runs", /Standard AutoML|succeeded|completed/i],
    ["/workspace/settings/ai-providers", "AI Providers", /provider|api key/i],
  ];
  evidence.display = {};

  evidence.display.min900x600 = await resizeWindow(900, 600);
  for (const [href, label, pattern] of screens) {
    await gotoRoute(href, `${label} @900x600`, pattern, 180);
    await scrollAudit(`${label} @900x600`);
    await screenshot(
      `min-${label.toLowerCase().replaceAll(/[^a-z]+/g, "-")}.png`,
    );
    if (href === "/workspace/datasets") {
      // Modal scroll at minimum size: the image-dataset dialog is
      // taller than 600px; it must scroll internally and its
      // submit action must be reachable, never clipped away.
      await click(
        await waitForExactButton("Add image dataset", 60),
        "Add image dataset (modal @900x600)",
      );
      await waitForText(/Add image classification dataset/, 60, "image dialog @900x600");
      const modal = await exec(
        `const dialog = document.querySelector('dialog[open]');
         if (!dialog) return null;
         const rect = dialog.getBoundingClientRect();
         dialog.scrollTop = dialog.scrollHeight;
         const buttons = [...dialog.querySelectorAll('button')];
         const last = buttons[buttons.length - 1];
         const lastRect = last?.getBoundingClientRect();
         return {
           width: Math.round(rect.width), innerWidth,
           clientHeight: dialog.clientHeight,
           scrollHeight: dialog.scrollHeight,
           scrolled: dialog.scrollTop > 0 ||
             dialog.scrollHeight <= dialog.clientHeight + 1,
           lastButtonReachable: Boolean(lastRect) &&
             lastRect.bottom <= innerHeight + 2 && lastRect.top >= -2,
         };`,
      );
      evidence.display.modalAtMin = modal;
      if (!modal || modal.width > modal.innerWidth + 2 ||
          !modal.scrolled || !modal.lastButtonReachable) {
        throw new Error(`Modal trapped/clipped at 900x600: ${JSON.stringify(modal)}`);
      }
      log(`Modal scroll @900x600 proven: ${JSON.stringify(modal)}`);
      await screenshot("min-image-dialog.png");
      await exec(
        "const d = document.querySelector('dialog[open]'); if (d) d.scrollTop = 0; return true;",
      );
      await closeOpenDialog();
    }
    if (href === "/workspace/agent") {
      // Nested regions are recorded by scrollAudit; the agent
      // conversation scroller specifically must exist or the
      // welcome state must fit without trapping the composer.
      const agentScroll = evidence.scroll["Agent Workspace @900x600"];
      evidence.display.agentNestedAtMin = agentScroll.nested;
    }
  }

  evidence.display.size1280x720 = await resizeWindow(1280, 720);
  await gotoRoute("/workspace", "Overview @1280x720", /penguins|dataset|run/i, 120);
  await scrollAudit("Overview @1280x720");
  await screenshot("size-1280x720-overview.png");
  await gotoRoute("/workspace/agent", "Agent Workspace @1280x720", /ANALYSIS STUDIO|Train without/i, 180);
  await scrollAudit("Agent Workspace @1280x720");
  await screenshot("size-1280x720-agent.png");

  // DPI equivalence via CSS zoom at 1280x720: 125% => ~1024x576
  // CSS px, 150% => ~853x480. This is not real Windows DPI
  // scaling (unverified); it proves layout/clipping behaviour at
  // the effective viewports DPI scaling produces.
  for (const zoom of [1.25, 1.5]) {
    await exec(
      `document.documentElement.style.zoom = ${JSON.stringify(String(zoom))}; return true;`,
    );
    await sleep(600);
    try {
      await scrollAudit(`Agent Workspace zoom ${zoom} (DPI equivalence)`);
      await screenshot(`zoom-${String(zoom).replace(".", "-")}-agent.png`);
      await gotoRoute(
        "/workspace", `Overview zoom ${zoom} (DPI equivalence)`,
        /penguins|dataset|run/i, 120,
      );
      await scrollAudit(`Overview zoom ${zoom} (DPI equivalence)`);
      await screenshot(`zoom-${String(zoom).replace(".", "-")}-overview.png`);
      await gotoRoute(
        "/workspace/agent", `Agent Workspace zoom ${zoom} return`,
        /ANALYSIS STUDIO|Train without/i, 180,
      );
    } finally {
      await exec("document.documentElement.style.zoom = ''; return true;")
        .catch(() => {});
      await sleep(400);
    }
  }
  evidence.display.dpiEquivalenceZoom = [1.25, 1.5];

  evidence.display.size1920x1080 = await resizeWindow(1920, 1080, { hard: false });
  await gotoRoute("/workspace", "Overview @1920x1080 attempt", /penguins|dataset|run/i, 120);
  await scrollAudit("Overview @1920x1080 attempt");
  await screenshot("size-1920x1080-overview.png");
  if (!evidence.display.size1920x1080.ok) {
    log("1920x1080 clamped by runner display; recorded as unverified at full size");
  }

  // Maximize / restore / minimize.
  const beforeMax = await exec("return { w: innerWidth, h: innerHeight }");
  await wd("POST", `/session/${sessionId}/window/maximize`, {});
  await sleep(800);
  const maximized = await exec("return { w: innerWidth, h: innerHeight }");
  evidence.display.maximize = { beforeMax, maximized };
  if (maximized.w < beforeMax.w || maximized.h < beforeMax.h) {
    throw new Error(`Maximize shrank the window: ${JSON.stringify(evidence.display.maximize)}`);
  }
  await scrollAudit("Overview maximized");
  await screenshot("maximized-overview.png");
  evidence.display.restore1280x860 = await resizeWindow(1280, 860);
  await gotoRoute("/workspace", "Overview restored", /penguins|dataset|run/i, 120);
  try {
    await wd("POST", `/session/${sessionId}/window/minimize`, {});
    await sleep(800);
    evidence.display.minimize = "minimized via WebDriver";
    evidence.display.restoreAfterMinimize = await resizeWindow(1280, 860);
    await waitForText(/penguins|dataset|run/i, 120, "Overview after minimize/restore");
    log("Minimize + restore proven");
  } catch (error) {
    // A driver that cannot minimize is a harness limit, not an app
    // pass: record it unverified and make sure the window is back.
    evidence.display.minimize = `unverified: ${error.message.slice(0, 200)}`;
    log(`Minimize unverified via WebDriver: ${error.message.slice(0, 200)}`);
    await resizeWindow(1280, 860).catch(() => {});
    await waitForText(/penguins|dataset|run/i, 120, "Overview after minimize attempt");
  }
  await screenshot("restored-overview.png");
}

// The other Analysis Studio modes on the same uploaded dataset:
// clustering, anomaly detection, dimensionality reduction. Each
// is started through the UI and must reach a terminal success
// state; a mode whose controls cannot be found fails the test
// instead of being silently skipped.
async function extraAnalysisModes() {
  const modes = [
    { value: "clustering", start: "Start Clustering", label: "Clustering" },
    {
      value: "anomaly_detection",
      start: "Start Anomaly Detection",
      label: "Anomaly detection",
    },
    {
      value: "dimensionality_reduction",
      start: "Start Dimensionality Reduction",
      label: "Dimensionality reduction",
    },
  ];
  for (const mode of modes) {
    await gotoRoute("/workspace/agent", "Agent Workspace", /ANALYSIS STUDIO|Train without/i, 180);
    // The session may or may not be restored on return; ensure the
    // uploaded dataset is selected or every control stays disabled.
    await selectUploadedDataset();
    // Simple mode hides the Workflow selector entirely; the
    // unsupervised workflows live under Advanced, exactly as a
    // user reaches them.
    const advanced = await waitFor("Advanced mode toggle", 60, () =>
      findByXpath(
        "//button[@role='radio' and normalize-space(.)='Advanced' and not(@disabled)]",
      ),
    );
    await click(advanced, "Advanced analysis mode");
    await waitFor("Workflow selector", 60, async () => {
      const found = await exec(
        `return [...document.querySelectorAll('select option')]
           .some((o) => o.value === ${JSON.stringify(mode.value)});`,
      );
      return found ? true : null;
    });
    await setFieldValue(
      "workflow select",
      `[...document.querySelectorAll('select')].find((s) =>
         [...s.options].some((o) => o.value === ${JSON.stringify(mode.value)}))`,
      mode.value,
    );
    // Clustering starts with no feature columns selected, so its
    // start button stays disabled until the user selects features.
    const selectAll = await buttonByText("Select all eligible features");
    if (selectAll) {
      await click(selectAll, "Select all eligible features");
    }
    const beforeIds = (await monitorSnapshot()).runIds;
    await click(await waitForButton(mode.start, 120), mode.start);
    const runId = await waitForRunOutcome(beforeIds, mode.label);
    (evidence.extraModes ??= {})[mode.value] = runId;
    await screenshot(`14-${mode.label.toLowerCase().replaceAll(" ", "-")}.png`);
  }
}

try {
  await main();
} catch (error) {
  evidence.result = "failed";
  evidence.error = error.message;
  console.error(`::error::Windows UI E2E failed: ${error.message.slice(0, 3000)}`);
  if (sessionId) await screenshot("failure.png");
  process.exitCode = 1;
} finally {
  await mkdir(DIAG_DIR, { recursive: true }).catch(() => {});
  await writeFile(
    join(DIAG_DIR, "windows-ui-e2e-evidence.json"),
    JSON.stringify(evidence, null, 2),
  ).catch(() => {});
  if (sessionId) {
    await wd("DELETE", `/session/${sessionId}`).catch(() => {});
  }
}
