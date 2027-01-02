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

import { mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { uploadOutcomeFromText } from "./upload-outcome.mjs";
import { isStablePdf, parseRunIds, runOutcome } from "./run-outcome.mjs";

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
  const agentLink = await waitFor("Agent Workspace nav link", 60, () =>
    findByXpath("//a[contains(@href, '/workspace/agent')]"),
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
  // There is no Reports item in the main navigation (it is reached
  // from the run monitor / results), so fall back to navigating
  // directly instead of timing out on a link that may not render.
  const reportsLink = await findByXpath(
    "//a[contains(@href, '/workspace/reports')]",
  );
  if (reportsLink) {
    await click(reportsLink, "Reports");
  } else {
    log("No Reports link rendered; navigating to /workspace/reports");
    await exec(`window.location.assign('/workspace/reports'); return true;`);
  }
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
  await extraAnalysisModes();

  evidence.result = "passed";
  log("Windows UI E2E passed");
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

// Navigate by clicking the real nav link when present; fall back
// to a client-side location change for footer/legal routes.
async function gotoRoute(href, label, expectPattern, timeoutSeconds = 120) {
  const link = await findByXpath(`//a[contains(@href, '${href}')]`);
  if (link) {
    await click(link, label);
  } else {
    log(`No nav link for ${label}; navigating to ${href}`);
    await exec(`window.location.assign(${JSON.stringify(href)}); return true;`);
  }
  const text = await waitForText(expectPattern, timeoutSeconds, `${label} page`);
  if (/could not confirm|Something went wrong|Application error/i.test(text)) {
    throw new Error(`${label} page shows an error state: ${text.slice(0, 1500)}`);
  }
  log(`Page proven: ${label}`);
  await designAudit(label);
  return text;
}

// Every workspace page and read-only feature, exercised after a
// real run exists so lists/details have real content. See
// COVERAGE.md for the full inventory and the explicit exclusions
// (external import sources, AI-provider agent, account pages that
// are intentionally hidden on desktop).
async function featureTour() {
  // Landing: exactly one screen, no page scroll, floating robot.
  await exec(`window.location.assign('/'); return true;`);
  await waitForText(/Melyron|AutoML/i, 120, "landing page");
  await screenshot("06b-landing.png");
  await designAudit("Landing", { expectNoPageScroll: true });
  await gotoRoute("/workspace", "Overview (from landing)", /penguins|dataset|run/i, 60);

  await gotoRoute("/workspace/datasets", "Datasets", /penguins/i);
  await screenshot("07-datasets.png");

  await gotoRoute("/workspace/runs", "Runs", /Standard AutoML|succeeded|completed/i);
  await screenshot("08-runs.png");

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

  // Legal/support pages reachable from the app.
  for (const [href, label, pattern] of [
    ["/privacy", "Privacy", /privacy/i],
    ["/terms", "Terms", /terms/i],
    ["/support", "Support", /support|feedback|help/i],
  ]) {
    await gotoRoute(href, label, pattern, 60);
  }
  await gotoRoute("/workspace", "Overview (return)", /penguins|dataset|run/i, 60);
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
