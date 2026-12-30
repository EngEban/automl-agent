import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  GOOGLE_CONNECT_EXPLANATION,
  KAGGLE_CONNECT_STEPS,
  KAGGLE_SETTINGS_URL,
  KAGGLE_TOKEN_WARNING,
  NOTEBOOK_DATASET_NOTICE,
  isSafeNotebookHandoffUrl,
  notebookHandoffCallbackMessage,
  notebookHandoffCallbackResult,
  notebookHandoffConnectedMessage,
  notebookHandoffDisconnectedMessage,
  notebookHandoffErrorCode,
  notebookHandoffErrorMessage,
  notebookHandoffOpenedMessage,
  notebookOpenAction,
  normalizeNotebookHandoffStatus,
  providerStatus,
} from "../src/features/results/notebook-handoff-state.ts";

const STATUS = {
  google_drive: { configured: true, connected: true, account_hint: "a•••@example.com" },
  kaggle: { configured: true, connected: false, username: null },
};

test("status payload is normalized and malformed payloads are rejected", () => {
  const status = normalizeNotebookHandoffStatus(STATUS);
  assert.deepEqual(status, {
    googleDrive: { configured: true, connected: true, accountHint: "a•••@example.com" },
    kaggle: { configured: true, connected: false, username: null },
  });
  assert.deepEqual(providerStatus(status, "colab"), {
    configured: true,
    connected: true,
    account: "a•••@example.com",
  });
  assert.equal(normalizeNotebookHandoffStatus(null), null);
  assert.equal(normalizeNotebookHandoffStatus({ google_drive: {} }), null);
  assert.equal(normalizeNotebookHandoffStatus("nope"), null);
  const coerced = normalizeNotebookHandoffStatus({
    google_drive: { configured: "yes", connected: 1, account_hint: "  " },
    kaggle: { configured: false, connected: false, username: 42 },
  });
  assert.deepEqual(coerced, {
    googleDrive: { configured: false, connected: false, accountHint: null },
    kaggle: { configured: false, connected: false, username: null },
  });
});

test("open action follows connection and configuration state", () => {
  const status = normalizeNotebookHandoffStatus(STATUS);
  assert.equal(notebookOpenAction(status, "colab"), "open");
  assert.equal(notebookOpenAction(status, "kaggle"), "connect");
  assert.equal(notebookOpenAction(null, "colab"), "check_status");
  const unconfigured = normalizeNotebookHandoffStatus({
    google_drive: { configured: false, connected: false, account_hint: null },
    kaggle: { configured: false, connected: false, username: null },
  });
  assert.equal(notebookOpenAction(unconfigured, "colab"), "not_configured");
  assert.equal(notebookOpenAction(unconfigured, "kaggle"), "not_configured");
});

test("only allow-listed detail error codes are extracted", () => {
  for (const code of [
    "not_connected",
    "not_configured",
    "provider_auth_expired",
    "provider_unavailable",
    "run_not_completed",
    "missing_reproducibility_metadata",
    "invalid_kaggle_token",
  ]) {
    assert.equal(notebookHandoffErrorCode({ detail: { code, message: "raw" } }), code);
  }
  assert.equal(notebookHandoffErrorCode({ detail: { code: "something_else" } }), null);
  assert.equal(notebookHandoffErrorCode({ detail: "plain string" }), null);
  assert.equal(notebookHandoffErrorCode(null), null);
  assert.equal(notebookHandoffErrorCode({ error: { code: "not_connected" } }), "not_connected");
});

test("every error code has clear copy with a manual fallback where relevant", () => {
  assert.match(notebookHandoffErrorMessage("not_connected", "colab"), /not connected yet/);
  assert.match(notebookHandoffErrorMessage("not_connected", "kaggle"), /upload it manually/);
  assert.match(
    notebookHandoffErrorMessage("not_configured", "colab"),
    /not enabled on this server yet/,
  );
  assert.match(notebookHandoffErrorMessage("not_configured", "kaggle"), /Download Notebook still works/);
  assert.match(notebookHandoffErrorMessage("provider_auth_expired", "colab"), /expired or was revoked/);
  assert.match(notebookHandoffErrorMessage("provider_unavailable", "kaggle"), /could not be reached/);
  assert.match(notebookHandoffErrorMessage("run_not_completed", "colab"), /has not finished/);
  assert.match(
    notebookHandoffErrorMessage("missing_reproducibility_metadata", "kaggle"),
    /reproducibility metadata/,
  );
  assert.match(notebookHandoffErrorMessage("invalid_kaggle_token", "kaggle"), /did not accept/);
  assert.match(notebookHandoffErrorMessage(null, "colab"), /could not be opened in Google Colab/);
});

test("connect guidance is simple, explicit about scope, and warns about the token", () => {
  assert.equal(KAGGLE_SETTINGS_URL, "https://www.kaggle.com/settings/account");
  assert.equal(KAGGLE_CONNECT_STEPS.length, 3);
  assert.match(KAGGLE_CONNECT_STEPS[0], /Kaggle account settings/);
  assert.match(KAGGLE_CONNECT_STEPS[1], /Create New Token/);
  assert.match(KAGGLE_CONNECT_STEPS[2], /only do this once/);
  assert.match(KAGGLE_TOKEN_WARNING, /broad access/);
  assert.match(KAGGLE_TOKEN_WARNING, /stored encrypted|stores it encrypted/);
  assert.match(KAGGLE_TOKEN_WARNING, /disconnect/);
  assert.match(GOOGLE_CONNECT_EXPLANATION, /no keys to copy/);
  assert.match(GOOGLE_CONNECT_EXPLANATION, /only gets access to the notebook files it creates/);
  assert.match(NOTEBOOK_DATASET_NOTICE, /never transferred automatically/);
});

test("success, disconnect, and callback messages are explicit", () => {
  assert.equal(notebookHandoffConnectedMessage("kaggle", "eban"), "Kaggle connected as eban.");
  assert.equal(notebookHandoffConnectedMessage("colab", null), "Google Drive connected.");
  assert.match(notebookHandoffDisconnectedMessage("colab"), /Download Notebook and manual upload still work/);
  assert.match(notebookHandoffOpenedMessage("colab", false), /opened in Google Colab in a new tab/);
  assert.match(notebookHandoffOpenedMessage("kaggle", true), /existing notebook was opened in Kaggle/);
  assert.match(notebookHandoffOpenedMessage("kaggle", false), /dataset was not transferred automatically/);
  assert.equal(notebookHandoffCallbackResult("?notebook_handoff=google_connected"), "google_connected");
  assert.equal(notebookHandoffCallbackResult("?session_id=x&notebook_handoff=google_error"), "google_error");
  assert.equal(notebookHandoffCallbackResult("?notebook_handoff=other"), null);
  assert.equal(notebookHandoffCallbackResult(""), null);
  assert.match(notebookHandoffCallbackMessage("google_connected"), /Open in Colab/);
  assert.match(notebookHandoffCallbackMessage("google_error"), /Nothing was linked/);
});

test("only https provider URLs are navigated to", () => {
  assert.equal(isSafeNotebookHandoffUrl("https://colab.research.google.com/drive/abc"), true);
  assert.equal(isSafeNotebookHandoffUrl("https://www.kaggle.com/code/user/notebook"), true);
  assert.equal(isSafeNotebookHandoffUrl("http://colab.research.google.com/"), false);
  assert.equal(isSafeNotebookHandoffUrl("javascript:alert(1)"), false);
  assert.equal(isSafeNotebookHandoffUrl(""), false);
  assert.equal(isSafeNotebookHandoffUrl(null), false);
  assert.equal(isSafeNotebookHandoffUrl(undefined), false);
});

test("panel wires the handoff contract with popup-safe opening and token hygiene", () => {
  const panel = readFileSync(
    new URL("../src/features/results/notebook-handoff-panel.tsx", import.meta.url),
    "utf8",
  );
  const api = readFileSync(
    new URL("../src/features/results/notebook-handoff-api.ts", import.meta.url),
    "utf8",
  );
  const page = readFileSync(
    new URL("../src/features/results/results-page.tsx", import.meta.url),
    "utf8",
  );
  for (const path of [
    "/notebook-handoff/status",
    "/notebook-handoff/google/connect",
    "/notebook-handoff/google",
    "/notebook-handoff/kaggle",
    "/open/${provider}",
  ]) {
    assert.ok(api.includes(path), `api missing ${path}`);
  }
  // Popup-blocker-safe: blank tab opened synchronously, then redirected.
  assert.match(panel, /window\.open\("about:blank", "_blank"\)/);
  assert.match(panel, /tab\.location\.replace\(result\.url\)/);
  assert.match(panel, /openExternalUrl\(result\.url\)/);
  assert.match(panel, /tab\.close\(\)/);
  // Preparing/Opening states and duplicate guards.
  assert.match(panel, /Preparing notebook…/);
  assert.match(panel, /Opening in/);
  assert.match(panel, /busyRef\.current/);
  // Token is a password field, cleared on submit, never re-rendered.
  assert.match(panel, /label="Kaggle API token"\s+type="password"/);
  assert.match(panel, /setKaggleToken\(""\)/);
  // Connect/disconnect/manual fallback and accessibility hooks.
  assert.match(panel, /Connect Google Drive/);
  assert.match(panel, /Connect Kaggle/);
  assert.match(panel, /Disconnect/);
  assert.match(panel, /Download and upload manually/);
  assert.match(panel, /aria-live="polite"/);
  assert.match(panel, /notebookHandoffCallbackResult\(window\.location\.search\)/);
  assert.match(panel, /url\.searchParams\.delete\("notebook_handoff"\)/);
  // Results page keeps Download separate and manual upload on the old path.
  assert.match(page, /<NotebookHandoffPanel/);
  assert.match(page, /onDownloadNotebook=\{\(\) => \{ void handleNotebookExport\("download"\); \}\}/);
  assert.match(page, /onManualUpload=\{\(provider\) => \{ void handleNotebookExport\(provider\); \}\}/);
});
