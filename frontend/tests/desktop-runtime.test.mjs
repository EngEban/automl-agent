import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, root), "utf8");

const {
  isDesktopRuntime, desktopApiBaseUrl, desktopDownloadUrl, desktopLaunchSecret,
  getCsrfToken, setCsrfToken,
  openExternalUrl, desktopAwareSessionMessage, workerHealthNotice,
} = await import("../src/lib/runtime.ts");

test("web runtime is neutral: no desktop, no override, no download", () => {
  assert.equal(isDesktopRuntime(undefined), false);
  assert.equal(isDesktopRuntime({}), false);
  assert.equal(desktopApiBaseUrl(undefined), null);
  assert.equal(desktopApiBaseUrl({}), null);
  assert.equal(desktopDownloadUrl(undefined), null);
  assert.equal(desktopDownloadUrl(""), null);
  assert.equal(desktopDownloadUrl("  "), null);
});

test("desktop detection via injected config and Tauri globals", () => {
  assert.equal(
    isDesktopRuntime({ __MELYRON_DESKTOP__: { apiBaseUrl: "http://127.0.0.1:51234" } }),
    true,
  );
  assert.equal(isDesktopRuntime({ __TAURI_INTERNALS__: {} }), true);
  assert.equal(isDesktopRuntime({ __TAURI__: {} }), true);
});

test("injected loopback API base is accepted and normalized", () => {
  const source = (apiBaseUrl) => ({ __MELYRON_DESKTOP__: { apiBaseUrl } });
  assert.equal(desktopApiBaseUrl(source("http://127.0.0.1:51234")), "http://127.0.0.1:51234");
  assert.equal(desktopApiBaseUrl(source("http://127.0.0.1:51234/")), "http://127.0.0.1:51234");
  assert.equal(desktopApiBaseUrl(source("http://localhost:8100")), "http://localhost:8100");
});

test("non-loopback or malformed injected API base is refused", () => {
  const source = (apiBaseUrl) => ({ __MELYRON_DESKTOP__: { apiBaseUrl } });
  for (const bad of [
    "http://api.example.com",
    "https://api.example.com",
    "http://user:pass@127.0.0.1:8100",
    "http://127.0.0.1:8100/?x=1",
    "http://127.0.0.1:8100/#frag",
    "ftp://127.0.0.1:8100",
    "not a url",
    "",
    42,
    null,
    undefined,
  ]) {
    assert.equal(desktopApiBaseUrl(source(bad)), null, String(bad));
  }
});

test("download URL must be https; unset stays a disabled placeholder", () => {
  assert.equal(
    desktopDownloadUrl("https://example.com/melyron-setup.exe"),
    "https://example.com/melyron-setup.exe",
  );
  assert.equal(desktopDownloadUrl("http://example.com/setup.exe"), null);
  assert.equal(desktopDownloadUrl("javascript:alert(1)"), null);
  assert.equal(desktopDownloadUrl("not a url"), null);
});

test("client.ts prefers the desktop override without changing web resolution", () => {
  const client = read("src/lib/api/client.ts");
  assert.match(client, /desktopApiBaseUrl.*from "@\/lib\/runtime"/);
  assert.match(
    client,
    /desktopApiBaseUrl\(\) \?\? process\.env\.NEXT_PUBLIC_API_BASE_URL/,
  );
  // Resolved per request, never pinned at module load: a late or
  // changed shell injection must win over the build placeholder.
  assert.match(client, /export function getApiBaseUrl\(\)/);
  assert.match(client, /const requestUrl = `\$\{getApiBaseUrl\(\)\}\//);
  const register = read("src/features/auth/register-form.tsx");
  assert.match(register, /delaysMs = \[0, 1000, 2000, 4000, 8000\]/);
  assert.match(register, /"unavailable"/);
});

test("landing download section: env link, disabled state, hidden on desktop", () => {
  const landing = read("src/features/onboarding/landing-page.tsx");
  assert.match(landing, /desktopDownloadUrl\(\)/);
  assert.match(landing, /isDesktopRuntime\(\)/);
  assert.match(landing, /landing\.desktopTitle/);
  assert.match(landing, /landing\.desktopDownload/);
  assert.match(landing, /landing\.desktopUnavailable/);
  assert.match(landing, /aria-disabled="true"/);
  // No hard-coded installer URL anywhere in the landing page.
  assert.doesNotMatch(landing, /https?:\/\/[^\s"']+\.exe/);
});

test("desktop landing strings exist in English and Arabic", () => {
  const locale = read("src/features/i18n/locale.ts");
  for (const key of [
    "landing.desktopTitle",
    "landing.desktopBody",
    "landing.desktopDownload",
    "landing.desktopUnavailable",
  ]) {
    const occurrences = locale.split(`"${key}"`).length - 1;
    assert.equal(occurrences, 2, key);
  }
});

test("csrf token store is in-memory and trims blanks", () => {
  setCsrfToken(null);
  assert.equal(getCsrfToken(), null);
  setCsrfToken("token-123");
  assert.equal(getCsrfToken(), "token-123");
  setCsrfToken("  ");
  assert.equal(getCsrfToken(), null);
});

test("desktop is English-only: stored Arabic never surfaces there", async () => {
  const { readLocale, LOCALE_BOOTSTRAP_SCRIPT } = await import(
    "../src/features/i18n/locale.ts"
  );
  const arabicStorage = { getItem: () => "ar" };
  // Web keeps the Arabic choice; desktop forces English.
  assert.equal(readLocale(arabicStorage, false), "ar");
  assert.equal(readLocale(arabicStorage, true), "en");
  assert.match(LOCALE_BOOTSTRAP_SCRIPT, /__MELYRON_DESKTOP__/);
  assert.match(LOCALE_BOOTSTRAP_SCRIPT, /lang='en'/);
  const provider = read("src/features/i18n/locale-provider.tsx");
  assert.match(provider, /isDesktopRuntime\(\) \? "en" : next/);
  assert.match(provider, /if \(desktop\) return null;/);
});

test("desktop has no login: auto local session, auth surfaces hidden", () => {
  const auth = read("src/features/auth/auth-provider.tsx");
  assert.match(auth, /\/auth\/desktop-session/);
  assert.match(auth, /X-Melyron-Desktop-Session/);
  assert.match(auth, /X-Melyron-Desktop-Launch-Secret/);
  assert.match(auth, /desktopLaunchSecret\(\)/);
  const delays = auth.match(/const delaysMs = \[([\d,\s]+)\]/)[1]
    .split(",").map((value) => Number(value.trim())).filter(Boolean);
  assert.ok(delays.reduce((sum, value) => sum + value, 0) >= 120_000,
    "desktop auth retry ladder must cover at least 120s");
  // Logout on desktop re-bootstraps instead of signing out.
  assert.match(auth, /Desktop has no sign-out/);
  for (const route of [
    "src/app/login/login-route-client.tsx",
    "src/app/register/register-route-client.tsx",
  ]) {
    const source = read(route);
    assert.match(source, /isDesktopRuntime\(\)\) router\.replace\("\/workspace"\)/, route);
  }
  const landing = read("src/features/onboarding/landing-page.tsx");
  assert.match(landing, /onDesktop \? \(/);
  const shell = read("src/components/layout/app-shell.tsx");
  assert.match(shell, /item\.key !== "account-settings"/);
  assert.match(shell, /!onDesktop && <button type="button" onClick=\{handleAccountAction\}/);
  const account = read("src/features/account/account-settings-page.tsx");
  assert.match(account, /isDesktopRuntime\(\)\) router\.replace\("\/workspace"\)/);
  const protectedRoute = read("src/features/auth/protected-route.tsx");
  assert.match(protectedRoute, /Desktop has no login page/);
});

test("external URLs go through the shell opener on desktop, window.open on web", async () => {
  const calls = [];
  const desktopSource = {
    __MELYRON_DESKTOP__: { apiBaseUrl: "http://127.0.0.1:51234" },
    __TAURI_INTERNALS__: {
      invoke: async (command, args) => { calls.push([command, args]); },
    },
  };
  assert.equal(await openExternalUrl("https://www.kaggle.com/code", { source: desktopSource }), true);
  assert.deepEqual(calls, [["plugin:opener|open_url", { url: "https://www.kaggle.com/code" }]]);

  // Opener absent/rejecting falls back instead of a dead click.
  const noOpener = { __MELYRON_DESKTOP__: {} };
  assert.equal(
    await openExternalUrl("https://example.com", { source: noOpener, openWindow: () => ({}) }),
    true,
  );
  const rejecting = {
    __MELYRON_DESKTOP__: {},
    __TAURI_INTERNALS__: { invoke: async () => { throw new Error("denied"); } },
  };
  assert.equal(
    await openExternalUrl("https://example.com", { source: rejecting, openWindow: () => ({}) }),
    true,
  );
  // Web: plain window.open; unsafe schemes never open anywhere.
  assert.equal(await openExternalUrl("https://example.com", { source: {}, openWindow: () => ({}) }), true);
  assert.equal(await openExternalUrl("javascript:alert(1)", { source: desktopSource }), false);
  assert.equal(await openExternalUrl("http://example.com", { source: {} }), false);
  assert.equal(await openExternalUrl("mailto:support@example.com", { source: {}, openWindow: () => ({}) }), true);

  // Feature code uses the helper, not raw window.open for real URLs.
  const panel = read("src/features/results/notebook-handoff-panel.tsx");
  assert.match(panel, /openExternalUrl\(result\.url\)/);
  assert.doesNotMatch(panel, /window\.open\(result\.url/);
  const results = read("src/features/results/results-page.tsx");
  assert.match(results, /openExternalUrl\(NOTEBOOK_PROVIDERS\[environment\]\.url\)/);
  assert.doesNotMatch(results, /window\.open\(/);
});

test("downloads are consolidated with saved-to-Downloads feedback on desktop", async () => {
  const { downloadFeedbackMessage, saveBlobAsDownload } = await import("../src/lib/download.ts");
  assert.equal(
    downloadFeedbackMessage("model.pkl", true),
    "Saved to your Downloads folder: model.pkl",
  );
  assert.equal(downloadFeedbackMessage("model.pkl", false), "Download started: model.pkl");

  const appended = [];
  const makeNode = () => ({
    href: "", download: "", className: "", textContent: "",
    setAttribute() {}, click() {}, remove() {},
  });
  const message = saveBlobAsDownload(new Blob(["x"]), "report.pdf", {
    desktop: true,
    createObjectURL: () => "blob:fake",
    revokeObjectURL: () => {},
    setTimeoutFn: () => 0,
    documentRef: {
      createElement: makeNode,
      querySelector: () => null,
      body: { appendChild: (node) => appended.push(node) },
    },
  });
  assert.equal(message, "Saved to your Downloads folder: report.pdf");
  assert.ok(appended.some((node) => node.className === "download-feedback"
    && node.textContent === message));

  // No feature file hand-rolls an anchor download any more.
  const { readdirSync } = await import("node:fs");
  const walk = (dir) => readdirSync(new URL(dir, root), { withFileTypes: true })
    .flatMap((entry) => entry.isDirectory()
      ? walk(`${dir}${entry.name}/`)
      : [`${dir}${entry.name}`]);
  for (const rel of walk("src/").filter((name) => /\.(ts|tsx)$/.test(name))) {
    if (rel === "src/lib/download.ts") continue;
    assert.doesNotMatch(read(rel), /\.download\s*=/, rel);
  }
});

test("login/register/account and Arabic switcher cannot flash on desktop", async () => {
  const { LOCALE_BOOTSTRAP_SCRIPT } = await import("../src/features/i18n/locale.ts");
  assert.match(LOCALE_BOOTSTRAP_SCRIPT, /dataset\.melyronDesktop='1'/);
  const css = read("src/app/globals.css");
  assert.match(css, /html\[data-melyron-desktop\] \[data-hide-on-desktop\]/);
  assert.match(css, /html\[data-melyron-desktop\] \.language-switcher/);
  assert.match(css, /a\[href="\/workspace\/settings\/account"\]/);
  for (const route of [
    "src/app/login/login-route-client.tsx",
    "src/app/register/register-route-client.tsx",
  ]) {
    const source = read(route);
    assert.match(source, /data-hide-on-desktop/, route);
    assert.match(source, /if \(onDesktop\) return null;/, route);
  }
  assert.match(read("src/app/workspace/settings/account/page.tsx"), /data-hide-on-desktop/);
  assert.match(read("src/features/account/account-settings-page.tsx"), /if \(onDesktop\) return null;/);
  assert.match(read("src/features/i18n/locale-provider.tsx"), /language-switcher" data-hide-on-desktop/);
});

test("account/sign-in surfaces hidden on desktop with honest local copy", () => {
  const legal = read("src/features/legal/legal-page.tsx");
  assert.match(legal, /\{!onDesktop && <> · <Link href="\/login">Sign in<\/Link><\/>\}/);
  const providers = read("src/features/settings/ai-providers/ai-provider-settings-page.tsx");
  assert.match(providers, /\{!onDesktop && <Link href="\/workspace\/settings\/account">/);
  assert.match(providers, /sessionExpired && !isDesktopRuntime\(\)/);
  const shell = read("src/components/layout/app-shell.tsx");
  assert.match(shell, /Signed in locally on this computer/);
  assert.match(shell, /onDesktop \? "Local workspace"/);
});

test("direct Colab hidden on desktop; manual upload and Kaggle kept", () => {
  const panel = read("src/features/results/notebook-handoff-panel.tsx");
  assert.match(panel, /DESKTOP_DIRECT_PROVIDERS: NotebookHandoffProvider\[\] = \["kaggle"\]/);
  assert.match(panel, /directProviders\.map/);
  assert.match(panel, /Direct Open in Colab is not available in the desktop app/);
  assert.match(panel, /saved to your Downloads folder/);
  // Manual download-and-upload still offers both providers.
  assert.match(panel, /Download and upload manually/);
  const results = read("src/features/results/results-page.tsx");
  assert.match(results, /direct Colab opening is not available in the desktop app/);
});

test("no pinned API_BASE_URL; desktop build forces loopback placeholder", () => {
  const client = read("src/lib/api/client.ts");
  assert.doesNotMatch(client, /export const API_BASE_URL/);
  const build = read("scripts/build-desktop.mjs");
  assert.match(build, /NEXT_PUBLIC_API_BASE_URL: "http:\/\/127\.0\.0\.1:8100"/);
  assert.doesNotMatch(build, /process\.env\.NEXT_PUBLIC_API_BASE_URL \?\?/);
});

test("401 copy is desktop-honest; web wording preserved", async () => {
  assert.equal(
    desktopAwareSessionMessage("Sign in again.", true),
    "Your local desktop session could not be verified. Restart Melyron, then try again.",
  );
  assert.equal(desktopAwareSessionMessage("Sign in again.", false), "Sign in again.");
  const errors = read("src/lib/api/errors.ts");
  assert.match(errors, /desktopAwareSessionMessage\(STATUS_ERRORS\[401\]\.message\)/);
  for (const rel of [
    "src/features/reports/reports-page.tsx",
    "src/features/agent-workspace/use-run-monitor.ts",
    "src/features/datasets/dataset-state.ts",
    "src/features/settings/ai-providers/provider-error-message.ts",
  ]) {
    assert.match(read(rel), /desktopAwareSessionMessage\(/, rel);
  }
  const { notebookExportNotice } = await import(
    "../src/features/results/notebook-export-state.ts"
  );
  assert.match(notebookExportNotice("colab", true), /Downloads folder/);
  assert.match(notebookExportNotice("download", true), /Downloads folder/);
  assert.match(notebookExportNotice("download", false), /download started/);
});

test("internal plain anchor is a client-side Link", () => {
  const dialog = read("src/features/datasets/dataset-import-dialog.tsx");
  assert.match(dialog, /<Link href="\/workspace\/datasets\?add=image">/);
  assert.doesNotMatch(dialog, /<a href="\/workspace/);
});

test("per-launch desktop secret is read from shell injection only", () => {
  const secret = "a".repeat(64);
  assert.equal(
    desktopLaunchSecret({ __MELYRON_DESKTOP__: { launchSecret: secret } }),
    secret,
  );
  // Web / missing / malformed values yield null (sidecar fails closed).
  assert.equal(desktopLaunchSecret(undefined), null);
  assert.equal(desktopLaunchSecret({}), null);
  assert.equal(desktopLaunchSecret({ __MELYRON_DESKTOP__: {} }), null);
  for (const bad of ["short", "has spaces in it padding padding", 42, null]) {
    assert.equal(
      desktopLaunchSecret({ __MELYRON_DESKTOP__: { launchSecret: bad } }),
      null,
      String(bad),
    );
  }
  // The secret is never persisted by the runtime adapter.
  const runtime = read("src/lib/runtime.ts");
  assert.doesNotMatch(runtime, /sessionStorage|localStorage/);
});

test("worker health notice surfaces gave-up and repeated restarts only", () => {
  // Web health / older sidecar / malformed bodies: nothing to report.
  for (const payload of [null, undefined, {}, { status: "healthy" },
    { workers: null }, { workers: { beat: "running" } }]) {
    assert.equal(workerHealthNotice(payload), null);
  }
  // Normal startup and a single brief restart stay silent.
  assert.equal(workerHealthNotice({ workers: {
    "training-worker": { state: "starting", restarts: 0 },
    "light-worker": { state: "restarting", restarts: 1 },
    beat: { state: "running", restarts: 0 },
  } }), null);
  // Repeated restarts surface a softer notice.
  assert.match(workerHealthNotice({ workers: {
    "light-worker": { state: "restarting", restarts: 3 },
  } }), /restarting repeatedly \(light-worker\)/);
  // Give-up cooldown surfaces with the retry wait.
  const notice = workerHealthNotice({ workers: {
    "training-worker": { state: "gave_up", gave_up: true, restarts: 9, retry_in_seconds: 240 },
    beat: { state: "running", restarts: 0 },
  } });
  assert.match(notice, /stopped after repeated failures \(training-worker\)/);
  assert.match(notice, /retry automatically in about 4 minutes/);
  assert.match(notice, /restart Melyron/);
  // The banner is wired into the app shell, desktop-gated.
  const shell = read("src/components/layout/app-shell.tsx");
  assert.match(shell, /DesktopWorkerHealthBanner/);
  assert.match(shell, /workerHealthNotice\(payload\)/);
  assert.match(shell, /15_000/);
});
