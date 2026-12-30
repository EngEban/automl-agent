import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, root), "utf8");

const { isDesktopRuntime, desktopApiBaseUrl, desktopDownloadUrl, getCsrfToken, setCsrfToken } =
  await import("../src/lib/runtime.ts");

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
  assert.match(auth, /delaysMs = \[0, 1000, 2000, 4000, 8000\]/);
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
