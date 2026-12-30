// Desktop runtime adapter: the single place that knows about Tauri.
//
// On desktop, the Tauri shell injects `window.__MELYRON_DESKTOP__`
// (initialization_script in desktop/src-tauri/src/main.rs) with the
// loopback API base URL of the backend sidecar, whose port is chosen at
// launch. On the web none of these globals exist and every helper here
// returns its neutral value, so web behaviour is unchanged.
//
// Feature code must not scatter platform checks; it reads the API base
// through client.ts (which consults this module) and the download URL
// through desktopDownloadUrl below.

export interface DesktopRuntimeConfig {
  apiBaseUrl?: unknown;
}

interface RuntimeGlobals {
  __MELYRON_DESKTOP__?: DesktopRuntimeConfig;
  __TAURI_INTERNALS__?: unknown;
  __TAURI__?: unknown;
}

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]", "::1"]);

function globals(source: unknown): RuntimeGlobals {
  return (source ?? {}) as RuntimeGlobals;
}

/** True when running inside the Tauri desktop shell. */
export function isDesktopRuntime(
  source: unknown = typeof window !== "undefined" ? window : undefined,
): boolean {
  const g = globals(source);
  return Boolean(g.__MELYRON_DESKTOP__ || g.__TAURI_INTERNALS__ || g.__TAURI__);
}

/**
 * The sidecar API origin injected by the shell, or null on the web /
 * when the injected value is not a plain loopback http(s) origin. A
 * non-loopback value is refused rather than trusted: the desktop
 * backend is loopback-only by design, so anything else means the
 * injection was tampered with or misconfigured.
 */
export function desktopApiBaseUrl(
  source: unknown = typeof window !== "undefined" ? window : undefined,
): string | null {
  const raw = globals(source).__MELYRON_DESKTOP__?.apiBaseUrl;
  if (typeof raw !== "string" || !raw.trim()) return null;
  let parsed: URL;
  try {
    parsed = new URL(raw.trim());
  } catch {
    return null;
  }
  if (
    (parsed.protocol !== "http:" && parsed.protocol !== "https:")
    || parsed.username
    || parsed.password
    || parsed.search
    || parsed.hash
    || !LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase())
  ) {
    return null;
  }
  const path = parsed.pathname.replace(/\/+$/, "");
  return path && path !== "/"
    ? `${parsed.protocol}//${parsed.host}${path}`
    : `${parsed.protocol}//${parsed.host}`;
}

/**
 * Public desktop download link, from NEXT_PUBLIC_DESKTOP_DOWNLOAD_URL.
 * Unset (the current state: the product is not publicly announced and
 * no installer is published) or non-https values return null, and the
 * landing page renders a disabled "coming soon" state instead of a
 * dead or placeholder link.
 */
export function desktopDownloadUrl(
  configured: string | undefined = process.env.NEXT_PUBLIC_DESKTOP_DOWNLOAD_URL,
): string | null {
  const value = configured?.trim();
  if (!value) return null;
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    return null;
  }
  if (parsed.protocol !== "https:" || parsed.username || parsed.password) {
    return null;
  }
  return parsed.toString();
}

// CSRF double-submit token, in memory only. Same-origin web reads it
// from document.cookie as before; cross-origin desktop cannot (the
// cookie belongs to the API origin), so client.ts captures the
// X-CSRF-Token response header into this store and prefers it.
let csrfToken: string | null = null;

export function setCsrfToken(token: string | null): void {
  csrfToken = token && token.trim() ? token : null;
}

export function getCsrfToken(): string | null {
  return csrfToken;
}
