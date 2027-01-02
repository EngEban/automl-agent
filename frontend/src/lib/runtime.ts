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
  launchSecret?: unknown;
  openExternalUrl?: unknown;
}

interface TauriInternals {
  invoke?: (command: string, args?: Record<string, unknown>) => Promise<unknown>;
}

interface TauriGlobal {
  opener?: { openUrl?: (url: string) => Promise<unknown> };
  core?: { invoke?: TauriInternals["invoke"] };
}

interface RuntimeGlobals {
  __MELYRON_DESKTOP__?: DesktopRuntimeConfig;
  __TAURI_INTERNALS__?: TauriInternals;
  __TAURI__?: TauriGlobal;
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
 * Per-launch desktop session secret injected by the shell in
 * memory only (never persisted to storage). The sidecar requires
 * it for POST /auth/desktop-session, so forgeable loopback
 * Origin/header values alone cannot mint a session. Returns null
 * on the web or when the injected value is malformed; the caller
 * then sends no secret and the sidecar fails closed.
 */
export function desktopLaunchSecret(
  source: unknown = typeof window !== "undefined" ? window : undefined,
): string | null {
  const raw = globals(source).__MELYRON_DESKTOP__?.launchSecret;
  if (typeof raw !== "string") return null;
  const value = raw.trim();
  return /^[A-Za-z0-9_-]{32,256}$/.test(value) ? value : null;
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

/**
 * Which CSRF token a mutation should send (Batch 07).
 *
 * A readable `automl_csrf` cookie always wins: on the web it is the
 * current double-submit value, including after another tab rotated
 * the session (refresh re-issues the cookie). Preferring the
 * in-memory copy there shadowed the fresh cookie with a stale
 * token, so every later refresh/mutation failed CSRF (403) until a
 * reload — a routine cross-tab rotation permanently broke renewal
 * in the other tab. The in-memory copy is only the fallback for
 * desktop, where the cookie belongs to the loopback API origin and
 * document.cookie cannot see it.
 */
export function resolveCsrfToken(
  cookieHeader: string | null | undefined,
  storedToken: string | null,
): string | null {
  if (cookieHeader) {
    const cookie = cookieHeader
      .split(";")
      .map((part) => part.trim())
      .find((part) => part.startsWith("automl_csrf="));
    if (cookie) {
      const raw = cookie.slice(cookie.indexOf("=") + 1);
      if (raw) {
        try {
          return decodeURIComponent(raw);
        } catch {
          return raw;
        }
      }
    }
  }
  return storedToken && storedToken.trim() ? storedToken : null;
}

/**
 * Transport-failure copy that is honest on desktop (Batch 07):
 * there is no internet connection to check — the loopback backend
 * sidecar is down, restarting, or wedged. Web copy is unchanged.
 */
export function desktopAwareNetworkMessage(
  desktop: boolean = isDesktopRuntime(),
): string {
  return desktop
    ? "The local Melyron backend could not be reached. It may be restarting; wait a moment and try again. If this keeps happening, restart Melyron."
    : "The service could not be reached. Check your connection and try again.";
}

export function desktopAwareTimeoutMessage(
  desktop: boolean = isDesktopRuntime(),
): string {
  return desktop
    ? "The local Melyron backend did not respond in time. It may still be working or restarting; wait a moment and try again."
    : "The request took longer than expected.";
}

/**
 * 401 copy that is honest on desktop: there is no sign-in page or
 * credential to re-enter there, only the auto local session. Web
 * callers keep their exact existing message.
 */
export function desktopAwareSessionMessage(
  webMessage: string,
  desktop: boolean = isDesktopRuntime(),
): string {
  return desktop
    ? "Your local desktop session could not be verified. Restart Melyron, then try again."
    : webMessage;
}

function isSafeExternalUrl(value: string): boolean {
  try {
    const parsed = new URL(value);
    if (parsed.protocol === "mailto:") return Boolean(parsed.pathname);
    return parsed.protocol === "https:" && !parsed.username && !parsed.password;
  } catch {
    return false;
  }
}

/**
 * Open an external https/mailto URL in the user's real browser (or
 * mail client). A plain window.open / target=_blank inside the
 * Tauri WebView either does nothing or navigates the app window
 * away from Melyron, so on desktop this goes through the shell's
 * opener plugin (plugin:opener|open_url) when the shell provides
 * it, falling back to window.open only if the opener is absent or
 * rejects. On the web it is exactly window.open with noopener.
 * Returns false for unsafe URLs or when nothing could be opened,
 * so callers can show a copyable link instead of failing silently.
 */
export async function openExternalUrl(
  url: string,
  deps: {
    source?: unknown;
    openWindow?: (url: string) => unknown;
  } = {},
): Promise<boolean> {
  if (!isSafeExternalUrl(url)) return false;
  const source = deps.source
    ?? (typeof window !== "undefined" ? window : undefined);
  const g = globals(source);
  if (isDesktopRuntime(source)) {
    const injected = g.__MELYRON_DESKTOP__?.openExternalUrl;
    const opener = g.__TAURI__?.opener?.openUrl;
    const invoke = g.__TAURI_INTERNALS__?.invoke ?? g.__TAURI__?.core?.invoke;
    try {
      if (typeof injected === "function") {
        await (injected as (value: string) => unknown)(url);
        return true;
      }
      if (typeof opener === "function") {
        await opener(url);
        return true;
      }
      if (typeof invoke === "function") {
        await invoke("plugin:opener|open_url", { url });
        return true;
      }
    } catch {
      // Opener missing/denied in this shell build: fall through to
      // window.open rather than leaving the click dead.
    }
  }
  const openWindow = deps.openWindow
    ?? ((value: string) => (typeof window !== "undefined"
      ? window.open(value, "_blank", "noopener,noreferrer")
      : null));
  try {
    return Boolean(openWindow(url));
  } catch {
    return false;
  }
}

/**
 * Worker-health notice for the desktop banner, from a /health body.
 *
 * The sidecar supervisor reports each background child (training /
 * light worker, beat) in `workers`. A child in the give-up cooldown
 * means queued work silently waits for minutes, so it always
 * surfaces; a child restarting repeatedly (3+ consecutive failures)
 * surfaces as a softer notice, while a single brief restart backoff
 * and the normal API-first startup delay stay silent. Anything
 * malformed (web health, older sidecar, foreign body) reads as
 * "nothing to report" — never as an outage.
 */
export function workerHealthNotice(payload: unknown): string | null {
  if (!payload || typeof payload !== "object") return null;
  const workers = (payload as { workers?: unknown }).workers;
  if (!workers || typeof workers !== "object") return null;
  const gaveUp: string[] = [];
  const restarting: string[] = [];
  let retrySeconds: number | null = null;
  for (const [name, raw] of Object.entries(workers)) {
    if (!raw || typeof raw !== "object") continue;
    const child = raw as {
      state?: unknown;
      gave_up?: unknown;
      restarts?: unknown;
      retry_in_seconds?: unknown;
    };
    const retry = typeof child.retry_in_seconds === "number"
      && Number.isFinite(child.retry_in_seconds)
      && child.retry_in_seconds >= 0
      ? child.retry_in_seconds
      : null;
    if (child.state === "gave_up" || child.gave_up === true) {
      gaveUp.push(name);
      if (retry !== null) {
        retrySeconds = retrySeconds === null
          ? retry
          : Math.min(retrySeconds, retry);
      }
    } else if (
      child.state === "restarting"
      && typeof child.restarts === "number"
      && child.restarts >= 3
    ) {
      restarting.push(name);
    }
  }
  if (gaveUp.length > 0) {
    const retryText = retrySeconds === null
      ? "Melyron will retry automatically."
      : retrySeconds < 90
        ? "Melyron will retry automatically in about a minute."
        : `Melyron will retry automatically in about ${Math.round(retrySeconds / 60)} minutes.`;
    return `Background worker stopped after repeated failures (${gaveUp.join(", ")}). `
      + `Queued work will wait until it recovers. ${retryText} `
      + "If this keeps happening, restart Melyron.";
  }
  if (restarting.length > 0) {
    return `Background worker is restarting repeatedly (${restarting.join(", ")}). `
      + "Queued work may be delayed.";
  }
  return null;
}
