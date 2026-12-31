import { isDesktopRuntime } from "./runtime.ts";

/**
 * CR4-19: one download path — delayed object-URL revocation (an
 * immediate revoke can cancel the download in some browsers) and a
 * filename cap that preserves the extension. Every blob/data-URL
 * download in the app goes through here so desktop gets the same
 * behaviour and the same feedback everywhere: the Tauri WebView
 * shows no download shelf, so without this the file would land in
 * the user's Downloads folder with no visible confirmation.
 */
export const OBJECT_URL_REVOKE_DELAY_MS = 1000;
/** Desktop WebView downloads can take far longer to start/complete
 * than a browser's (no download shelf, large model/report blobs);
 * revoking after 1s can cancel them. Hold the URL for a minute. */
export const DESKTOP_OBJECT_URL_REVOKE_DELAY_MS = 60_000;
export const MAX_FILENAME_LENGTH = 180;
export const DOWNLOAD_FEEDBACK_MS = 6000;

const WINDOWS_RESERVED_STEMS = new Set([
  "con", "prn", "aux", "nul",
  ...Array.from({ length: 9 }, (_, i) => `com${i + 1}`),
  ...Array.from({ length: 9 }, (_, i) => `lpt${i + 1}`),
]);

/**
 * Make a filename safe on Windows (the desktop target): replace
 * invalid characters (<>:"/\\|?* and control chars), strip trailing
 * dots/spaces Windows silently drops (which would change the name /
 * break extension matching), and defuse reserved device stems
 * (CON, NUL, COM1, ... with any extension).
 */
export function sanitizeFilename(filename: string): string {
  const cleaned = filename.replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_");
  const dot = cleaned.lastIndexOf(".");
  const hasExtension = dot > 0 && cleaned.length - dot <= 16;
  let stem = hasExtension ? cleaned.slice(0, dot) : cleaned;
  const extension = hasExtension ? cleaned.slice(dot).replace(/[. ]+$/, "") : "";
  stem = stem.replace(/[. ]+$/, "");
  if (!stem) stem = "download";
  // Windows reserves the component before the first dot too
  // (aux.tar.gz is as unusable as aux.txt).
  const firstComponent = stem.split(".")[0];
  if (WINDOWS_RESERVED_STEMS.has(firstComponent.toLowerCase())) {
    stem = `${firstComponent}_${stem.slice(firstComponent.length)}`;
  }
  return `${stem}${extension === "." ? "" : extension}`;
}

export function truncateFilename(filename: string, maxLength = MAX_FILENAME_LENGTH): string {
  const sanitized = sanitizeFilename(filename);
  if (sanitized.length <= maxLength) return sanitized;
  const dot = sanitized.lastIndexOf(".");
  const extension = dot > 0 && sanitized.length - dot <= 16 ? sanitized.slice(dot) : "";
  const stem = extension ? sanitized.slice(0, dot) : sanitized;
  // Truncation can land on a dot/space; strip again so the result
  // stays Windows-safe.
  const cut = stem
    .slice(0, Math.max(1, maxLength - extension.length))
    .replace(/[. ]+$/, "") || "download";
  return `${cut}${extension}`;
}

export function downloadFeedbackMessage(
  filename: string,
  desktop: boolean = isDesktopRuntime(),
): string {
  const name = truncateFilename(filename);
  return desktop
    ? `Saved to your Downloads folder: ${name}`
    : `Download started: ${name}`;
}

interface DownloadDeps {
  createObjectURL?: (blob: Blob) => string;
  revokeObjectURL?: (url: string) => void;
  setTimeoutFn?: (callback: () => void, ms: number) => unknown;
  documentRef?: Document;
  desktop?: boolean;
  showFeedback?: boolean;
}

function showDownloadFeedback(
  message: string,
  documentRef: Document,
  setTimeoutFn: (callback: () => void, ms: number) => unknown,
): void {
  try {
    const existing = documentRef.querySelector?.(".download-feedback");
    const node = (existing ?? documentRef.createElement("div")) as HTMLElement;
    node.className = "download-feedback";
    node.setAttribute?.("role", "status");
    node.setAttribute?.("aria-live", "polite");
    node.textContent = message;
    if (!existing) documentRef.body.appendChild(node);
    setTimeoutFn(() => { node.remove?.(); }, DOWNLOAD_FEEDBACK_MS);
  } catch {
    // Feedback is best-effort; never fail the download for it.
  }
}

/** Save an already-created object/data URL under `filename`. */
export function saveUrlAsDownload(
  url: string,
  filename: string,
  deps: DownloadDeps = {},
): string {
  const setTimeoutFn = deps.setTimeoutFn
    ?? ((callback: () => void, ms: number) => window.setTimeout(callback, ms));
  const documentRef = deps.documentRef ?? document;
  const anchor = documentRef.createElement("a");
  anchor.href = url;
  anchor.download = truncateFilename(filename);
  documentRef.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  const message = downloadFeedbackMessage(filename, deps.desktop);
  if (deps.showFeedback !== false) {
    showDownloadFeedback(message, documentRef, setTimeoutFn);
  }
  return message;
}

export function saveBlobAsDownload(
  blob: Blob,
  filename: string,
  deps: DownloadDeps = {},
): string {
  const createObjectURL = deps.createObjectURL ?? ((value: Blob) => URL.createObjectURL(value));
  const revokeObjectURL = deps.revokeObjectURL ?? ((url: string) => URL.revokeObjectURL(url));
  const setTimeoutFn = deps.setTimeoutFn
    ?? ((callback: () => void, ms: number) => window.setTimeout(callback, ms));
  const url = createObjectURL(blob);
  const message = saveUrlAsDownload(url, filename, { ...deps, setTimeoutFn });
  const desktop = deps.desktop ?? isDesktopRuntime();
  setTimeoutFn(
    () => revokeObjectURL(url),
    desktop ? DESKTOP_OBJECT_URL_REVOKE_DELAY_MS : OBJECT_URL_REVOKE_DELAY_MS,
  );
  return message;
}
