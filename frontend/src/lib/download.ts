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
export const MAX_FILENAME_LENGTH = 180;
export const DOWNLOAD_FEEDBACK_MS = 6000;

export function truncateFilename(filename: string, maxLength = MAX_FILENAME_LENGTH): string {
  if (filename.length <= maxLength) return filename;
  const dot = filename.lastIndexOf(".");
  const extension = dot > 0 && filename.length - dot <= 16 ? filename.slice(dot) : "";
  const stem = extension ? filename.slice(0, dot) : filename;
  return `${stem.slice(0, Math.max(1, maxLength - extension.length))}${extension}`;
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
  setTimeoutFn(() => revokeObjectURL(url), OBJECT_URL_REVOKE_DELAY_MS);
  return message;
}
