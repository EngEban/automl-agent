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

/** Compound extensions that must survive truncation as a unit:
 * keeping only ".gz" would misdescribe a tarball. */
const COMPOUND_EXTENSIONS = [".tar.gz", ".tar.bz2", ".tar.xz", ".tar.zst"];
const EXTENSION_PATTERN = /^\.[A-Za-z0-9][A-Za-z0-9+_-]{0,14}$/;

/**
 * Split "stem" / ".ext" only when the suffix really looks like an
 * extension. A suffix with spaces or other punctuation ("my file.v2
 * final", "notes. draft") is part of the stem, not an extension to
 * preserve at the stem's expense during truncation.
 */
function splitExtension(cleaned: string): { stem: string; extension: string } {
  const lower = cleaned.toLowerCase();
  for (const compound of COMPOUND_EXTENSIONS) {
    if (lower.endsWith(compound) && cleaned.length > compound.length) {
      return {
        stem: cleaned.slice(0, -compound.length),
        extension: cleaned.slice(-compound.length),
      };
    }
  }
  const dot = cleaned.lastIndexOf(".");
  if (dot > 0) {
    const candidate = cleaned.slice(dot).replace(/[. ]+$/, "");
    if (EXTENSION_PATTERN.test(candidate)) {
      return { stem: cleaned.slice(0, dot), extension: candidate };
    }
  }
  // A bare ".pdf" is an extension with no stem, not a hidden file
  // named ".pdf" that Windows/Explorer would show extensionless.
  if (dot === 0 && EXTENSION_PATTERN.test(cleaned.replace(/[. ]+$/, ""))) {
    return { stem: "", extension: cleaned.replace(/[. ]+$/, "") };
  }
  return { stem: cleaned, extension: "" };
}

/** Replace unpaired surrogates, which cannot be encoded in a real
 * filename on any filesystem, with "_". Valid pairs pass through. */
function replaceLoneSurrogates(value: string): string {
  let result = "";
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(index + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        result += value.slice(index, index + 2);
        index += 1;
      } else {
        result += "_";
      }
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      result += "_";
    } else {
      result += value[index];
    }
  }
  return result;
}

/**
 * Make a filename safe on Windows (the desktop target): replace
 * invalid characters (<>:"/\\|?* and control chars), strip trailing
 * dots/spaces Windows silently drops (which would change the name /
 * break extension matching), and defuse reserved device stems
 * (CON, NUL, COM1, ... with any extension).
 */
export function sanitizeFilename(filename: string): string {
  const cleaned = replaceLoneSurrogates(filename)
    .replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_");
  const split = splitExtension(cleaned);
  let stem = split.stem.replace(/[. ]+$/, "");
  const extension = split.extension;
  if (!stem) stem = "download";
  // Windows reserves the component before the first dot too
  // (aux.tar.gz is as unusable as aux.txt).
  const firstComponent = stem.split(".")[0];
  if (WINDOWS_RESERVED_STEMS.has(firstComponent.toLowerCase())) {
    stem = `${firstComponent}_${stem.slice(firstComponent.length)}`;
  }
  return `${stem}${extension}`;
}

export function truncateFilename(filename: string, maxLength = MAX_FILENAME_LENGTH): string {
  const sanitized = sanitizeFilename(filename);
  if (sanitized.length <= maxLength) return sanitized;
  const { stem, extension } = splitExtension(sanitized);
  let cut = stem.slice(0, Math.max(1, maxLength - extension.length));
  // Never split a surrogate pair at the cut: a trailing high
  // surrogate would leave a lone surrogate in the saved filename.
  const lastCode = cut.charCodeAt(cut.length - 1);
  if (lastCode >= 0xd800 && lastCode <= 0xdbff) cut = cut.slice(0, -1);
  // Truncation can land on a dot/space; strip again so the result
  // stays Windows-safe.
  cut = cut.replace(/[. ]+$/, "") || "download";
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
  clearTimeoutFn?: (handle: unknown) => void;
  documentRef?: Document;
  desktop?: boolean;
  showFeedback?: boolean;
}

// The pending feedback-dismissal timer. A second download reuses
// the toast node, so the first download's timer must be cancelled
// or it removes the new message after whatever was left of the
// first message's display time.
let feedbackTimer: unknown = null;

function showDownloadFeedback(
  message: string,
  documentRef: Document,
  setTimeoutFn: (callback: () => void, ms: number) => unknown,
  clearTimeoutFn: (handle: unknown) => void,
): void {
  try {
    if (feedbackTimer !== null) {
      try { clearTimeoutFn(feedbackTimer); } catch { /* stale handle */ }
      feedbackTimer = null;
    }
    const existing = documentRef.querySelector?.(".download-feedback");
    const node = (existing ?? documentRef.createElement("div")) as HTMLElement;
    node.className = "download-feedback";
    node.setAttribute?.("role", "status");
    node.setAttribute?.("aria-live", "polite");
    node.textContent = message;
    if (!existing) documentRef.body.appendChild(node);
    feedbackTimer = setTimeoutFn(() => {
      feedbackTimer = null;
      node.remove?.();
    }, DOWNLOAD_FEEDBACK_MS) ?? null;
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
  const clearTimeoutFn = deps.clearTimeoutFn
    ?? ((handle: unknown) => window.clearTimeout(handle as number));
  const documentRef = deps.documentRef ?? document;
  const anchor = documentRef.createElement("a");
  anchor.href = url;
  anchor.download = truncateFilename(filename);
  documentRef.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  const message = downloadFeedbackMessage(filename, deps.desktop);
  if (deps.showFeedback !== false) {
    showDownloadFeedback(message, documentRef, setTimeoutFn, clearTimeoutFn);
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
