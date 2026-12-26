/**
 * CR4-19: one download path — delayed object-URL revocation (an
 * immediate revoke can cancel the download in some browsers) and a
 * filename cap that preserves the extension.
 */
export const OBJECT_URL_REVOKE_DELAY_MS = 1000;
export const MAX_FILENAME_LENGTH = 180;

export function truncateFilename(filename: string, maxLength = MAX_FILENAME_LENGTH): string {
  if (filename.length <= maxLength) return filename;
  const dot = filename.lastIndexOf(".");
  const extension = dot > 0 && filename.length - dot <= 16 ? filename.slice(dot) : "";
  const stem = extension ? filename.slice(0, dot) : filename;
  return `${stem.slice(0, Math.max(1, maxLength - extension.length))}${extension}`;
}

export function saveBlobAsDownload(
  blob: Blob,
  filename: string,
  deps: {
    createObjectURL?: (blob: Blob) => string;
    revokeObjectURL?: (url: string) => void;
    setTimeoutFn?: (callback: () => void, ms: number) => unknown;
    documentRef?: Document;
  } = {},
): void {
  const createObjectURL = deps.createObjectURL ?? ((value: Blob) => URL.createObjectURL(value));
  const revokeObjectURL = deps.revokeObjectURL ?? ((url: string) => URL.revokeObjectURL(url));
  const setTimeoutFn = deps.setTimeoutFn
    ?? ((callback: () => void, ms: number) => window.setTimeout(callback, ms));
  const documentRef = deps.documentRef ?? document;
  const url = createObjectURL(blob);
  const anchor = documentRef.createElement("a");
  anchor.href = url;
  anchor.download = truncateFilename(filename);
  documentRef.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeoutFn(() => revokeObjectURL(url), OBJECT_URL_REVOKE_DELAY_MS);
}
