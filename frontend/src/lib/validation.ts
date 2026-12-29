/**
 * CR4-14: client mirrors of backend contract limits, in one place.
 * Sources: backend/app/schemas/user.py (password 8..72 UTF-8 bytes),
 * image batch limits declared in the UI/backend (32 files), dataset
 * name/notes bounds used by the dialogs (255 / 5000).
 */
export const PASSWORD_MIN_CHARS = 8;
export const PASSWORD_MAX_UTF8_BYTES = 72;
export const DATASET_NAME_MAX_LENGTH = 255;
export const DATASET_NOTES_MAX_LENGTH = 5000;
export const IMAGE_BATCH_MAX_FILES = 32;
export const IMAGE_FILE_MAX_BYTES = 10 * 1024 * 1024; // backend IMAGE_PREDICT_MAX_IMAGE_SIZE_MB default
export const IMAGE_BATCH_MAX_TOTAL_BYTES = 200 * 1024 * 1024;
export const TABULAR_UPLOAD_MAX_BYTES = 200 * 1024 * 1024;

export function utf8ByteLength(value: string): number {
  return new TextEncoder().encode(value).length;
}

/**
 * Permissive email check: one @, non-empty local part, dotted domain.
 * Deliberately accepts unicode domains/addresses the old ASCII-ish
 * pattern rejected; the backend EmailStr remains authoritative.
 */
export function isValidEmail(value: string): boolean {
  const email = value.trim();
  if (!email || email.length > 320 || /\s/.test(email)) return false;
  const at = email.lastIndexOf("@");
  if (at <= 0 || at === email.length - 1) return false;
  const local = email.slice(0, at);
  const domain = email.slice(at + 1);
  if (local.startsWith(".") || local.endsWith(".") || local.includes("..")) return false;
  if (!domain.includes(".") || domain.startsWith(".") || domain.endsWith(".")) return false;
  if (domain.includes("..")) return false;
  return domain.split(".").every((label) => label.length > 0 && !label.startsWith("-") && !label.endsWith("-"));
}

export function validatePassword(value: string): string | null {
  if (Array.from(value).length < PASSWORD_MIN_CHARS) {
    return `Use at least ${PASSWORD_MIN_CHARS} characters.`;
  }
  if (utf8ByteLength(value) > PASSWORD_MAX_UTF8_BYTES) {
    return `Use at most ${PASSWORD_MAX_UTF8_BYTES} bytes (some characters count as more than one byte).`;
  }
  return null;
}

export function validateEmailField(value: string): string | null {
  return isValidEmail(value) ? null : "Enter a valid email address.";
}

/**
 * FE-27: a configured support address is interpolated into a mailto:
 * URL, so it must be a plain address — no header/query injection
 * characters (``?``, ``&``, ``#`` …) that isValidEmail alone allows
 * in the local part.  Returns the trimmed address or null.
 */
export function validSupportEmail(value: string | undefined | null): string | null {
  if (!value) return null;
  const email = value.trim();
  if (!isValidEmail(email)) return null;
  if (/[?&#%<>"'\\,;:\[\]()\s]/.test(email)) return null;
  return email;
}

export interface FileLike {
  name: string;
  size: number;
}

export function validateImageBatch(files: readonly FileLike[]): string | null {
  if (files.length === 0) return "Choose at least one image.";
  if (files.length > IMAGE_BATCH_MAX_FILES) {
    return `Choose at most ${IMAGE_BATCH_MAX_FILES} images at a time (you selected ${files.length}).`;
  }
  const oversized = files.find((file) => file.size > IMAGE_FILE_MAX_BYTES);
  if (oversized) {
    return `"${oversized.name}" is larger than ${Math.round(IMAGE_FILE_MAX_BYTES / (1024 * 1024))} MB.`;
  }
  const total = files.reduce((sum, file) => sum + file.size, 0);
  if (total > IMAGE_BATCH_MAX_TOTAL_BYTES) {
    return `The selected images total more than ${Math.round(IMAGE_BATCH_MAX_TOTAL_BYTES / (1024 * 1024))} MB.`;
  }
  return null;
}

export function validateDatasetName(value: string): string | null {
  const name = value.trim();
  if (!name) return "Give the dataset a name.";
  if (name.length > DATASET_NAME_MAX_LENGTH) {
    return `Use at most ${DATASET_NAME_MAX_LENGTH} characters.`;
  }
  return null;
}

export function validateDatasetNotes(value: string): string | null {
  return value.length > DATASET_NOTES_MAX_LENGTH
    ? `Use at most ${DATASET_NOTES_MAX_LENGTH} characters.`
    : null;
}
