/**
 * Account-recovery contract (PUX-01): the backend endpoints existed
 * with no UI. These paths/payloads mirror backend/app/api/routes/auth.py.
 */
import { translate, type Locale } from "../i18n/locale.ts";

export const PASSWORD_RESET_REQUEST_PATH = "/auth/password-reset/request";
export const PASSWORD_RESET_COMPLETE_PATH = "/auth/password-reset/complete";
export const RESEND_VERIFICATION_PATH = "/auth/resend-verification";

export function validateNewPassword(
  password: string,
  confirmation: string,
  locale: Locale = "en",
): string | null {
  if (password.length < 8) return translate(locale, "auth.common.passwordTooShort");
  if (new TextEncoder().encode(password).length > 72) {
    return translate(locale, "auth.common.passwordTooLongShort");
  }
  if (password !== confirmation) return translate(locale, "auth.common.passwordMismatch");
  return null;
}

export interface ResetTokenExtraction {
  token: string | null;
  /** Cleaned query string, including the leading "?" or empty. */
  search: string;
  /** Cleaned fragment, including the leading "#" or empty. */
  hash: string;
}

/**
 * FE-M2: the one-time reset token is read client-side only, never by
 * a Server Component, so it stays out of the RSC payload. The
 * fragment form (`/login#reset_token=...`) is preferred because a
 * fragment is never sent to the server or written to access logs;
 * the legacy query form from already-sent reset emails is still
 * accepted here and stripped immediately. Other parameters (e.g.
 * `next`) are preserved. Backend follow-up: notification_service
 * should emit the fragment form so the token never reaches server
 * logs at all.
 */
export function extractResetTokenFromUrl(
  search: string,
  hash: string,
): ResetTokenExtraction {
  const searchParams = new URLSearchParams(search.replace(/^\?/, ""));
  const hashParams = new URLSearchParams(hash.replace(/^#/, ""));
  const raw = hashParams.get("reset_token") ?? searchParams.get("reset_token");
  searchParams.delete("reset_token");
  hashParams.delete("reset_token");
  const cleanedSearch = searchParams.toString();
  const cleanedHash = hashParams.toString();
  return {
    token: raw && raw.length > 0 ? raw : null,
    search: cleanedSearch ? `?${cleanedSearch}` : "",
    hash: cleanedHash ? `#${cleanedHash}` : "",
  };
}
