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
