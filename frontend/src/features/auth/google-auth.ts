export type GoogleAuthErrorCode =
  | "cancelled"
  | "not_configured"
  | "invalid_state"
  | "invalid_response"
  | "account_conflict"
  | "account_inactive"
  | "provider_unavailable"
  | "registration_closed";

import { translate, type Locale, type TranslationKey } from "../i18n/locale.ts";

const GOOGLE_AUTH_ERROR_KEYS: Record<GoogleAuthErrorCode, TranslationKey> = {
  cancelled: "auth.google.cancelled",
  not_configured: "auth.google.notConfigured",
  invalid_state: "auth.google.invalidState",
  invalid_response: "auth.google.invalidResponse",
  account_conflict: "auth.google.accountConflict",
  account_inactive: "auth.google.accountInactive",
  provider_unavailable: "auth.google.providerUnavailable",
  registration_closed: "auth.google.registrationClosed",
};

export function googleAuthErrorMessage(code: string | null | undefined, locale: Locale = "en"): string {
  const key = code && Object.hasOwn(GOOGLE_AUTH_ERROR_KEYS, code)
    ? GOOGLE_AUTH_ERROR_KEYS[code as GoogleAuthErrorCode]
    : GOOGLE_AUTH_ERROR_KEYS.invalid_response;
  return translate(locale, key);
}

export function buildGoogleLoginStartUrl(apiBaseUrl: string, destination: string): string {
  const base = apiBaseUrl.endsWith("/") ? apiBaseUrl : `${apiBaseUrl}/`;
  const url = new URL("auth/google/start", base);
  url.searchParams.set("next", destination);
  return url.toString();
}
