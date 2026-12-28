export type GoogleAuthErrorCode =
  | "cancelled"
  | "not_configured"
  | "invalid_state"
  | "invalid_response"
  | "account_conflict"
  | "account_inactive"
  | "provider_unavailable"
  | "registration_closed";

const GOOGLE_AUTH_ERRORS: Record<GoogleAuthErrorCode, string> = {
  cancelled: "Google sign-in was cancelled. You can try again or use your email and password.",
  not_configured: "Google sign-in is not configured. Use email and password or contact support.",
  invalid_state: "This Google sign-in expired or could not be verified. Start again.",
  invalid_response: "Google could not verify this sign-in. Please try again.",
  account_conflict: "An account already uses this email. Sign in with that account; automatic linking is disabled.",
  account_inactive: "This account is inactive or deactivated. Contact support.",
  provider_unavailable: "Google sign-in is temporarily unavailable. Please try again shortly.",
  registration_closed: "Melyron is in private Beta and new Google sign-ups are invite-only or closed. Existing accounts can still sign in.",
};

export function googleAuthErrorMessage(code: string | null | undefined): string {
  if (!code || !Object.hasOwn(GOOGLE_AUTH_ERRORS, code)) return GOOGLE_AUTH_ERRORS.invalid_response;
  return GOOGLE_AUTH_ERRORS[code as GoogleAuthErrorCode];
}

export function buildGoogleLoginStartUrl(apiBaseUrl: string, destination: string): string {
  const base = apiBaseUrl.endsWith("/") ? apiBaseUrl : `${apiBaseUrl}/`;
  const url = new URL("auth/google/start", base);
  url.searchParams.set("next", destination);
  return url.toString();
}
