import { ApiNetworkError } from "@/lib/api/errors";
import { translate, type Locale } from "../i18n/locale.ts";
export {
  authLoginHref,
  DEFAULT_AUTH_DESTINATION,
  safeAuthDestination,
} from "./auth-destination";

export function firstAuthSearchParam(value: string | string[] | undefined): string | null {
  return Array.isArray(value) ? value[0] ?? null : value ?? null;
}

/**
 * FE-25: map a register failure back to the gate that caused it, so
 * the form can switch to the closed/invite state instead of leaving
 * an enabled submit that will keep failing the same way.  Matches
 * the backend's stable detail strings (and a future machine code).
 */
export function registrationModeFromError(
  error: unknown,
): "closed" | "invite" | null {
  if (!(error instanceof Error) || error.name !== "ApiError") return null;
  const code = "code" in error ? String((error as Error & { code: unknown }).code) : "";
  const body = "body" in error ? (error as Error & { body: unknown }).body : null;
  const detail = body && typeof body === "object" && "detail" in body
    ? String((body as { detail: unknown }).detail)
    : "";
  if (code === "registration_closed"
    || detail === "Registration is currently closed. Melyron is in private Beta.") {
    return "closed";
  }
  if (code === "invite_code_required"
    || detail === "A valid Beta invite code is required to register.") {
    return "invite";
  }
  return null;
}

export function authErrorMessage(error: unknown, action: "login" | "register", locale: Locale = "en"): string {
  if (error instanceof Error && error.name === "ApiTimeoutError") {
    return translate(locale, "auth.error.timeout");
  }

  if (error instanceof Error && error.name === "ApiError" && "status" in error) {
    const status = (error as Error & { status: number }).status;
    // CR4-26: branch on the stable machine code; message text is only
    // a legacy fallback, and a bare status never accuses a field.
    const code = "code" in error ? String((error as Error & { code: unknown }).code) : "";
    const body = "body" in error ? (error as Error & { body: unknown }).body : null;
    const detail = body && typeof body === "object" && "detail" in body
      ? String((body as { detail: unknown }).detail)
      : "";
    if (code === "account_deactivated" || code === "account_inactive"
      || (action === "login" && status === 403 && detail === "This account has been deactivated")) {
      return translate(locale, "auth.error.deactivated");
    }
    if (code === "email_verification_required"
      || (action === "login" && status === 403 && detail === "Please verify your email first")) {
      return translate(locale, "auth.error.verifyEmail");
    }
    if (code === "email_already_registered"
      || (action === "register" && status === 400 && detail === "Email already registered")) {
      return translate(locale, "auth.error.emailRegistered");
    }
    if (action === "register") {
      const gate = registrationModeFromError(error);
      if (gate === "closed") return translate(locale, "auth.register.closed");
      if (gate === "invite") return translate(locale, "auth.register.inviteRequiredError");
    }
    if (action === "login" && status === 401) return translate(locale, "auth.error.incorrectCredentials");
    if (status === 429) return error.message;
    if (status === 422) return translate(locale, "auth.error.checkInfo");
    if (status >= 500) return translate(locale, "auth.error.unavailable");
    return translate(locale, action === "login" ? "auth.error.loginFailed" : "auth.error.registerFailed");
  }

  if (error instanceof ApiNetworkError) {
    return error.message;
  }

  return translate(locale, action === "login" ? "auth.error.loginRetry" : "auth.error.registerRetry");
}
