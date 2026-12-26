import { ApiNetworkError } from "@/lib/api/errors";
export {
  authLoginHref,
  DEFAULT_AUTH_DESTINATION,
  safeAuthDestination,
} from "./auth-destination";

export function firstAuthSearchParam(value: string | string[] | undefined): string | null {
  return Array.isArray(value) ? value[0] ?? null : value ?? null;
}

export function authErrorMessage(error: unknown, action: "login" | "register"): string {
  if (error instanceof Error && error.name === "ApiTimeoutError") {
    return "The request took too long. Please check your connection and try again.";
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
      return "This account has been deactivated. Contact support if you need help restoring access.";
    }
    if (code === "email_verification_required"
      || (action === "login" && status === 403 && detail === "Please verify your email first")) {
      return "Please verify your email before signing in.";
    }
    if (code === "email_already_registered"
      || (action === "register" && status === 400 && detail === "Email already registered")) {
      return "An account with this email already exists.";
    }
    if (action === "login" && status === 401) return "The email or password is incorrect.";
    if (status === 429) return error.message;
    if (status === 422) return "Please check the information and try again.";
    if (status >= 500) return "The service is temporarily unavailable. Please try again shortly.";
    return action === "login"
      ? "We could not sign you in. Please check your details and try again."
      : "We could not create your account. Please check your details and try again.";
  }

  if (error instanceof ApiNetworkError) {
    return error.message;
  }

  return action === "login"
    ? "We could not sign you in. Please try again."
    : "We could not create your account. Please try again.";
}
