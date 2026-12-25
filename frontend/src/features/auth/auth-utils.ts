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
    const body = "body" in error ? (error as Error & { body: unknown }).body : null;
    const detail = body && typeof body === "object" && "detail" in body
      ? String((body as { detail: unknown }).detail)
      : "";
    if (action === "login" && status === 403 && detail === "This account has been deactivated") {
      return "This account has been deactivated. Contact support if you need help restoring access.";
    }
    if (action === "login" && status === 401) return "The email or password is incorrect.";
    if (action === "login" && status === 403) return "Please verify your email before signing in.";
    if (action === "register" && status === 400) return "An account with this email already exists.";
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
