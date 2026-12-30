import { desktopAwareSessionMessage } from "../../lib/runtime.ts";
export function validatePasswordChange(currentPassword: string, nextPassword: string, confirmation: string): string | null {
  if (!currentPassword) return "Enter your current password.";
  if (nextPassword.length < 8) return "Use at least 8 characters for the new password.";
  if (new TextEncoder().encode(nextPassword).length > 72) return "The new password must be at most 72 UTF-8 bytes.";
  if (nextPassword !== confirmation) return "The new passwords do not match.";
  if (currentPassword === nextPassword) return "Choose a password different from the current password.";
  return null;
}

export function accountErrorMessage(error: unknown): string {
  const status = error && typeof error === "object" && "status" in error
    ? Number(error.status)
    : undefined;
  const body = error && typeof error === "object" && "body" in error
    ? (error as { body: unknown }).body
    : null;
  const detail = body && typeof body === "object" && "detail" in body
    ? String((body as { detail: unknown }).detail)
    : "";
  const name = error && typeof error === "object" && "name" in error
    ? String(error.name)
    : "";
  if (name === "ApiTimeoutError") return "The request timed out. Check your connection and try again.";
  if (name === "ApiNetworkError") return "A network error prevented the request. Check your connection and try again.";
  if (detail === "The current password is incorrect.") return "The current password is incorrect.";
  if (detail === "Email changes are unavailable for accounts linked to Google.") return detail;
  if (detail === "Choose a password different from the current password.") return detail;
  if (detail === 'Type "DEACTIVATE" to confirm this action.') return detail;
  if (status === 401) return desktopAwareSessionMessage("Your sign-in has expired. Sign in again to continue.");
  if (status === 403) return "The server could not verify this account action. Check your current password and try again.";
  if (status === 409) return "This account has an active analysis or changed during the request. Resolve it and try again.";
  if (status === 422) return "Check the information and confirmation text, then try again.";
  return "The account request could not be completed. Please try again.";
}
