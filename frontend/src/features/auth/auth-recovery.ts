/**
 * Account-recovery contract (PUX-01): the backend endpoints existed
 * with no UI. These paths/payloads mirror backend/app/api/routes/auth.py.
 */
export const PASSWORD_RESET_REQUEST_PATH = "/auth/password-reset/request";
export const PASSWORD_RESET_COMPLETE_PATH = "/auth/password-reset/complete";
export const RESEND_VERIFICATION_PATH = "/auth/resend-verification";

export function validateNewPassword(
  password: string,
  confirmation: string,
): string | null {
  if (password.length < 8) return "Use at least 8 characters.";
  if (new TextEncoder().encode(password).length > 72) {
    return "Password must be at most 72 bytes.";
  }
  if (password !== confirmation) return "Passwords do not match.";
  return null;
}
