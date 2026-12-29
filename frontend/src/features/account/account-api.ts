import { apiDownload, apiRequest } from "@/lib/api/client";
import { assertArray, assertFields } from "@/lib/api/response-validation";

// FE-M3: account responses are validated like the rest of the API.
const validateProfile = (value: unknown) => assertFields(value, {
  id: "nonempty-string", email: "nonempty-string",
  is_active: "boolean", created_at: "string",
});

const ACCOUNT_PATH = "/auth/account";

export interface AccountProfile {
  id: string;
  email: string;
  pending_email: string | null;
  is_active: boolean;
  created_at: string;
}

export interface AccountSession {
  id: string;
  created_at: string;
  last_activity_at: string;
  expires_at: string;
  is_current: boolean;
}

export function getAccountProfile(token: string, signal?: AbortSignal): Promise<AccountProfile> {
  return apiRequest(`${ACCOUNT_PATH}/profile`, { token, signal, validateResponse: validateProfile });
}

export function updateAccountProfile(token: string, email: string, current_password: string): Promise<AccountProfile> {
  return apiRequest(`${ACCOUNT_PATH}/profile`, {
    token,
    method: "PATCH",
    body: { email, current_password },
    validateResponse: validateProfile,
  });
}

export function changeAccountPassword(
  token: string,
  current_password: string,
  new_password: string,
): Promise<{ message: string }> {
  return apiRequest(`${ACCOUNT_PATH}/password`, {
    token,
    method: "POST",
    body: { current_password, new_password },
    validateResponse: (value) => assertFields(value, { message: "string" }),
  });
}

export function listAccountSessions(token: string, signal?: AbortSignal): Promise<AccountSession[]> {
  return apiRequest(`${ACCOUNT_PATH}/sessions`, {
    token, signal, validateResponse: (value) => assertArray(value),
  });
}

export function revokeAccountSession(token: string, sessionId: string): Promise<{ revoked: boolean }> {
  return apiRequest(`${ACCOUNT_PATH}/sessions/${encodeURIComponent(sessionId)}`, {
    token,
    method: "DELETE",
    validateResponse: (value) => assertFields(value, { revoked: "boolean" }),
  });
}

export function revokeOtherAccountSessions(token: string): Promise<{ revoked_count: number }> {
  return apiRequest(`${ACCOUNT_PATH}/sessions/revoke-others`, {
    token, method: "POST",
    validateResponse: (value) => assertFields(value, { revoked_count: "number" }),
  });
}

export function downloadAccountExport(token: string): Promise<Blob> {
  return apiDownload(`${ACCOUNT_PATH}/export`, { token });
}

export function deactivateAccount(token: string, current_password: string, confirmation: string): Promise<{ deactivated: boolean }> {
  return apiRequest(`${ACCOUNT_PATH}/deactivate`, {
    token,
    method: "POST",
    body: { current_password, confirmation },
    validateResponse: (value) => assertFields(value, { deactivated: "boolean" }),
  });
}
