import { apiDownload, apiRequest } from "@/lib/api/client";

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
  return apiRequest(`${ACCOUNT_PATH}/profile`, { token, signal });
}

export function updateAccountProfile(token: string, email: string, current_password: string): Promise<AccountProfile> {
  return apiRequest(`${ACCOUNT_PATH}/profile`, {
    token,
    method: "PATCH",
    body: { email, current_password },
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
  });
}

export function listAccountSessions(token: string, signal?: AbortSignal): Promise<AccountSession[]> {
  return apiRequest(`${ACCOUNT_PATH}/sessions`, { token, signal });
}

export function revokeAccountSession(token: string, sessionId: string): Promise<{ revoked: boolean }> {
  return apiRequest(`${ACCOUNT_PATH}/sessions/${encodeURIComponent(sessionId)}`, {
    token,
    method: "DELETE",
  });
}

export function revokeOtherAccountSessions(token: string): Promise<{ revoked_count: number }> {
  return apiRequest(`${ACCOUNT_PATH}/sessions/revoke-others`, { token, method: "POST" });
}

export function downloadAccountExport(token: string): Promise<Blob> {
  return apiDownload(`${ACCOUNT_PATH}/export`, { token });
}

export function deactivateAccount(token: string, current_password: string, confirmation: string): Promise<{ deactivated: boolean }> {
  return apiRequest(`${ACCOUNT_PATH}/deactivate`, {
    token,
    method: "POST",
    body: { current_password, confirmation },
  });
}
