import { NOTEBOOK_PROVIDERS } from "./notebook-export-state.ts";
import { isRecord } from "../../lib/shared.ts";

/**
 * Pure state/logic for the direct Colab/Kaggle notebook handoff.
 *
 * The backend contract is:
 * - GET    /notebook-handoff/status
 * - POST   /notebook-handoff/google/connect  -> { authorization_url }
 * - DELETE /notebook-handoff/google          -> {disconnected, revoked, revocation_unconfirmed, note}
 * - POST   /notebook-handoff/kaggle          -> { configured, connected, username }
 * - DELETE /notebook-handoff/kaggle          -> {disconnected, revoked, revocation_unconfirmed, note}
 * - POST   /notebook-handoff/sessions/{session}/runs/{run}/open/{colab|kaggle}
 *          -> { url, provider, reused }
 * Errors carry a machine-readable code in the FastAPI `detail` object:
 * { detail: { code, message } }. Only allow-listed codes are surfaced, and
 * the user-facing text is always our own copy (never raw server text), in
 * line with the API client's error-normalization policy.
 */

export type NotebookHandoffProvider = "colab" | "kaggle";

export interface GoogleDriveHandoffStatus {
  configured: boolean;
  connected: boolean;
  accountHint: string | null;
}

export interface KaggleHandoffStatus {
  configured: boolean;
  connected: boolean;
  username: string | null;
}

export interface NotebookHandoffStatus {
  googleDrive: GoogleDriveHandoffStatus;
  kaggle: KaggleHandoffStatus;
}

export const KAGGLE_SETTINGS_URL = "https://www.kaggle.com/settings/account";

export const NOTEBOOK_HANDOFF_PROVIDERS: Record<
  NotebookHandoffProvider,
  { label: string; accountLabel: string }
> = {
  colab: { label: NOTEBOOK_PROVIDERS.colab.label, accountLabel: "Google Drive" },
  kaggle: { label: NOTEBOOK_PROVIDERS.kaggle.label, accountLabel: "Kaggle" },
};


function booleanField(record: Record<string, unknown>, key: string): boolean {
  return record[key] === true;
}

function stringField(record: Record<string, unknown>, key: string): string | null {
  const value = record[key];
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

/** Validate/normalize a status payload; returns null for unusable shapes. */
export function normalizeNotebookHandoffStatus(payload: unknown): NotebookHandoffStatus | null {
  if (!isRecord(payload)) return null;
  const google = isRecord(payload.google_drive) ? payload.google_drive : null;
  const kaggle = isRecord(payload.kaggle) ? payload.kaggle : null;
  if (!google || !kaggle) return null;
  return {
    googleDrive: {
      configured: booleanField(google, "configured"),
      connected: booleanField(google, "connected"),
      accountHint: stringField(google, "account_hint"),
    },
    kaggle: {
      configured: booleanField(kaggle, "configured"),
      connected: booleanField(kaggle, "connected"),
      username: stringField(kaggle, "username"),
    },
  };
}

export function providerStatus(
  status: NotebookHandoffStatus,
  provider: NotebookHandoffProvider,
): { configured: boolean; connected: boolean; account: string | null } {
  if (provider === "colab") {
    return {
      configured: status.googleDrive.configured,
      connected: status.googleDrive.connected,
      account: status.googleDrive.accountHint,
    };
  }
  return {
    configured: status.kaggle.configured,
    connected: status.kaggle.connected,
    account: status.kaggle.username,
  };
}

/** What clicking "Open in …" should do given the last known status. */
export type NotebookOpenAction = "open" | "connect" | "not_configured" | "check_status";

export function notebookOpenAction(
  status: NotebookHandoffStatus | null,
  provider: NotebookHandoffProvider,
): NotebookOpenAction {
  if (!status) return "check_status";
  const current = providerStatus(status, provider);
  if (current.connected) return "open";
  if (!current.configured) return "not_configured";
  return "connect";
}

export const NOTEBOOK_HANDOFF_ERROR_CODES = [
  "not_connected",
  "not_configured",
  "provider_auth_expired",
  "provider_unavailable",
  "run_not_completed",
  "missing_reproducibility_metadata",
  "invalid_kaggle_token",
] as const;

export type NotebookHandoffErrorCode = (typeof NOTEBOOK_HANDOFF_ERROR_CODES)[number];

/**
 * Extract an allow-listed handoff error code from an API error body.
 * Accepts the contract shape { detail: { code, message } } and, defensively,
 * { error: { code } }. Anything else returns null so callers fall back to a
 * generic message instead of trusting server-supplied text.
 */
export function notebookHandoffErrorCode(body: unknown): NotebookHandoffErrorCode | null {
  if (!isRecord(body)) return null;
  const candidates = [body.detail, body.error];
  for (const candidate of candidates) {
    if (!isRecord(candidate)) continue;
    const code = candidate.code;
    if (
      typeof code === "string"
      && (NOTEBOOK_HANDOFF_ERROR_CODES as readonly string[]).includes(code)
    ) {
      return code as NotebookHandoffErrorCode;
    }
  }
  return null;
}

export function notebookHandoffErrorMessage(
  code: NotebookHandoffErrorCode | null,
  provider: NotebookHandoffProvider,
): string {
  const label = NOTEBOOK_HANDOFF_PROVIDERS[provider].label;
  const account = NOTEBOOK_HANDOFF_PROVIDERS[provider].accountLabel;
  switch (code) {
    case "not_connected":
      return `${account} is not connected yet. Connect it once below, then opening in ${label} is one click. You can also download the notebook and upload it manually.`;
    case "not_configured":
      return `Direct opening in ${label} is not enabled on this server yet. Download Notebook still works, and you can upload the file to ${label} manually.`;
    case "provider_auth_expired":
      return `Your ${account} connection has expired or was revoked. Reconnect it below to open notebooks directly in ${label} again, or download and upload manually.`;
    case "provider_unavailable":
      return `${label} could not be reached right now. Wait a moment and try again, or download the notebook and upload it manually.`;
    case "run_not_completed":
      return "This run has not finished yet. Wait for it to complete before opening its notebook.";
    case "missing_reproducibility_metadata":
      return "This run does not have complete saved reproducibility metadata, so a faithful notebook cannot be generated for it.";
    case "invalid_kaggle_token":
      return "Kaggle did not accept that username and token. Check both values and try again — the token is the long key shown when you create a new API token.";
    default:
      return `The notebook could not be opened in ${label}. Try again, or download it and upload it manually.`;
  }
}

export function notebookHandoffConnectedMessage(
  provider: NotebookHandoffProvider,
  account: string | null,
): string {
  const accountLabel = NOTEBOOK_HANDOFF_PROVIDERS[provider].accountLabel;
  return account
    ? `${accountLabel} connected as ${account}.`
    : `${accountLabel} connected.`;
}

export function notebookHandoffDisconnectedMessage(provider: NotebookHandoffProvider): string {
  const accountLabel = NOTEBOOK_HANDOFF_PROVIDERS[provider].accountLabel;
  return `${accountLabel} disconnected. Direct opening is off until you connect again; Download Notebook and manual upload still work.`;
}

export function notebookHandoffOpenedMessage(
  provider: NotebookHandoffProvider,
  reused: boolean,
): string {
  const label = NOTEBOOK_HANDOFF_PROVIDERS[provider].label;
  const opening = reused
    ? `Your existing notebook was opened in ${label} in a new tab.`
    : `Your notebook was prepared and opened in ${label} in a new tab.`;
  return `${opening} Your dataset was not transferred automatically — upload or attach it inside ${label} when the loading cell asks.`;
}

/** Guided, non-technical steps for creating a Kaggle API token. */
export const KAGGLE_CONNECT_STEPS: readonly string[] = [
  "Open your Kaggle account settings (the button below opens the right page).",
  "Scroll to the API section and choose “Create New Token”. Kaggle shows your username and a long token key.",
  "Paste your Kaggle username and that token into the two boxes below, then choose Connect Kaggle. You only do this once.",
];

export const KAGGLE_TOKEN_WARNING =
  "A Kaggle API token has broad access to your Kaggle account, not just notebooks. Melyron stores it encrypted, never shows it again, and you can disconnect it here at any time. If you ever suspect it leaked, delete the token in your Kaggle settings.";

export const GOOGLE_CONNECT_EXPLANATION =
  "Connect Google Drive once with the normal Google sign-in — no keys to copy. Melyron only gets access to the notebook files it creates for you, not your whole Drive. After that, Open in Colab works in one click, and you can disconnect at any time.";

export const NOTEBOOK_DATASET_NOTICE =
  "Your dataset is never transferred automatically, even with direct opening. You upload or attach it yourself inside Colab or Kaggle.";

export type NotebookHandoffCallbackResult = "google_connected" | "google_error";

/** Parse the ?notebook_handoff= value the Google OAuth callback returns with. */
export function notebookHandoffCallbackResult(
  search: string,
): NotebookHandoffCallbackResult | null {
  const value = new URLSearchParams(search).get("notebook_handoff");
  return value === "google_connected" || value === "google_error" ? value : null;
}

export function notebookHandoffCallbackMessage(result: NotebookHandoffCallbackResult): string {
  return result === "google_connected"
    ? "Google Drive connected. Choose Open in Colab to open this run's notebook directly."
    : "Google Drive could not be connected. Nothing was linked — try again, or download the notebook and upload it to Colab manually.";
}

/**
 * CR4-20: only navigate to an https URL on an allowlisted provider
 * host for the purpose at hand — a compromised/misconfigured server
 * response must not turn "Open in Colab" into a phishing redirect.
 */
export type NotebookHandoffUrlPurpose = "colab" | "kaggle" | "google-auth";

const HANDOFF_HOSTS: Record<NotebookHandoffUrlPurpose, ReadonlySet<string>> = {
  colab: new Set(["colab.research.google.com", "drive.google.com"]),
  kaggle: new Set(["kaggle.com", "www.kaggle.com"]),
  "google-auth": new Set(["accounts.google.com"]),
};

export function isSafeNotebookHandoffUrl(
  value: unknown,
  purpose?: NotebookHandoffUrlPurpose,
): value is string {
  if (typeof value !== "string" || !value.trim()) return false;
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== "https:" || parsed.username || parsed.password) {
      return false;
    }
    const host = parsed.hostname.toLowerCase();
    if (purpose) return HANDOFF_HOSTS[purpose].has(host);
    return Object.values(HANDOFF_HOSTS).some((hosts) => hosts.has(host));
  } catch {
    return false;
  }
}
