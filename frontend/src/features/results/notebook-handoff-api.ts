import { apiRequest } from "@/lib/api/client";
import {
  normalizeNotebookHandoffStatus,
  type NotebookHandoffProvider,
  type NotebookHandoffStatus,
} from "@/features/results/notebook-handoff-state";

export interface NotebookHandoffOpenResult {
  url: string;
  provider: string;
  reused: boolean;
}

export async function getNotebookHandoffStatus(
  token: string,
  signal?: AbortSignal,
): Promise<NotebookHandoffStatus> {
  const payload = await apiRequest<unknown>("/notebook-handoff/status", { token, signal });
  const status = normalizeNotebookHandoffStatus(payload);
  if (!status) {
    throw new Error("Notebook handoff status response was not recognized.");
  }
  return status;
}

export function connectGoogleDrive(
  token: string,
  returnTo?: string,
  signal?: AbortSignal,
): Promise<{ authorization_url: string }> {
  return apiRequest<{ authorization_url: string }, { return_to: string | null }>(
    "/notebook-handoff/google/connect",
    {
      method: "POST",
      token,
      signal,
      timeoutMs: 30_000,
      body: { return_to: returnTo ?? null },
    },
  );
}

export interface NotebookDisconnectResult {
  disconnected: boolean;
  revoked: boolean;
  revocation_unconfirmed: boolean;
  note: string | null;
}

export function disconnectGoogleDrive(
  token: string,
  signal?: AbortSignal,
): Promise<NotebookDisconnectResult> {
  return apiRequest<NotebookDisconnectResult>("/notebook-handoff/google", {
    method: "DELETE",
    token,
    signal,
    timeoutMs: 30_000,
  });
}

export function connectKaggle(
  token: string,
  username: string,
  kaggleToken: string,
  signal?: AbortSignal,
): Promise<{ configured: boolean; connected: boolean; username: string }> {
  return apiRequest<
    { configured: boolean; connected: boolean; username: string },
    { username: string; token: string }
  >(
    "/notebook-handoff/kaggle",
    {
      method: "POST",
      token,
      signal,
      timeoutMs: 30_000,
      body: { username, token: kaggleToken },
    },
  );
}

export function disconnectKaggle(
  token: string,
  signal?: AbortSignal,
): Promise<NotebookDisconnectResult> {
  return apiRequest<NotebookDisconnectResult>("/notebook-handoff/kaggle", {
    method: "DELETE",
    token,
    signal,
    timeoutMs: 30_000,
  });
}

export function openNotebookInProvider(
  token: string,
  sessionId: string,
  runId: string,
  provider: NotebookHandoffProvider,
  signal?: AbortSignal,
): Promise<NotebookHandoffOpenResult> {
  return apiRequest<NotebookHandoffOpenResult>(
    `/notebook-handoff/sessions/${encodeURIComponent(sessionId)}/runs/${encodeURIComponent(runId)}/open/${provider}`,
    {
      method: "POST",
      token,
      signal,
      // Preparing/uploading the notebook can take longer than a normal call.
      timeoutMs: 120_000,
    },
  );
}
