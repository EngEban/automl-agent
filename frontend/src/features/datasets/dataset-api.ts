import { apiRequest } from "@/lib/api/client";
import type { SessionDeletePreview, SessionDeleteResult, SessionDetails } from "@/types/api";

export interface SessionImportFields {
  name: string;
  target_column?: string;
}

export interface URLImportOptions {
  delimiter?: "auto" | "," | "\t" | ";" | "|";
  has_header?: boolean;
  archive_member?: string;
  expected_sha256?: string;
}

export interface SessionURLPreview {
  archive_members: string[];
  requires_archive_member: boolean;
  row_count: number | null;
  columns: string[];
  sample_rows: Record<string, unknown>[];
  source_sha256: string;
  preview_id: string | null;
}

export interface UCIImportColumn {
  name: string;
  role: "Feature" | "Target";
  data_type: string;
  description: string | null;
  units: string | null;
  missing_count: number;
}

export interface UCIImportPreview {
  import_supported: boolean;
  fallback_required: boolean;
  message: string | null;
  preview_id: string | null;
  uci_id: number | null;
  name: string | null;
  description: string | null;
  row_count: number | null;
  column_count: number | null;
  columns: UCIImportColumn[];
  target_columns: string[];
  suggested_target: string | null;
  id_columns: string[];
  missing_total: number;
  missing_per_column: Record<string, number>;
  sample_rows: Record<string, unknown>[];
  metadata: Record<string, unknown>;
  variables: Record<string, unknown>[];
}

export function createSessionFromUrl(
  token: string,
  values: SessionImportFields & { url: string; preview_id?: string } & URLImportOptions,
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails, typeof values>("/sessions", {
    method: "POST",
    token,
    body: values,
    signal,
    timeoutMs: 300_000,
  });
}

export function previewSessionFromUrl(
  token: string,
  values: URLImportOptions & { url: string },
  signal?: AbortSignal,
): Promise<SessionURLPreview> {
  return apiRequest<SessionURLPreview, typeof values>("/sessions/url-preview", {
    method: "POST",
    token,
    body: values,
    signal,
    timeoutMs: 300_000,
  });
}

export function previewUCIImport(
  token: string,
  values: { reference: string },
  signal?: AbortSignal,
): Promise<UCIImportPreview> {
  return apiRequest<UCIImportPreview, typeof values>("/sessions/uci-preview", {
    method: "POST",
    token,
    body: values,
    signal,
    timeoutMs: 90_000,
  });
}

export function createSessionFromUCI(
  token: string,
  values: { name: string; preview_id: string; target_column?: string },
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails, typeof values>("/sessions/uci-import", {
    method: "POST",
    token,
    body: values,
    signal,
    timeoutMs: 30_000,
  });
}

export function createSessionFromKaggle(
  token: string,
  values: SessionImportFields & { kaggle_ref: string },
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails, typeof values>("/sessions/kaggle", {
    method: "POST",
    token,
    body: values,
    signal,
    timeoutMs: 300_000,
  });
}

export function renameDatasetSession(
  token: string,
  sessionId: string,
  name: string,
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails, { name: string }>(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    token,
    body: { name },
    signal,
  });
}

export function deleteDatasetSession(
  token: string,
  sessionId: string,
  confirmation: { confirmation_phrase: string; dependency_fingerprint: string },
  signal?: AbortSignal,
): Promise<SessionDeleteResult> {
  return apiRequest<SessionDeleteResult, typeof confirmation>(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
    token,
    body: confirmation,
    signal,
  });
}

export function archiveDatasetSession(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails>(`/sessions/${encodeURIComponent(sessionId)}/archive`, {
    method: "POST",
    token,
    signal,
  });
}

export function restoreDatasetSession(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionDetails> {
  return apiRequest<SessionDetails>(`/sessions/${encodeURIComponent(sessionId)}/restore`, {
    method: "POST",
    token,
    signal,
  });
}

export function previewDatasetSessionDeletion(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionDeletePreview> {
  return apiRequest<SessionDeletePreview>(
    `/sessions/${encodeURIComponent(sessionId)}/delete-preview`,
    { token, signal },
  );
}
