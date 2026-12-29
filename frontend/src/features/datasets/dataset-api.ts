import { apiRequest } from "@/lib/api/client";
import { payloadFingerprint, withIntentKey } from "@/lib/idempotency";
import { assertArray, assertFields } from "@/lib/api/response-validation";

const validateSessionDetails = (value: unknown) =>
  assertFields(value, { id: "string", name: "string", status: "string" });
const validateImportJob = (value: unknown) =>
  assertFields(value, { id: "string", status: "string", modality: "string" });
import type { UploadProgress } from "@/lib/api/upload-transport";
import { uploadTimeoutMs } from "@/features/dashboard/upload-operation";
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
    validateResponse: validateSessionDetails,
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
    validateResponse: (value) => assertFields(value, { columns: "array", sample_rows: "array", archive_members: "array" }),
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
    validateResponse: (value) => assertFields(value, { columns: "array", target_columns: "array", import_supported: "boolean" }),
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
    validateResponse: validateSessionDetails,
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
    validateResponse: validateSessionDetails,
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
    validateResponse: validateSessionDetails,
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
    validateResponse: (value) => assertFields(value, { deleted: "boolean", cleanup_pending: "boolean" }),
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
    validateResponse: validateSessionDetails,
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
    validateResponse: validateSessionDetails,
  });
}

/** Shared tabular+image dataset versions and asynchronous imports. */
export interface DatasetVersionInfo {
  id: string;
  session_id: string;
  version_number: number;
  parent_version_id: string | null;
  modality: string;
  source_type: string;
  fingerprint: string;
  metadata: Record<string, unknown>;
  created_at: string | null;
}

export interface DatasetImportJobInfo {
  id: string;
  modality: string;
  source_kind: string;
  status: string;
  progress_percent: number;
  message: string | null;
  name: string | null;
  session_id: string | null;
  attempt_count: number;
  error_code: string | null;
  error_message: string | null;
  created_at: string | null;
  updated_at: string | null;
  finished_at: string | null;
}

export type AsyncImportModality = "tabular" | "image";
export type AsyncImportSourceKind = "url" | "kaggle" | "uci" | "sample" | "upload";

export interface AsyncImportRequest {
  name: string;
  notes?: string;
  target_column?: string;
  url?: string;
  kaggle_ref?: string;
  reference?: string;
}

export function listDatasetVersions(token: string, sessionId: string, signal?: AbortSignal) {
  return apiRequest<DatasetVersionInfo[]>(
    `/sessions/${encodeURIComponent(sessionId)}/versions`,
    { token, signal, validateResponse: (value) => assertArray(value) },
  );
}

/** CR4-17: full version detail incl. metadata (list omits it). */
export function getDatasetVersion(
  token: string,
  sessionId: string,
  versionId: string,
  signal?: AbortSignal,
) {
  return apiRequest<DatasetVersionInfo>(
    `/sessions/${encodeURIComponent(sessionId)}/versions/${encodeURIComponent(versionId)}`,
    { token, signal, validateResponse: (value) => assertFields(value, { id: "string", version_number: "number", metadata: "object" }) },
  );
}

export function createDatasetVersion(token: string, sessionId: string) {
  return apiRequest<DatasetVersionInfo>(
    `/sessions/${encodeURIComponent(sessionId)}/versions`,
    { method: "POST", token, validateResponse: (value) => assertFields(value, { id: "string", version_number: "number" }) },
  );
}

export function listDatasetImportJobs(token: string, signal?: AbortSignal) {
  return apiRequest<DatasetImportJobInfo[]>("/sessions/import-jobs", {
    token, signal, validateResponse: (value) => assertArray(value),
  });
}

export function getDatasetImportJob(token: string, jobId: string, signal?: AbortSignal) {
  return apiRequest<DatasetImportJobInfo>(
    `/sessions/import-jobs/${encodeURIComponent(jobId)}`,
    { token, signal, validateResponse: validateImportJob },
  );
}

export function createDatasetImportJob(
  token: string,
  values: {
    modality: AsyncImportModality;
    source_kind: Exclude<AsyncImportSourceKind, "upload">;
    request: AsyncImportRequest;
  },
  signal?: AbortSignal,
) {
  return withIntentKey("import-job", payloadFingerprint(values), (key) =>
    apiRequest<DatasetImportJobInfo, typeof values>("/sessions/import-jobs", {
      method: "POST",
      token,
      body: values,
      signal,
      timeoutMs: 60_000,
      headers: { "Idempotency-Key": key },
      validateResponse: validateImportJob,
    }));
}

export function createDatasetImportUploadJob(
  token: string,
  values: {
    modality: AsyncImportModality;
    name: string;
    file: File;
    notes?: string;
    target_column?: string;
  },
  signal?: AbortSignal,
  onUploadProgress?: (progress: UploadProgress) => void,
) {
  const form = new FormData();
  form.append("modality", values.modality);
  form.append("name", values.name);
  form.append("file", values.file);
  if (values.notes) form.append("notes", values.notes);
  if (values.target_column) form.append("target_column", values.target_column);
  const fingerprint = payloadFingerprint({
    modality: values.modality,
    name: values.name,
    notes: values.notes ?? null,
    target_column: values.target_column ?? null,
    fileName: values.file.name,
    fileSize: values.file.size,
    fileLastModified: values.file.lastModified,
  });
  return withIntentKey("import-upload-job", fingerprint, (key) =>
    apiRequest<DatasetImportJobInfo>("/sessions/import-jobs/upload", {
      method: "POST",
      token,
      body: form,
      signal,
      timeoutMs: uploadTimeoutMs(values.file.size),
      onUploadProgress,
      headers: { "Idempotency-Key": key },
      validateResponse: validateImportJob,
    }));
}

export function cancelDatasetImportJob(token: string, jobId: string) {
  return apiRequest<DatasetImportJobInfo>(
    `/sessions/import-jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST", token, validateResponse: validateImportJob },
  );
}

export function retryDatasetImportJob(token: string, jobId: string) {
  return apiRequest<DatasetImportJobInfo>(
    `/sessions/import-jobs/${encodeURIComponent(jobId)}/retry`,
    { method: "POST", token, validateResponse: validateImportJob },
  );
}

export function previewDatasetSessionDeletion(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<SessionDeletePreview> {
  return apiRequest<SessionDeletePreview>(
    `/sessions/${encodeURIComponent(sessionId)}/delete-preview`,
    { token, signal, validateResponse: (value) => assertFields(value, { session: "object", runs: "array", artifacts: "array" }) },
  );
}
