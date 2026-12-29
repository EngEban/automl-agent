/** Image classification API client over the existing authenticated client. */
import { apiDownloadFile, apiRequest } from "@/lib/api/client";
import { payloadFingerprint, withIntentKey } from "@/lib/idempotency";
import { assertArray, assertFields, assertPage, assertRecord } from "@/lib/api/response-validation";

const validateSessionDetails = (value: unknown) =>
  assertFields(value, { id: "string", name: "string", status: "string" });
import type { UploadProgress } from "@/lib/api/upload-transport";
import { uploadTimeoutMs } from "@/features/dashboard/upload-operation";
import type {
  AnalysisRunStatus,
  ImageDatasetMeta,
  ImageModelOption,
  ImagePredictionResponse,
  ImageRunAccepted,
  ImageTrainingConfig,
  ModelRegistryPage,
  RunEventHistoryPage,
  SessionDetails,
} from "@/types/api";

export function uploadImageDataset(
  token: string,
  values: { name: string; file: File; notes?: string },
  signal?: AbortSignal,
  onUploadProgress?: (progress: UploadProgress) => void,
): Promise<SessionDetails> {
  const form = new FormData();
  form.append("name", values.name);
  form.append("file", values.file);
  if (values.notes) form.append("notes", values.notes);
  const fingerprint = payloadFingerprint({
    name: values.name,
    notes: values.notes ?? null,
    fileName: values.file.name,
    fileSize: values.file.size,
    fileLastModified: values.file.lastModified,
  });
  return withIntentKey("image-upload", fingerprint, (key) =>
    apiRequest<SessionDetails>("/sessions/image-upload", {
      method: "POST",
      token,
      body: form,
      signal,
      timeoutMs: uploadTimeoutMs(values.file.size),
      onUploadProgress,
      headers: { "Idempotency-Key": key },
      validateResponse: validateSessionDetails,
    }));
}

export function getImageSummary(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<ImageDatasetMeta> {
  return apiRequest<ImageDatasetMeta>(
    `/sessions/${encodeURIComponent(sessionId)}/image-summary`,
    { token, signal, validateResponse: (value) => assertFields(value, { classes: "array", total_images: "number" }) },
  );
}

/** Preview bytes require auth, so fetch as a blob for an object URL. */
export function downloadImagePreview(
  token: string,
  sessionId: string,
  relativePath: string,
  signal?: AbortSignal,
) {
  const query = new URLSearchParams({ relative_path: relativePath });
  return apiDownloadFile(
    `/sessions/${encodeURIComponent(sessionId)}/image-preview?${query.toString()}`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export function startImageTraining(
  token: string,
  sessionId: string,
  config: ImageTrainingConfig,
  signal?: AbortSignal,
): Promise<ImageRunAccepted> {
  return withIntentKey(
    "image-training",
    payloadFingerprint({ sessionId, config }),
    (key) => apiRequest<ImageRunAccepted, { session_id: string; config: ImageTrainingConfig }>(
      "/runs/image",
      {
        method: "POST",
        token,
        body: { session_id: sessionId, config },
        signal,
        // CR4-11: accepting a training run can queue under load; the
        // 15s default turned slow acceptance into duplicate retries.
        timeoutMs: 60_000,
        headers: { "Idempotency-Key": key },
        validateResponse: (value) => assertFields(value, { run_id: "string", status: "string" }),
      },
    ),
  );
}

export function getRunStatus(
  token: string,
  runId: string,
  signal?: AbortSignal,
): Promise<AnalysisRunStatus> {
  return apiRequest<AnalysisRunStatus>(`/runs/${encodeURIComponent(runId)}`, {
    token,
    signal,
    validateResponse: (value) => assertFields(value, { id: "string", status: "string" }),
  });
}

export function getRunEvents(
  token: string,
  runId: string,
  signal?: AbortSignal,
  cursor?: string | null,
): Promise<RunEventHistoryPage> {
  const query = new URLSearchParams({ limit: "200" });
  if (cursor) query.set("cursor", cursor);
  return apiRequest<RunEventHistoryPage>(
    `/runs/${encodeURIComponent(runId)}/events/history?${query.toString()}`,
    { token, signal, validateResponse: (value) => assertFields(value, { items: "array", has_more: "boolean" }) },
  );
}

export function cancelRun(token: string, runId: string): Promise<unknown> {
  return apiRequest(`/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    token,
  });
}

/** Registered image models (registry list filtered by modality). */
export function listImageRegistryModels(
  token: string,
  signal?: AbortSignal,
  sessionId?: string,
  runId?: string | null,
): Promise<ModelRegistryPage> {
  const params = new URLSearchParams({
    modality: "image",
    task_type: "image_classification",
    page: "1",
    page_size: "50",
  });
  if (sessionId) params.set("session_id", sessionId);
  if (runId) params.set("run_id", runId);
  return apiRequest<ModelRegistryPage>(`/models?${params.toString()}`, {
    token,
    signal,
    validateResponse: (value) => assertPage(value),
  });
}

export function listImagePlaygroundModels(
  token: string,
  sessionId?: string,
  signal?: AbortSignal,
): Promise<ImageModelOption[]> {
  const query = sessionId
    ? `?session_id=${encodeURIComponent(sessionId)}`
    : "";
  return apiRequest<ImageModelOption[]>(`/predict/image/models${query}`, {
    token,
    signal,
    validateResponse: (value) => assertArray(value),
  });
}

export function predictImageSingle(
  token: string,
  modelVersionId: string,
  file: File,
  signal?: AbortSignal,
): Promise<ImagePredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  return apiRequest<ImagePredictionResponse>(
    `/predict/image/${encodeURIComponent(modelVersionId)}/single`,
    { method: "POST", token, body: form, signal, timeoutMs: 120_000, validateResponse: (value) => assertFields(value, { model_version_id: "string", class_names: "array", predictions: "array" }) },
  );
}

export function predictImageBatch(
  token: string,
  modelVersionId: string,
  files: File[],
  signal?: AbortSignal,
): Promise<ImagePredictionResponse> {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  return apiRequest<ImagePredictionResponse>(
    `/predict/image/${encodeURIComponent(modelVersionId)}/batch`,
    { method: "POST", token, body: form, signal, timeoutMs: 300_000, validateResponse: (value) => assertFields(value, { model_version_id: "string", class_names: "array", predictions: "array" }) },
  );
}

export interface ImageArchivePreview {
  total_images: number;
  classes: Array<{ name: string; count: number }>;
  source_splits: Record<string, number>;
  importable: boolean;
  classes_below_minimum: Record<string, number>;
}

export interface ImageProfile {
  quality_score: number;
  sampled_images: number;
  total_images: number;
  issues: Array<{ code: string; severity: string; message: string }>;
  near_duplicate_pairs_sampled: number;
  blurry_sampled: number;
  per_class: Record<string, { sampled: number; brightness_mean: number; sharpness_mean: number }>;
  representation: {
    pca_explained_variance_ratio: number[];
    clustering: { k: number; silhouette: number | null } | null;
    anomaly: { anomaly_rate: number } | null;
  };
}

export interface ImageAutomlCandidate {
  candidate_index: number;
  label: string;
  rationale: string;
  config: ImageTrainingConfig;
}

export interface ImageAutomlRecommendation {
  candidates: ImageAutomlCandidate[];
  budget: { candidates: number; epochs_each: number; image_size: number };
  requires_approval: boolean;
  note: string;
}

export interface ImageBenchmarkCreated {
  benchmark_id: string;
  runs: Array<{ run_id: string; candidate_index: number; label: string; status: string }>;
}

export interface ImageRunComparison {
  benchmark_id: string | null;
  best_run_id: string | null;
  completed: number;
  total: number;
  selection_split?: string | null;
  selection_metric?: string | null;
  selection_note?: string | null;
  runs: Array<{
    run_id: string;
    status: string;
    label: string | null;
    adopted: boolean;
    config: { architecture?: string; learning_rate?: number; epochs?: number };
    metrics: {
      accuracy?: number | null;
      macro_f1?: number | null;
      loss?: number | null;
      evaluated_on?: string | null;
      sample_count?: number | null;
      model_version_id?: string | null;
      selection_split?: string | null;
      selection_macro_f1?: number | null;
      selection_accuracy?: number | null;
      selection_sample_count?: number | null;
    } | null;
  }>;
}

export function importImageFromUrl(token: string, values: { name: string; url: string; notes?: string }) {
  return apiRequest<SessionDetails, typeof values>("/sessions/image-url", {
    method: "POST", token, body: values, timeoutMs: 600_000, validateResponse: validateSessionDetails,
  });
}

export function importImageFromKaggle(token: string, values: { name: string; kaggle_ref: string; notes?: string }) {
  return apiRequest<SessionDetails, typeof values>("/sessions/image-kaggle", {
    method: "POST", token, body: values, timeoutMs: 600_000, validateResponse: validateSessionDetails,
  });
}

export function importImageFromUci(token: string, values: { name: string; reference: string; notes?: string }) {
  return apiRequest<SessionDetails, typeof values>("/sessions/image-uci", {
    method: "POST", token, body: values, timeoutMs: 600_000, validateResponse: validateSessionDetails,
  });
}

export function createImageSample(token: string, values: { name: string; notes?: string }) {
  return apiRequest<SessionDetails, typeof values>("/sessions/image-sample", {
    method: "POST", token, body: values, timeoutMs: 120_000, validateResponse: validateSessionDetails,
  });
}

export function previewImageArchive(token: string, file: File) {
  const form = new FormData();
  form.append("file", file);
  return apiRequest<ImageArchivePreview>("/sessions/image-preview", {
    method: "POST", token, body: form, timeoutMs: 300_000, validateResponse: (value) => assertFields(value, { total_images: "number", classes: "array", importable: "boolean" }),
  });
}

export function getImageProfile(token: string, sessionId: string, signal?: AbortSignal) {
  return apiRequest<ImageProfile>(
    `/sessions/${encodeURIComponent(sessionId)}/image-profile`,
    { token, signal, timeoutMs: 120_000, validateResponse: (value) => assertFields(value, { quality_score: "number", issues: "array", per_class: "object" }) },
  );
}

export function cloneImageDataset(token: string, sessionId: string) {
  return apiRequest<SessionDetails>(
    `/sessions/${encodeURIComponent(sessionId)}/clone`,
    { method: "POST", token, timeoutMs: 300_000, validateResponse: validateSessionDetails },
  );
}

export function exportImageDataset(token: string, sessionId: string) {
  return apiDownloadFile(
    `/sessions/${encodeURIComponent(sessionId)}/image-export`,
    { token, timeoutMs: 300_000 },
  );
}

export function getSessionQuota(token: string, signal?: AbortSignal) {
  return apiRequest<{
    datasets_used: number; datasets_limit: number;
    storage_bytes_used: number; storage_bytes_limit: number;
    image_datasets: number; tabular_datasets: number;
  }>("/sessions/quota", { token, signal, validateResponse: (value) => assertFields(value, { datasets_used: "number", datasets_limit: "number" }) });
}

export function getImageAutomlRecommendation(token: string, sessionId: string) {
  return apiRequest<ImageAutomlRecommendation>(
    `/sessions/${encodeURIComponent(sessionId)}/image-automl/recommendation`,
    { token, timeoutMs: 60_000, validateResponse: (value) => assertFields(value, { candidates: "array", budget: "object" }) },
  );
}

export function createImageBenchmark(
  token: string,
  values: { session_id: string; max_candidates: number; epochs: number; image_size: number; confirm: boolean },
) {
  return apiRequest<ImageBenchmarkCreated, typeof values>("/image-automl/benchmark", {
    method: "POST", token, body: values, timeoutMs: 120_000, validateResponse: (value) => assertFields(value, { benchmark_id: "string", runs: "array" }),
  });
}

export function compareImageRuns(token: string, sessionId: string) {
  return apiRequest<ImageRunComparison>(
    `/image-automl/compare?session_id=${encodeURIComponent(sessionId)}`,
    { token, timeoutMs: 60_000, validateResponse: (value) => assertFields(value, { runs: "array", completed: "number", total: "number" }) },
  );
}

export function adoptImageBenchmarkRun(token: string, benchmarkId: string, runId: string) {
  return apiRequest<ImageRunComparison, { run_id: string }>(
    `/image-automl/benchmark/${encodeURIComponent(benchmarkId)}/adopt`,
    { method: "POST", token, body: { run_id: runId }, timeoutMs: 60_000, validateResponse: (value) => assertFields(value, { runs: "array", completed: "number", total: "number" }) },
  );
}

export interface ImageErrorAnalysis {
  run_id: string; model_version_id: string | null; total_errors: number;
  filtered_total: number;
  examples: Array<{ relative_path: string; true_class: string; predicted_class: string; confidence: number }>;
  per_class: Record<string, { false_positives: number; false_negatives: number; support: number; errors: number }>;
}
export interface ImageGradCamResult {
  model_version_id: string; relative_path: string; predicted_class: string;
  target_class: string; confidence: number; overlay_png_base64: string;
}

export function createAdaptiveImageSearch(token: string, sessionId: string) {
  const values = { session_id: sessionId, max_trials: 4, epochs: 6, image_size: 128, confirm: true };
  return apiRequest<{ search_id: string; runs: Array<{ run_id: string }> }, typeof values>(
    "/image-automl/adaptive-search", { method: "POST", token, body: values, timeoutMs: 120_000, validateResponse: (value) => assertFields(value, { search_id: "string", runs: "array" }) });
}
export function cancelAdaptiveImageSearch(token: string, searchId: string) {
  return apiRequest(`/image-automl/adaptive-search/${encodeURIComponent(searchId)}/cancel`, { method: "POST", token });
}
export function getImageRunErrors(token: string, runId: string) {
  return apiRequest<ImageErrorAnalysis>(`/image-automl/runs/${encodeURIComponent(runId)}/errors?limit=50`, { token, validateResponse: (value) => assertFields(value, { run_id: "string", examples: "array", per_class: "object" }) });
}
export function getImageGradCam(token: string, modelVersionId: string, sessionId: string, relativePath: string) {
  const values = { session_id: sessionId, relative_path: relativePath };
  return apiRequest<ImageGradCamResult, typeof values>(
    `/image-automl/models/${encodeURIComponent(modelVersionId)}/gradcam`,
    { method: "POST", token, body: values, timeoutMs: 120_000, validateResponse: (value) => assertFields(value, { model_version_id: "string", overlay_png_base64: "string" }) });
}
export function resumeImageRun(token: string, runId: string) {
  return apiRequest<{ run_id: string; status: string }>(
    `/image-automl/runs/${encodeURIComponent(runId)}/resume`, { method: "POST", token, validateResponse: (value) => assertFields(value, { run_id: "string", status: "string" }) });
}
export function exportImageModelOnnx(token: string, modelVersionId: string) {
  return apiRequest<{ status: string; sha256: string; max_abs_diff: number }>(
    `/image-automl/models/${encodeURIComponent(modelVersionId)}/onnx`,
    { method: "POST", token, timeoutMs: 300_000, validateResponse: (value) => assertFields(value, { status: "string", sha256: "string" }) });
}
export function downloadImageModelOnnx(token: string, modelVersionId: string) {
  return apiDownloadFile(`/image-automl/models/${encodeURIComponent(modelVersionId)}/onnx/download`,
    { token, timeoutMs: 300_000 });
}

/** Shared tabular+image versions/imports live in the datasets feature. */
export {
  cancelDatasetImportJob,
  createDatasetImportJob,
  createDatasetImportUploadJob,
  createDatasetVersion,
  getDatasetImportJob,
  listDatasetImportJobs,
  listDatasetVersions,
  retryDatasetImportJob,
  type DatasetImportJobInfo,
  type DatasetVersionInfo,
} from "@/features/datasets/dataset-api";

export interface ImageDeploymentReadiness {
  model_version_id: string;
  architecture: string;
  class_names: string[];
  onnx_supported: boolean;
  onnx_exported: boolean;
  onnx_stale_or_unverified: boolean;
  onnx_sha256: string | null;
}

/** CR4-17: ONNX deployment readiness before attempting a download. */
export function getImageModelDeployment(
  token: string,
  modelVersionId: string,
  signal?: AbortSignal,
): Promise<ImageDeploymentReadiness> {
  return apiRequest<ImageDeploymentReadiness>(
    `/image-automl/models/${encodeURIComponent(modelVersionId)}/deployment`,
    { token, signal, validateResponse: (value) => assertRecord(value) },
  );
}

export interface ImageIntegrity {
  checked: number;
  missing: string[];
  mismatched: string[];
  ok?: boolean;
  [key: string]: unknown;
}

export function getImageIntegrity(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<ImageIntegrity> {
  return apiRequest<ImageIntegrity>(
    `/sessions/${encodeURIComponent(sessionId)}/image-integrity`,
    { token, signal, timeoutMs: 300_000, validateResponse: (value) => assertRecord(value) },
  );
}

export interface ImageSample {
  relative_path: string;
  class_name: string;
  source_split: string | null;
  width: number | null;
  height: number | null;
  format: string | null;
  size_bytes: number | null;
}

export function getImageSamples(
  token: string,
  sessionId: string,
  options: { className?: string; limit?: number; offset?: number; signal?: AbortSignal } = {},
): Promise<{ total: number; limit: number; offset: number; items: ImageSample[] }> {
  const query = new URLSearchParams({
    limit: String(options.limit ?? 50),
    offset: String(options.offset ?? 0),
  });
  if (options.className) query.set("class_name", options.className);
  return apiRequest(
    `/sessions/${encodeURIComponent(sessionId)}/image-samples?${query.toString()}`,
    { token, signal: options.signal, validateResponse: (value) => assertRecord(value) },
  );
}
