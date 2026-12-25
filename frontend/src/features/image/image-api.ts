/** Image classification API client over the existing authenticated client. */
import { apiDownloadFile, apiRequest } from "@/lib/api/client";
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
): Promise<SessionDetails> {
  const form = new FormData();
  form.append("name", values.name);
  form.append("file", values.file);
  if (values.notes) form.append("notes", values.notes);
  return apiRequest<SessionDetails>("/sessions/image-upload", {
    method: "POST",
    token,
    body: form,
    signal,
    timeoutMs: 600_000,
    headers: { "Idempotency-Key": crypto.randomUUID() },
  });
}

export function getImageSummary(
  token: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<ImageDatasetMeta> {
  return apiRequest<ImageDatasetMeta>(
    `/sessions/${encodeURIComponent(sessionId)}/image-summary`,
    { token, signal },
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
  return apiRequest<ImageRunAccepted, { session_id: string; config: ImageTrainingConfig }>(
    "/runs/image",
    {
      method: "POST",
      token,
      body: { session_id: sessionId, config },
      signal,
      headers: { "Idempotency-Key": crypto.randomUUID() },
    },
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
  });
}

export function getRunEvents(
  token: string,
  runId: string,
  signal?: AbortSignal,
): Promise<RunEventHistoryPage> {
  return apiRequest<RunEventHistoryPage>(
    `/runs/${encodeURIComponent(runId)}/events/history?limit=200`,
    { token, signal },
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
): Promise<ModelRegistryPage> {
  return apiRequest<ModelRegistryPage>(
    "/models?modality=image&task_type=image_classification&page=1&page_size=50",
    { token, signal },
  );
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
    { method: "POST", token, body: form, signal, timeoutMs: 120_000 },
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
    { method: "POST", token, body: form, signal, timeoutMs: 300_000 },
  );
}
