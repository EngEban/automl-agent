import { apiDownloadFile, apiRequest } from "@/lib/api/client";
import type { ModelRegistryDetail, ModelRegistryItem, ModelRegistryPage } from "@/types/api";
import { buildModelRegistryQuery, type ModelRegistryQuery } from "@/features/models/model-registry-state";
import { assertFields, assertPage } from "@/lib/api/response-validation";

export function listModelRegistry(
  token: string,
  query: ModelRegistryQuery,
  signal?: AbortSignal,
): Promise<ModelRegistryPage> {
  return apiRequest<ModelRegistryPage>(`/models?${buildModelRegistryQuery(query)}`, {
    token, signal, validateResponse: (value) => assertPage(value),
  });
}

export function getModelRegistryDetail(
  token: string,
  modelVersionId: string,
  signal?: AbortSignal,
): Promise<ModelRegistryDetail> {
  return apiRequest<ModelRegistryDetail>(`/models/${encodeURIComponent(modelVersionId)}`, {
    token, signal,
    validateResponse: (value) => assertFields(value, { id: "string", version: "number" }),
  });
}

export function downloadModelRegistryArtifact(
  token: string,
  modelVersionId: string,
  signal?: AbortSignal,
) {
  return apiDownloadFile(
    `/models/${encodeURIComponent(modelVersionId)}/download`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export function promoteModelVersion(
  token: string,
  modelVersionId: string,
): Promise<ModelRegistryItem> {
  return apiRequest<ModelRegistryItem>(
    `/models/${encodeURIComponent(modelVersionId)}/promote`,
    { token, method: "POST", validateResponse: (value) => assertFields(value, { id: "string", version: "number" }) },
  );
}

export function archiveModelVersion(
  token: string,
  modelVersionId: string,
): Promise<ModelRegistryItem> {
  return apiRequest<ModelRegistryItem>(
    `/models/${encodeURIComponent(modelVersionId)}/archive`,
    { token, method: "POST", validateResponse: (value) => assertFields(value, { id: "string", version: "number" }) },
  );
}

export function restoreModelVersion(
  token: string,
  modelVersionId: string,
): Promise<ModelRegistryItem> {
  return apiRequest<ModelRegistryItem>(
    `/models/${encodeURIComponent(modelVersionId)}/restore`,
    { token, method: "POST", validateResponse: (value) => assertFields(value, { id: "string", version: "number" }) },
  );
}
