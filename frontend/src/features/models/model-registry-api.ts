import { apiRequest } from "@/lib/api/client";
import type { ModelRegistryDetail, ModelRegistryPage } from "@/types/api";
import { buildModelRegistryQuery, type ModelRegistryQuery } from "@/features/models/model-registry-state";

export function listModelRegistry(
  token: string,
  query: ModelRegistryQuery,
  signal?: AbortSignal,
): Promise<ModelRegistryPage> {
  return apiRequest<ModelRegistryPage>(`/models?${buildModelRegistryQuery(query)}`, { token, signal });
}

export function getModelRegistryDetail(
  token: string,
  modelVersionId: string,
  signal?: AbortSignal,
): Promise<ModelRegistryDetail> {
  return apiRequest<ModelRegistryDetail>(`/models/${encodeURIComponent(modelVersionId)}`, { token, signal });
}
