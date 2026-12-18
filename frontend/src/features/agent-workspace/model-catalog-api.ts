import { apiRequest } from "@/lib/api/client";
import type { ModelCatalogEntry } from "@/types/api";

export function getModelCatalog(
  token: string,
  signal?: AbortSignal,
): Promise<ModelCatalogEntry[]> {
  return apiRequest<ModelCatalogEntry[]>("/models/catalog", { token, signal });
}
