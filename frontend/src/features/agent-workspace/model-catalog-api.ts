import { apiRequest } from "@/lib/api/client";
import { assertItemsFields } from "@/lib/api/response-validation";
import type { ModelCatalogEntry } from "@/types/api";

export function getModelCatalog(
  token: string,
  signal?: AbortSignal,
): Promise<ModelCatalogEntry[]> {
  return apiRequest<ModelCatalogEntry[]>("/models/catalog", {
    token,
    signal,
    // FRESH-F3: spot-validate each catalog entry's identity fields.
    validateResponse: (value) => assertItemsFields(value, {
      id: "nonempty-string",
      display_name: "string",
      task_type: "nonempty-string",
      family: "string",
      aliases: "array",
      requires_target: "boolean",
    }),
  });
}
