import type { ModelCatalogEntry } from "@/types/api";

/** Filter the backend catalog while preserving task-specific stable IDs. */
export function availableModelOptions(
  catalog: ModelCatalogEntry[],
  taskType: "classification" | "regression" | "",
): ModelCatalogEntry[] {
  return taskType
    ? catalog.filter((entry) => entry.task_type === taskType)
    : catalog.filter((entry) => entry.task_type === "classification" || entry.task_type === "regression");
}
