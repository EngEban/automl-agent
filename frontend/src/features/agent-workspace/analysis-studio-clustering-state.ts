import type { ModelCatalogEntry, TargetlessExecutionOptions, TargetlessFeatureSelectionConfig } from "@/types/api";
import { validateTargetlessFeatureSelectionConfig } from "./analysis-studio-targetless-feature-selection-state.ts";

type ClusteringCatalogEntry = Pick<ModelCatalogEntry, "id" | "task_type" | "parameter_schemas">;

/** Build the explicit targetless payload from the selected catalog definition. */
export function buildClusteringExecutionOptions(
  model: ClusteringCatalogEntry | null,
  featureColumns: string[],
  evaluationTargetColumn: string,
  parameterValues: Record<string, string>,
  featureSelection?: TargetlessFeatureSelectionConfig | null,
): TargetlessExecutionOptions | null {
  if (!model || model.task_type !== "clustering" || !model.id.startsWith("clustering.")) return null;
  if (!featureColumns.length || featureColumns.some((name) => !name.trim())
    || new Set(featureColumns).size !== featureColumns.length
    || (evaluationTargetColumn && featureColumns.includes(evaluationTargetColumn))) return null;
  if (Object.keys(parameterValues).some((name) => !model.parameter_schemas.some((item) => item.name === name))) return null;

  const parameters: Record<string, unknown> = {};
  for (const parameter of model.parameter_schemas) {
    const raw = parameterValues[parameter.name] ?? "";
    if (!raw) {
      if (!parameter.allow_none) return null;
      continue;
    }
    let value: unknown = raw;
    if (parameter.value_type === "integer" || parameter.value_type === "number") {
      const parsed = Number(raw);
      if (!Number.isFinite(parsed)
        || (parameter.value_type === "integer" && !Number.isInteger(parsed))
        || (parameter.minimum !== null && parsed < parameter.minimum)
        || (parameter.maximum !== null && parsed > parameter.maximum)) return null;
      value = parsed;
    } else if (parameter.value_type === "boolean") {
      if (raw !== "true" && raw !== "false") return null;
      value = raw === "true";
    }
    if (parameter.allowed_values.length && !parameter.allowed_values.some((allowed) => String(allowed) === raw)) return null;
    parameters[parameter.name] = value;
  }

  const selection = featureSelection == null
    ? null
    : validateTargetlessFeatureSelectionConfig(featureSelection);
  if (featureSelection != null && !selection) return null;
  return {
    operation_kind: "targetless",
    task_type: "clustering",
    estimator_id: model.id,
    feature_columns: [...featureColumns],
    ...(evaluationTargetColumn ? { evaluation_target_column: evaluationTargetColumn } : {}),
    estimator_parameters: parameters,
    ...(selection ? { feature_selection: selection } : {}),
  };
}
