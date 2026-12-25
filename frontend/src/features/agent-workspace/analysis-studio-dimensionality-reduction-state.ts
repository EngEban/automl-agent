import type { ModelCatalogEntry, TargetlessExecutionOptions, TargetlessFeatureSelectionConfig } from "@/types/api";
import { validateTargetlessFeatureSelectionConfig } from "./analysis-studio-targetless-feature-selection-state.ts";

type DimensionalityReductionCatalogEntry = Pick<
  ModelCatalogEntry,
  "id" | "task_type" | "parameter_schemas"
>;

/** Build a DR request only from an explicit catalog entry and valid feature choices. */
export function buildDimensionalityReductionExecutionOptions(
  model: DimensionalityReductionCatalogEntry | null,
  featureColumns: string[],
  parameterValues: Record<string, string>,
  nonnegativeTransform: "" | "minmax" = "",
  featureSelection?: TargetlessFeatureSelectionConfig | null,
): TargetlessExecutionOptions | null {
  if (!model || model.task_type !== "dimensionality_reduction"
    || !model.id.startsWith("dimensionality_reduction.")) return null;
  if (!featureColumns.length || featureColumns.some((name) => !name.trim())
    || new Set(featureColumns).size !== featureColumns.length) return null;
  if (Object.keys(parameterValues).some((name) => !model.parameter_schemas.some((item) => item.name === name))) return null;

  const parameters: Record<string, unknown> = {};
  for (const parameter of model.parameter_schemas) {
    const raw = parameterValues[parameter.name] ?? "";
    if (raw === "") {
      if (parameter.allow_none) continue;
      return null;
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
    } else if (parameter.allowed_values.length
      && !parameter.allowed_values.some((allowed) => String(allowed) === raw)) {
      return null;
    }
    parameters[parameter.name] = value;
  }

  if (model.id === "dimensionality_reduction.incremental_pca") {
    const components = parameters.n_components;
    const batchSize = parameters.batch_size;
    if (typeof components === "number" && typeof batchSize === "number" && batchSize < components) return null;
  }
  if (model.id === "dimensionality_reduction.nmf"
    && parameters.solver === "cd" && parameters.beta_loss !== "frobenius") return null;
  if (model.id === "dimensionality_reduction.nmf" && nonnegativeTransform !== "minmax") return null;
  if (model.id !== "dimensionality_reduction.nmf" && nonnegativeTransform !== "") return null;

  const selection = featureSelection == null
    ? null
    : validateTargetlessFeatureSelectionConfig(featureSelection);
  if (featureSelection != null && !selection) return null;
  return {
    operation_kind: "targetless",
    task_type: "dimensionality_reduction",
    estimator_id: model.id,
    feature_columns: [...featureColumns],
    estimator_parameters: parameters,
    ...(selection ? { feature_selection: selection } : {}),
    ...(model.id === "dimensionality_reduction.nmf"
      ? { preprocessing: { nonnegative_transform: "minmax" as const } }
      : {}),
  };
}
