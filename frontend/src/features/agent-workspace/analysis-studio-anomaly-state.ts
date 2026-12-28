import type { ModelCatalogEntry, TargetlessExecutionOptions, TargetlessFeatureSelectionConfig } from "@/types/api";
import { validateTargetlessFeatureSelectionConfig } from "./analysis-studio-targetless-feature-selection-state.ts";

export type AnomalyLabelValueType = "string" | "number" | "boolean";
export interface AnomalyLabelValueDraft {
  type: AnomalyLabelValueType;
  value: string;
}

type AnomalyCatalogEntry = Pick<ModelCatalogEntry, "id" | "task_type" | "parameter_schemas" | "max_estimator_jobs">;

function parseParameterValue(type: string, raw: string): unknown | undefined {
  if (type === "integer" || type === "integer_or_fraction" || type === "integer_fraction_or_auto") {
    if ((type === "integer_fraction_or_auto" || type === "integer_or_fraction") && raw === "auto") return "auto";
    const value = Number(raw);
    if (!Number.isFinite(value)) return undefined;
    if (type === "integer" && !Number.isInteger(value)) return undefined;
    if ((type === "integer_or_fraction" || type === "integer_fraction_or_auto") && value <= 0) return undefined;
    return value;
  }
  if (type === "number" || type === "number_or_auto" || type === "number_or_mode") {
    if ((type === "number_or_auto" && raw === "auto") || (type === "number_or_mode" && (raw === "auto" || raw === "scale"))) return raw;
    const value = Number(raw);
    return Number.isFinite(value) ? value : undefined;
  }
  if (type === "boolean") {
    return raw === "true" ? true : raw === "false" ? false : undefined;
  }
  return raw;
}

function parseAnomalyLabelValue(draft: AnomalyLabelValueDraft): string | number | boolean | undefined {
  if (!draft.value.trim()) return undefined;
  if (draft.type === "string") return draft.value;
  if (draft.type === "boolean") {
    return draft.value === "true" ? true : draft.value === "false" ? false : undefined;
  }
  const number = Number(draft.value);
  return Number.isFinite(number) ? number : undefined;
}

/** Build an explicit anomaly request from authenticated catalog metadata and user choices. */
export function buildAnomalyExecutionOptions(
  model: AnomalyCatalogEntry | null,
  featureColumns: string[],
  evaluationTargetColumn: string,
  anomalyValueDraft: AnomalyLabelValueDraft,
  parameterValues: Record<string, string>,
  featureSelection?: TargetlessFeatureSelectionConfig | null,
): TargetlessExecutionOptions | null {
  if (!model || model.task_type !== "anomaly_detection" || !model.id.startsWith("anomaly_detection.")) return null;
  if (!featureColumns.length || featureColumns.some((name) => !name.trim())
    || new Set(featureColumns).size !== featureColumns.length
    || (evaluationTargetColumn && featureColumns.includes(evaluationTargetColumn))) return null;
  if (Object.keys(parameterValues).some((name) => !model.parameter_schemas.some((item) => item.name === name))) return null;

  const parameters: Record<string, unknown> = {};
  for (const parameter of model.parameter_schemas) {
    const raw = parameterValues[parameter.name] ?? "";
    if (!raw) {
      if (parameter.allow_none) continue;
      return null;
    }
    const value = parseParameterValue(parameter.value_type, raw);
    if (value === undefined) return null;
    if (typeof value === "string" && parameter.allowed_values.length && !parameter.allowed_values.some((allowed) => String(allowed) === raw)) return null;
    const maximum = parameter.name === "n_jobs" && model.max_estimator_jobs != null
      ? Math.min(parameter.maximum ?? model.max_estimator_jobs, model.max_estimator_jobs)
      : parameter.maximum;
    if (typeof value === "number" && ((parameter.minimum !== null && value < parameter.minimum)
      || (maximum !== null && value > maximum))) return null;
    if ((parameter.value_type === "integer" || parameter.value_type === "integer_or_fraction" || parameter.value_type === "integer_fraction_or_auto")
      && typeof value === "number" && parameter.value_type === "integer" && !Number.isInteger(value)) return null;
    parameters[parameter.name] = value;
  }

  const anomalyLabelValue = evaluationTargetColumn ? parseAnomalyLabelValue(anomalyValueDraft) : undefined;
  if (evaluationTargetColumn && anomalyLabelValue === undefined) return null;
  const selection = featureSelection == null
    ? null
    : validateTargetlessFeatureSelectionConfig(featureSelection);
  if (featureSelection != null && !selection) return null;
  return {
    operation_kind: "targetless",
    task_type: "anomaly_detection",
    estimator_id: model.id,
    feature_columns: [...featureColumns],
    ...(evaluationTargetColumn ? { evaluation_target_column: evaluationTargetColumn, evaluation_anomaly_label_value: anomalyLabelValue } : {}),
    estimator_parameters: parameters,
    ...(selection ? { feature_selection: selection } : {}),
  };
}

export function parameterMaximum(parameter: ModelCatalogEntry["parameter_schemas"][number], model: ModelCatalogEntry): number | undefined {
  const schemaMaximum = parameter.maximum ?? undefined;
  if (parameter.name !== "n_jobs" || model.max_estimator_jobs == null) return schemaMaximum;
  return Math.min(schemaMaximum ?? model.max_estimator_jobs, model.max_estimator_jobs);
}
