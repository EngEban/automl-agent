import type { ModelRegistryDetail, ModelRegistryItem, PredictResponse } from "@/types/api";

export type FeatureInputKind = "number" | "boolean" | "text" | "date_text" | "unsupported";
export interface FeatureInputField { name: string; dtype: string; kind: FeatureInputKind; hint: string }
export type FeatureMetadata = { logical_type: "date_like" };
export type PlaygroundValidation =
  | { ok: true; record: Record<string, unknown>; errors: Record<string, never> }
  | { ok: false; errors: Record<string, string>; reason?: string };
export type PlaygroundResult =
  | {
      kind: "classification";
      label: string;
      classProbabilities: Array<{ label: string; identity: string; probability: number; predicted: boolean }> | null;
    }
  | { kind: "regression"; value: number }
  | { kind: "invalid"; message: string };

export function supportsNewRowPrediction(
  model: Pick<ModelRegistryItem, "task_type" | "new_row_inference" | "dependency_compatibility">,
): boolean {
  return (
    (model.task_type === "classification" || model.task_type === "regression")
    && model.new_row_inference !== false
    && model.dependency_compatibility !== "incompatible"
  );
}

export class PredictionSubmissionGate {
  private active = false;

  isActive(): boolean {
    return this.active;
  }

  tryStart(): boolean {
    if (this.active) return false;
    this.active = true;
    return true;
  }

  release(): void {
    this.active = false;
  }
}

export function featureInputKind(dtype: string, metadata?: FeatureMetadata): FeatureInputKind {
  const type = dtype.trim().toLowerCase();
  if (type === "bool" || type === "boolean") return "boolean";
  if (/^(?:u?int(?:8|16|32|64|128)?|float(?:16|32|64|128)?|uint|int|float|double|decimal|number|long|short)$/.test(type)) return "number";
  if (metadata?.logical_type === "date_like" || type.startsWith("datetime64[")) return "date_text";
  if (["object", "category", "string", "str"].includes(type) || type.startsWith("string[") || type.startsWith("datetime64[")) return "text";
  return "unsupported";
}

export function getFeatureInputFields(
  schema: Record<string, string>,
  metadata: Record<string, FeatureMetadata> | undefined = {},
) {
  const entries = Object.entries(schema);
  if (entries.length === 0) return { fields: [], supported: false, reason: "This model version has no usable feature schema recorded." };
  if (entries.length > 200) return { fields: [], supported: false, reason: "This model has more than 200 input features, which this single-record form cannot safely display." };
  const fields: FeatureInputField[] = entries.map(([name, rawType]) => {
    const dtype = typeof rawType === "string" ? rawType : "unknown";
    const kind = typeof rawType === "string" ? featureInputKind(dtype, metadata?.[name]) : "unsupported";
    return {
      name, dtype, kind,
      hint: kind === "number" ? "Enter a finite number or leave blank to pass a missing value to fitted preprocessing."
        : kind === "boolean" ? "Choose true, false, or blank for a missing value; no default is selected."
          : kind === "date_text" ? "Enter a valid date or timestamp, preferably in ISO 8601 format. Leave blank to pass a missing value to fitted preprocessing."
          : kind === "text" ? "Enter a value or leave blank for fitted preprocessing; categories are not enumerated in the stored schema."
            : "This stored feature type is not supported by the playground form.",
    };
  });
  const unsupported = fields.find((field) => field.kind === "unsupported");
  return {
    fields,
    supported: unsupported === undefined,
    reason: unsupported ? `The stored type for “${unsupported.name}” (${unsupported.dtype}) is not supported by the input form.` : "",
  };
}

export function emptyPlaygroundValues(schema: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.keys(schema).map((name) => [name, ""]));
}

export function validatePlaygroundInput(
  schema: Record<string, string>,
  values: Record<string, string>,
  metadata: Record<string, FeatureMetadata> | undefined = {},
): PlaygroundValidation {
  const form = getFeatureInputFields(schema, metadata);
  if (!form.supported) return { ok: false, errors: {}, reason: form.reason };
  const expectedNames = new Set(form.fields.map((field) => field.name));
  if (Object.keys(values).some((name) => !expectedNames.has(name))) {
    return { ok: false, errors: {}, reason: "The form contains fields outside the selected model schema." };
  }
  const errors: Record<string, string> = {};
  const record: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const field of form.fields) {
    const raw = values[field.name] ?? "";
    if (field.kind === "number") {
      if (!raw.trim()) { record[field.name] = null; continue; }
      const normalized = raw.trim();
      if (!/^[+-]?(?:(?:\d+\.?\d*)|(?:\.\d+))(?:[eE][+-]?\d+)?$/.test(normalized)) {
        errors[field.name] = "Enter a finite number."; continue;
      }
      const value = Number(normalized);
      if (!Number.isFinite(value)) { errors[field.name] = "Enter a finite number."; continue; }
      if (value === 0 && /[1-9]/.test(normalized)) { errors[field.name] = "This number is too small to represent safely."; continue; }
      if (/^(?:u?int|uint|int|long|short)/i.test(field.dtype) && !Number.isSafeInteger(value)) {
        errors[field.name] = "Enter a whole number for this feature."; continue;
      }
      record[field.name] = value;
    } else if (field.kind === "boolean") {
      if (!raw) { record[field.name] = null; continue; }
      if (raw !== "true" && raw !== "false") { errors[field.name] = "Choose true or false."; continue; }
      record[field.name] = raw === "true";
    } else if (field.kind === "text" || field.kind === "date_text") {
      if (raw.length > 4096) { errors[field.name] = "Text features must be 4096 characters or fewer."; continue; }
      record[field.name] = raw.trim() ? raw.trim() : null;
    }
  }
  return Object.keys(errors).length ? { ok: false, errors } : { ok: true, record, errors: {} };
}

export function formatPlaygroundResult(
  model: Pick<ModelRegistryDetail, "task_type" | "probability_available">,
  response: PredictResponse,
): PlaygroundResult {
  const prediction = response.predictions?.[0];
  if (prediction === undefined) return { kind: "invalid", message: "The model returned no prediction." };
  if (model.task_type === "regression") {
    return typeof prediction === "number" && Number.isFinite(prediction)
      ? { kind: "regression", value: prediction }
      : { kind: "invalid", message: "The model did not return a valid numeric regression result." };
  }
  if (model.task_type === "classification") {
    const labels = response.class_labels;
    const probabilities = response.probabilities?.[0];
    let classProbabilities: Array<{
      label: string;
      identity: string;
      probability: number;
      predicted: boolean;
    }> | null = null;
    if (
      model.probability_available === true
      && Array.isArray(labels)
      && Array.isArray(probabilities)
      && labels.length > 0
      && labels.length === probabilities.length
    ) {
      const displayLabels = labels.map(String);
      const total = probabilities.reduce((sum, probability) => sum + probability, 0);
      const predictedMatches = labels.filter(
        (classLabel) => Object.is(classLabel, prediction) || classLabel === prediction,
      ).length;
      const probabilitiesAreValid = probabilities.every(
        (probability) => Number.isFinite(probability) && probability >= 0 && probability <= 1,
      ) && Number.isFinite(total) && Math.abs(total - 1) <= 1e-3;
      if (
        probabilitiesAreValid
        && predictedMatches === 1
        && new Set(displayLabels).size === displayLabels.length
      ) {
        classProbabilities = labels.map((classLabel, index) => ({
          label: displayLabels[index],
          identity: classLabelIdentity(classLabel),
          probability: probabilities[index],
          predicted: Object.is(classLabel, prediction) || classLabel === prediction,
        }));
      }
    }
    return { kind: "classification", label: String(prediction), classProbabilities };
  }
  return { kind: "invalid", message: "The model task type is not supported by this playground." };
}

function classLabelIdentity(value: string | number | boolean): string {
  return `${typeof value}:${Object.is(value, -0) ? "-0" : String(value)}`;
}

export function formatRegressionPrediction(value: number): string {
  return Object.is(value, -0) ? "-0" : value.toString();
}

export function isCurrentPlaygroundRequest(active: boolean, requestGeneration: number, currentGeneration: number, requestModelId: string, selectedModelId: string): boolean {
  return active && requestGeneration === currentGeneration && requestModelId === selectedModelId;
}

export function playgroundFailureMessage(error: unknown): string {
  const failure = typeof error === "object" && error !== null
    ? error as { name?: unknown; status?: unknown; message?: unknown }
    : {};
  if (failure.name === "ApiCancelledError") return "";
  if (failure.name === "ApiTimeoutError") return "Prediction took too long. Check your connection and try again.";
  if (failure.name === "ApiNetworkError" && typeof failure.message === "string") return failure.message;
  if (failure.name === "ApiError" && failure.status === 404) return "This model version is no longer available to your account.";
  if (failure.name === "ApiError" && failure.status === 409) return "The selected model artifact is unavailable or could not be loaded.";
  if (failure.name === "ApiError" && failure.status === 422) return "The input does not match the selected model’s schema. Review the feature values and try again.";
  if (failure.name === "ApiError" && typeof failure.status === "number" && failure.status >= 500) return "Prediction failed. The service could not complete this request.";
  return "Prediction failed. Review the input and try again.";
}

export function modelSelectionLabel(model: ModelRegistryItem): string {
  return `${model.model_name ?? "Model name unavailable"} · v${model.version} · ${model.task_type ?? "task type unavailable"}`;
}
