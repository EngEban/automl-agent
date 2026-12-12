import type { ModelRegistryDetail } from "../../types/api";
import type { PlaygroundResult } from "./model-playground-state";

export interface ModelCompatibility {
  compatible: boolean;
  reasons: string[];
}

export interface SharedPredictionJob {
  modelId: string;
  record: Record<string, unknown>;
}

export function compareModelCompatibility(models: ModelRegistryDetail[]): ModelCompatibility {
  const reasons: string[] = [];
  if (models.length < 2) {
    return { compatible: false, reasons: ["Select at least two registered model versions."] };
  }

  const taskTypes = models.map((model) => model.task_type);
  if (taskTypes.some((task) => task !== "classification" && task !== "regression")) {
    reasons.push("Every selected version must have a supported classification or regression task.");
  } else if (new Set(taskTypes).size > 1) {
    reasons.push("The selected versions have different task types.");
  }

  const reference = models[0];
  const referenceFeatures = Object.keys(reference.feature_schema ?? {}).sort();
  if (referenceFeatures.length === 0) {
    reasons.push("The model input schema is unavailable.");
  } else {
    const referenceTypes = Object.fromEntries(
      referenceFeatures.map((name) => [name, reference.feature_schema[name]?.trim().toLowerCase() ?? ""]),
    );
    const referenceMetadata = normalizeFeatureMetadata(reference);
    for (const model of models.slice(1)) {
      const features = Object.keys(model.feature_schema ?? {}).sort();
      if (features.length !== referenceFeatures.length || features.some((name, index) => name !== referenceFeatures[index])) {
        reasons.push(`${modelSelectionName(model)} has different input feature names.`);
        continue;
      }
      const typesMatch = features.every(
        (name) => model.feature_schema[name]?.trim().toLowerCase() === referenceTypes[name],
      );
      if (!typesMatch) reasons.push(`${modelSelectionName(model)} has different input feature types.`);
      if (normalizeFeatureMetadata(model) !== referenceMetadata) {
        reasons.push(`${modelSelectionName(model)} has different logical feature metadata.`);
      }
    }
  }

  const targetColumns = models.map((model) => model.target_column?.trim() ?? "");
  if (targetColumns.some((target) => !target)) {
    reasons.push("A target column is missing, so prediction semantics cannot be verified.");
  } else if (new Set(targetColumns).size > 1) {
    reasons.push("The selected versions predict different target columns.");
  }
  if (taskTypes[0] === "regression") {
    const datasets = models.map((model) => model.dataset_name?.trim() ?? "");
    if (datasets.some((dataset) => !dataset)) {
      reasons.push("A dataset name is missing, so regression target semantics cannot be verified.");
    } else if (new Set(datasets).size > 1) {
      reasons.push("The selected regression versions use different registered datasets.");
    }
  }

  return { compatible: reasons.length === 0, reasons: [...new Set(reasons)] };
}

export function createSharedPredictionJobs(
  modelIds: string[],
  record: Record<string, unknown>,
): SharedPredictionJob[] {
  return modelIds.map((modelId) => ({ modelId, record }));
}

export async function runIndependentPredictions<T>(
  jobs: SharedPredictionJob[],
  predict: (modelId: string, record: Record<string, unknown>) => Promise<T>,
  onSettled: (modelId: string, result: PromiseSettledResult<T>) => void,
): Promise<void> {
  await Promise.all(jobs.map(async ({ modelId, record }) => {
    try {
      const value = await predict(modelId, record);
      onSettled(modelId, { status: "fulfilled", value });
    } catch (reason) {
      onSettled(modelId, { status: "rejected", reason });
    }
  }));
}

export function isCurrentComparisonRequest(
  requestGeneration: number,
  currentGeneration: number,
  requestModelIds: string[],
  selectedModelIds: string[],
): boolean {
  return requestGeneration === currentGeneration
    && requestModelIds.length === selectedModelIds.length
    && requestModelIds.every((id, index) => id === selectedModelIds[index]);
}

export function hasCompatibleClassProbabilityLabels(
  results: Array<PlaygroundResult | undefined>,
): boolean {
  if (results.length < 2 || results.some(
    (result) => result?.kind !== "classification" || !result.classProbabilities?.length,
  )) return false;

  const baseline = results[0];
  if (baseline?.kind !== "classification" || !baseline.classProbabilities) return false;
  const baselineLabels = baseline.classProbabilities.map((item) => item.identity).sort();
  return results.slice(1).every((result) => {
    if (result?.kind !== "classification" || !result.classProbabilities) return false;
    const labels = result.classProbabilities.map((item) => item.identity).sort();
    return labels.length === baselineLabels.length
      && labels.every((label, index) => label === baselineLabels[index]);
  });
}

export function modelSelectionName(model: Pick<ModelRegistryDetail, "model_name" | "version">): string {
  return `${model.model_name ?? "Model name unavailable"} · v${model.version}`;
}

function normalizeFeatureMetadata(model: ModelRegistryDetail): string {
  return Object.entries(model.feature_metadata ?? {})
    .map(([name, metadata]) => [name, metadata.logical_type] as const)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([name, logicalType]) => `${name}\u0000${logicalType}`)
    .join("\u0001");
}
