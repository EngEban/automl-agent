import type { RunHistoryItem, SessionArtifact } from "@/types/api";

export type DimensionalityReductionInput =
  | { ok: true; records: Array<Record<string, unknown>> }
  | { ok: false; error: string };

export function isVerifiedDimensionalityReductionModel(artifact: SessionArtifact): boolean {
  return artifact.artifact_kind === "fitted_model"
    && artifact.task_type === "dimensionality_reduction"
    && artifact.manifest_schema_version === 3
    && artifact.dependency_compatibility === "verified"
    && (artifact.new_row_operations ?? []).includes("transform");
}

export function dimensionalityReductionRegistryEntry(run: RunHistoryItem, artifacts: SessionArtifact[]) {
  const model = artifacts.find((item) => item.id === run.dimensionality_reduction_summary?.model_artifact_id
    && item.run_id === run.id && item.session_id === run.session_id
    && item.task_type === "dimensionality_reduction" && item.artifact_kind === "fitted_model");
  const compatible = Boolean(model && isVerifiedDimensionalityReductionModel(model) && model.capabilities?.transform);
  const inverse = compatible && model?.capabilities?.inverse_transform === true && model.inverse_transform_available === true;
  return { model, compatible, inverse };
}

export function parseDimensionalityReductionInput(
  text: string,
  featureNames: string[],
  mode: "transform" | "inverse_transform",
): DimensionalityReductionInput {
  if (text.length > 500_000) return { ok: false, error: "Input exceeds the 500 KB Playground limit." };
  if (!featureNames.length || new Set(featureNames).size !== featureNames.length) {
    return { ok: false, error: "The selected artifact has no valid ordered feature schema." };
  }
  let parsed: unknown;
  try { parsed = JSON.parse(text); } catch { return { ok: false, error: "Enter a valid JSON array of records." }; }
  if (!Array.isArray(parsed) || parsed.length < 1 || parsed.length > 1000) {
    return { ok: false, error: "Provide between 1 and 1,000 records." };
  }
  const expected = new Set(featureNames);
  const records: Array<Record<string, unknown>> = [];
  for (const [rowIndex, candidate] of parsed.entries()) {
    if (typeof candidate !== "object" || candidate === null || Array.isArray(candidate)) {
      return { ok: false, error: `Record ${rowIndex + 1} must be a JSON object.` };
    }
    const record = candidate as Record<string, unknown>;
    const missing = featureNames.filter((name) => !Object.hasOwn(record, name));
    const extra = Object.keys(record).filter((name) => !expected.has(name));
    if (missing.length || extra.length) {
      return { ok: false, error: `Record ${rowIndex + 1} must match the fitted schema. Missing: ${missing.slice(0, 10).join(", ") || "none"}; unexpected: ${extra.slice(0, 10).join(", ") || "none"}.` };
    }
    const normalized: Record<string, unknown> = {};
    for (const name of featureNames) {
      const value = record[name];
      if (mode === "inverse_transform") {
        if (typeof value !== "number" || !Number.isFinite(value)) {
          return { ok: false, error: `Record ${rowIndex + 1}, component “${name}” must be a finite number.` };
        }
      } else if (value !== null && typeof value !== "boolean" && typeof value !== "string" && !(typeof value === "number" && Number.isFinite(value))) {
        return { ok: false, error: `Record ${rowIndex + 1}, feature “${name}” must be a finite number, text, boolean, or null.` };
      }
      normalized[name] = value;
    }
    records.push(normalized);
  }
  return { ok: true, records };
}
