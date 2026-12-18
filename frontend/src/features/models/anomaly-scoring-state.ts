import type { SessionArtifact } from "@/types/api";

export type AnomalyScoreMethod = "score_samples" | "decision_function";
export type AnomalyInputResult = { ok: true; records: Array<Record<string, unknown>> } | { ok: false; error: string };

/** Use only operations projected from the verified Artifact Manifest. */
export function supportedAnomalyScoreMethods(artifact: SessionArtifact | null): AnomalyScoreMethod[] {
  if (!artifact || artifact.artifact_kind !== "fitted_model" || artifact.task_type !== "anomaly_detection") return [];
  if (["incompatible", "unsupported"].includes(artifact.dependency_compatibility ?? "")) return [];
  const newRows = new Set(artifact.new_row_operations ?? []);
  const rawDirections = artifact.anomaly_output_contract?.raw_score_directions;
  if (!newRows.has("predict") || typeof rawDirections !== "object" || rawDirections === null || Array.isArray(rawDirections)) return [];
  const directions = typeof rawDirections === "object" && rawDirections !== null ? rawDirections as Record<string, unknown> : {};
  return (["score_samples", "decision_function"] as const).filter((method) =>
    newRows.has(method) && (artifact.supported_operations ?? []).includes(method) && typeof directions[method] === "string",
  );
}

/** Parse bounded JSON records and enforce the exact fitted feature schema locally. */
export function parseAnomalyScoringInput(text: string, featureColumns: string[]): AnomalyInputResult {
  if (text.length > 500_000) return { ok: false, error: "Input exceeds the 500 KB Playground limit." };
  if (!featureColumns.length || new Set(featureColumns).size !== featureColumns.length) return { ok: false, error: "The selected model has no verified feature schema." };
  let value: unknown;
  try { value = JSON.parse(text); } catch { return { ok: false, error: "Enter a valid JSON array of records." }; }
  if (!Array.isArray(value) || !value.length || value.length > 1000) return { ok: false, error: "Provide between 1 and 1,000 records." };
  const expected = new Set(featureColumns);
  const records: Array<Record<string, unknown>> = [];
  for (const [index, raw] of value.entries()) {
    if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return { ok: false, error: `Record ${index + 1} must be a JSON object.` };
    const actual = Object.keys(raw);
    const missing = featureColumns.filter((name) => !Object.hasOwn(raw, name));
    const extra = actual.filter((name) => !expected.has(name));
    if (missing.length || extra.length) return { ok: false, error: `Record ${index + 1} must match the fitted schema. Missing: ${missing.slice(0, 10).join(", ") || "none"}; unexpected: ${extra.slice(0, 10).join(", ") || "none"}.` };
    const normalized: Record<string, unknown> = {};
    for (const name of featureColumns) {
      const cell = (raw as Record<string, unknown>)[name];
      if (cell !== null && typeof cell !== "string" && typeof cell !== "boolean" && !(typeof cell === "number" && Number.isFinite(cell))) {
        return { ok: false, error: `Record ${index + 1}, feature “${name}” must be a finite number, text, boolean, or null.` };
      }
      normalized[name] = cell;
    }
    records.push(normalized);
  }
  return { ok: true, records };
}
