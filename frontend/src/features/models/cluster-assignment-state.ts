import type { SessionArtifact } from "@/types/api";

type ClusterArtifactCapabilities = Pick<
  SessionArtifact,
  "dependency_compatibility" | "supported_operations" | "output_semantics" | "feature_schema" | "feature_schema_truncated"
>;

export function canAssignNewClusters(artifact: ClusterArtifactCapabilities): boolean {
  return artifact.dependency_compatibility === "verified"
    && artifact.supported_operations?.includes("predict") === true
    && artifact.output_semantics?.predict === "cluster_assignment"
    && artifact.feature_schema_truncated !== true
    && Object.keys(artifact.feature_schema ?? {}).length > 0;
}

export type ClusterAssignmentInput =
  | { ok: true; records: Array<Record<string, unknown>> }
  | { ok: false; error: string };

export function parseClusterAssignmentInput(
  serialized: string,
  featureNames: string[],
): ClusterAssignmentInput {
  let value: unknown;
  try {
    value = JSON.parse(serialized);
  } catch {
    return { ok: false, error: "Enter valid JSON containing an array of records." };
  }
  if (!Array.isArray(value) || value.length < 1 || value.length > 1000
    || value.some((item) => typeof item !== "object" || item === null || Array.isArray(item))) {
    return { ok: false, error: "Provide between 1 and 1,000 records as JSON objects. Each object must include every fitted feature." };
  }
  if (!featureNames.length) return { ok: false, error: "The fitted feature schema is unavailable. Retrain the clustering model." };
  const expected = new Set(featureNames);
  for (const [index, record] of value.entries()) {
    const received = new Set(Object.keys(record));
    if (received.size !== expected.size || [...expected].some((name) => !received.has(name))) {
      return { ok: false, error: `Record ${index + 1} must include exactly these fitted features: ${featureNames.join(", ")}.` };
    }
  }
  return { ok: true, records: value as Array<Record<string, unknown>> };
}
