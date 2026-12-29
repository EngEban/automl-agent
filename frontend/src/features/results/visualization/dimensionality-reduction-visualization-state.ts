export interface ComponentSelection {
  x: number;
  y: number | null;
}

const COMPOSITION_PALETTE = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
  "color-mix(in srgb, var(--chart-1) 55%, var(--chart-2))",
  "color-mix(in srgb, var(--chart-3) 55%, var(--chart-5))",
  "color-mix(in srgb, var(--chart-4) 55%, var(--chart-2))",
];

export function clusterColor(id: number): string {
  if (id === -1) return "var(--text-muted)";
  return COMPOSITION_PALETTE[Math.abs(id) % COMPOSITION_PALETTE.length];
}

export function compositeProjectionMatches(
  data: { result_artifact_id: string; clustering_result_artifact_id?: string; data: Array<{ cluster_id?: number }> },
  expected: { drResultId: string | null; clusteringResultId: string | null },
): boolean {
  return Boolean(expected.drResultId && expected.clusteringResultId
    && data.result_artifact_id === expected.drResultId
    && data.clustering_result_artifact_id === expected.clusteringResultId
    && data.data.every((point) => Number.isInteger(point.cluster_id)));
}

export function selectComponent(
  count: number, current: ComponentSelection, axis: "x" | "y", index: number,
): ComponentSelection {
  if (!Number.isInteger(index) || index < 0 || index >= count || (axis === "y" && count < 2)) return current;
  const y = current.y ?? (count > 1 ? (current.x === 0 ? 1 : 0) : null);
  if (axis === "x") return { x: index, y: index === y ? current.x : y };
  return { x: index === current.x ? (y ?? current.x) : current.x, y: index };
}

export function finiteValues(value: unknown): number[] {
  return Array.isArray(value) ? value.filter((item): item is number => typeof item === "number" && Number.isFinite(item)) : [];
}

export function projectionRange(values: number[]): [number, number] {
  if (!values.length) return [0, 1];
  let low = Infinity;
  let high = -Infinity;
  for (const value of values) {
    if (value < low) low = value;
    if (value > high) high = value;
  }
  return low === high ? [low - 0.5, high + 0.5] : [low, high];
}

export function projectionDisplayState(
  key: string,
  state: { key: string; data?: { data: unknown[]; component_names: string[] }; error?: string } | null,
): "loading" | "error" | "empty" | "single" | "scatter" {
  if (!state || state.key !== key) return "loading";
  if (state.error) return "error";
  if (!state.data?.data.length || !state.data.component_names.length) return "empty";
  return state.data.component_names.length === 1 ? "single" : "scatter";
}

/** FE-5: cap rendered SVG points; stride sampling keeps the shape. */
export const MAX_RENDERED_POINTS = 800;

export function decimatePoints<T extends { row_index: number }>(
  points: readonly T[],
  max: number = MAX_RENDERED_POINTS,
  keepRowIndex?: number,
): T[] {
  if (points.length <= max) return [...points];
  const stride = points.length / max;
  const sampled: T[] = [];
  for (let index = 0; index < max; index += 1) {
    sampled.push(points[Math.floor(index * stride)]);
  }
  if (keepRowIndex !== undefined && !sampled.some((point) => point.row_index === keepRowIndex)) {
    const kept = points.find((point) => point.row_index === keepRowIndex);
    if (kept) sampled[sampled.length - 1] = kept;
  }
  return sampled;
}
