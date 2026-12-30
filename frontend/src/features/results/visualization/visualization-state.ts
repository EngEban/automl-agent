import type { VisualizationColumn, VisualizationQuery, VisualizationResponse } from "./visualization-types";
import { currentLocale, intlLocale, formatNumber as formatNumberForLocale } from "../../i18n/locale.ts";

export interface VisualizationReadout {
  label: string;
  value: string;
  detail?: string;
}

export function parsePositiveBinWidth(value: string): number | undefined {
  if (value.trim() === "") return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

export function visualizationQueryParams(query: VisualizationQuery): URLSearchParams {
  const params = new URLSearchParams({ chart: query.chart });
  if (query.x) params.set("x", query.x);
  if (query.y) params.set("y", query.y);
  if (query.group) params.set("group", query.group);
  if (query.size) params.set("size", query.size);
  if (query.bins !== undefined) params.set("bins", String(query.bins));
  if (query.binWidth !== undefined) params.set("bin_width", String(query.binWidth));
  if (query.histogramMode) params.set("histogram_mode", query.histogramMode);
  if (query.valueMin !== undefined) params.set("value_min", String(query.valueMin));
  if (query.valueMax !== undefined) params.set("value_max", String(query.valueMax));
  if (query.xMin !== undefined) params.set("x_min", String(query.xMin));
  if (query.xMax !== undefined) params.set("x_max", String(query.xMax));
  if (query.yMin !== undefined) params.set("y_min", String(query.yMin));
  if (query.yMax !== undefined) params.set("y_max", String(query.yMax));
  if (query.groupA) params.set("group_a", query.groupA);
  if (query.groupB) params.set("group_b", query.groupB);
  if (query.fit) params.set("fit", query.fit);
  if (query.features !== undefined) {
    if (query.features.length === 0) params.set("features", "");
    else query.features.forEach((feature) => params.append("features", feature));
  }
  if (query.limit !== undefined) params.set("limit", String(query.limit));
  if (query.runId) params.set("run_id", query.runId);
  return params;
}

function objectValue(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatNumber(value: number): string {
  return formatNumberForLocale(currentLocale(), value, { maximumSignificantDigits: 4 });
}

function addNumber(readouts: VisualizationReadout[], label: string, value: unknown): void {
  const number = finiteNumber(value);
  if (number !== null) readouts.push({ label, value: formatNumber(number) });
}

export function toggleCorrelationFeature(
  features: string[],
  feature: string,
  max = 12,
): string[] {
  if (!feature) return features;
  if (features.includes(feature)) return features.filter((value) => value !== feature);
  const boundedMax = Math.max(0, Math.min(12, Math.trunc(max)));
  return features.length >= boundedMax ? features : [...features, feature];
}

export function defaultCorrelationFeatures(
  columns: VisualizationColumn[],
  max = 6,
): string[] {
  const boundedMax = Math.max(0, Math.min(12, Math.trunc(max)));
  return columns.filter((column) => column.kind === "numeric").slice(0, boundedMax).map((column) => column.name);
}

export function visualizationReadouts(response: VisualizationResponse): VisualizationReadout[] {
  const readouts: VisualizationReadout[] = [];
  const meta = objectValue(response.meta);
  const statistics = objectValue(meta.statistics);

  if (["histogram", "density"].includes(response.chart_type)) {
    addNumber(readouts, "n", statistics.n);
    addNumber(readouts, "Mean", statistics.mean);
    addNumber(readouts, "Standard deviation", statistics.standard_deviation);
    if (response.chart_type === "density" || meta.histogram_mode === "density") {
      addNumber(readouts, "Area", meta.area);
      const interval = objectValue(statistics.mean_ci_95);
      const lower = finiteNumber(interval.lower);
      const upper = finiteNumber(interval.upper);
      if (lower !== null && upper !== null) {
        readouts.push({ label: "95% CI for mean", value: `${formatNumber(lower)} to ${formatNumber(upper)}` });
      }
    }
  } else if (response.chart_type === "scatter") {
    addNumber(readouts, "n", statistics.n);
    addNumber(readouts, "X mean", statistics.x_mean);
    addNumber(readouts, "Y mean", statistics.y_mean);
    const groups = objectValue(meta.group_statistics);
    const comparison = objectValue(meta.comparison);
    const comparedGroups = [comparison.group_a, comparison.group_b].filter((value): value is string => typeof value === "string");
    for (const label of comparedGroups) {
      const value = groups[label];
      const group = objectValue(value);
      addNumber(readouts, `${label} · n`, group.n);
      addNumber(readouts, `${label} · Pearson r`, group.correlation);
    }
  } else if (response.chart_type === "box") {
    addNumber(readouts, "n", statistics.n);
    for (const row of response.data) {
      const label = typeof row.group === "string" ? row.group : "All rows";
      addNumber(readouts, `Median · ${label}`, row.median);
      addNumber(readouts, `Outliers · ${label}`, row.outlier_count);
    }
  } else if (response.chart_type === "correlation") {
    const columns = Array.isArray(meta.columns) ? meta.columns : [];
    readouts.push({ label: "Selected features", value: String(columns.length) });
    addNumber(readouts, "Rows represented", meta.sample_count ?? response.sample_count);
  } else if (response.chart_type === "category_frequency") {
    addNumber(readouts, "n", meta.total);
    if (response.data[0]) {
      addNumber(readouts, "Largest category (%)", response.data[0].percent);
    }
  } else if (response.chart_type === "missingness") {
    addNumber(readouts, "Rows", meta.rows);
    readouts.push({ label: "Features", value: String(response.data.length) });
  }

  return readouts;
}

const CHART_NAMES: Record<string, string> = {
  histogram: "Histogram",
  density: "Density plot",
  category_frequency: "Category frequency chart",
  box: "Box plot",
  scatter: "Scatter plot",
  correlation: "Correlation matrix",
  missingness: "Missing values chart",
  evaluation: "Evaluation chart",
};

function finiteNumbers(values: unknown[]): number[] {
  return values.filter((value): value is number => typeof value === "number" && Number.isFinite(value));
}

/**
 * PUX-10: a spoken/text summary of a chart — type, axes, point count,
 * and the numeric range — so the chart is not "image" to a screen
 * reader. The full values live in the adjacent data table.
 */
export function chartTextSummary(response: VisualizationResponse): string {
  const name = CHART_NAMES[response.chart_type] ?? "Chart";
  const axes = [response.x, response.y].filter(Boolean).join(" versus ");
  const numeric = finiteNumbers(
    response.data.flatMap((row) => Object.values(row)),
  );
  const range = numeric.length
    ? ` Values range from ${Math.min(...numeric).toPrecision(4)} to ${Math.max(...numeric).toPrecision(4)}.`
    : "";
  const sampled = response.sampled
    ? ` Based on a sample of ${response.sample_count.toLocaleString(intlLocale(currentLocale()))} of ${response.row_count.toLocaleString(intlLocale(currentLocale()))} rows.`
    : ` Based on ${response.row_count.toLocaleString(intlLocale(currentLocale()))} rows.`;
  return `${name}${axes ? ` of ${axes}` : ""}, ${response.data.length} data points.${range}${sampled} Full values are in the data table below the chart.`;
}

/** Bounded, display-ready rows for the chart data table (PUX-10). */
export function chartDataTable(
  response: VisualizationResponse,
  maxRows = 50,
): { columns: string[]; rows: string[][]; truncated: boolean } {
  const columns: string[] = [];
  for (const row of response.data) {
    for (const key of Object.keys(row)) {
      if (!columns.includes(key) && columns.length < 8) columns.push(key);
    }
  }
  const rows = response.data.slice(0, maxRows).map((row) =>
    columns.map((column) => {
      const value = row[column];
      if (value === null || value === undefined) return "—";
      if (typeof value === "number") return Number.isFinite(value) ? value.toPrecision(5) : "—";
      if (Array.isArray(value)) return `${value.length} values`;
      return String(value).slice(0, 60);
    }),
  );
  return { columns, rows, truncated: response.data.length > maxRows };
}
