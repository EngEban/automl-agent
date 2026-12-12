export type VisualizationChartType =
  | "histogram"
  | "density"
  | "category_frequency"
  | "box"
  | "scatter"
  | "correlation"
  | "missingness"
  | "evaluation";

export interface VisualizationColumn {
  name: string;
  dtype: string;
  kind: "numeric" | "categorical" | "datetime" | string;
  missing_count: number;
  unique_count: number;
}

export interface VisualizationResponse {
  session_id: string;
  run_id: string | null;
  row_count: number;
  sample_count: number;
  sampled: boolean;
  target_column: string | null;
  task_type: string | null;
  columns: VisualizationColumn[];
  available_charts: VisualizationChartType[];
  chart_type: VisualizationChartType;
  x: string | null;
  y: string | null;
  group: string | null;
  size: string | null;
  data: Array<Record<string, unknown>>;
  meta: Record<string, unknown>;
  limitations: string[];
}

export interface VisualizationQuery {
  chart: VisualizationChartType;
  x?: string;
  y?: string;
  group?: string;
  size?: string;
  bins?: number;
  binWidth?: number;
  histogramMode?: "count" | "density";
  valueMin?: number;
  valueMax?: number;
  xMin?: number;
  xMax?: number;
  yMin?: number;
  yMax?: number;
  groupA?: string;
  groupB?: string;
  fit?: "none" | "normal";
  features?: string[];
  limit?: number;
  runId?: string | null;
}
