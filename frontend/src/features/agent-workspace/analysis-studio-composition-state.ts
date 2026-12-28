import type { ModelCatalogEntry, TargetlessCompositionOptions, TargetlessFeatureSelectionConfig, TargetlessPreprocessingConfig } from "@/types/api";
import { validateTargetlessFeatureSelectionConfig } from "./analysis-studio-targetless-feature-selection-state.ts";
import { buildClusteringExecutionOptions } from "./analysis-studio-clustering-state.ts";
import { buildDimensionalityReductionExecutionOptions } from "./analysis-studio-dimensionality-reduction-state.ts";

export function buildCompositionOptions(
  sessionId: string, features: string[], dr: ModelCatalogEntry | null, drValues: Record<string, string>,
  cluster: ModelCatalogEntry | null, clusterValues: Record<string, string>,
  nonnegative: "" | "minmax", preprocessing?: TargetlessPreprocessingConfig, metricRows = 2000,
  featureSelection?: TargetlessFeatureSelectionConfig | null,
): TargetlessCompositionOptions | null {
  if (!sessionId || !dr || !cluster || !dr.new_row_operations.includes("transform")
    || !cluster.training_operations.includes("fit_predict") || !Number.isInteger(metricRows) || metricRows < 2 || metricRows > 2000) return null;
  const reduction = buildDimensionalityReductionExecutionOptions(dr, features, drValues, nonnegative);
  const clustering = buildClusteringExecutionOptions(cluster, features, "", clusterValues);
  const count = reduction?.estimator_parameters?.n_components;
  if (!reduction || !clustering || typeof count !== "number" || !Number.isSafeInteger(count) || count < 1
    || (nonnegative === "minmax" && (preprocessing?.scaling === "standard" || preprocessing?.scaling === "none"))) return null;
  const selection = featureSelection == null
    ? null
    : validateTargetlessFeatureSelectionConfig(featureSelection);
  if (featureSelection != null && !selection) return null;
  return {
    operation_kind: "targetless_composition", schema_version: 1, session_id: sessionId,
    feature_columns: [...features],
    preprocessing: { ...preprocessing, ...reduction.preprocessing },
    ...(selection ? { feature_selection: selection } : {}),
    stages: [
      { stage: "dimensionality_reduction", estimator_id: dr.id, estimator_parameters: reduction.estimator_parameters ?? {}, output_component_count: count },
      { stage: "clustering", estimator_id: cluster.id, estimator_parameters: clustering.estimator_parameters ?? {}, evaluation: { max_metric_rows: metricRows } },
    ],
  };
}
