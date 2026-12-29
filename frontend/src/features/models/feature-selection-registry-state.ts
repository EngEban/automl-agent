/**
 * Structured Feature Selection display state for Registry and Playground.
 *
 * Consumes the backend's bounded projections (metrics.feature_selection,
 * metrics/training_configuration.feature_selection_execution,
 * feature_selection_shadow). Truncation is always surfaced, never silent,
 * and SFS selection order is never presented as an importance ranking.
 */
import { isRecord } from "../../lib/shared.ts";

export interface FeatureSelectionFeatureRow {
  name: string;
  source_feature?: string | null;
  score?: number | null;
  rank?: number | null;
  reason?: string | null;
}

export interface FeatureSelectionRowGroup {
  rows: FeatureSelectionFeatureRow[];
  shown: number;
  recorded: number;
  total: number;
  recorded_truncated: number;
  display_truncated: number;
}

export interface FeatureSelectionMappingRow {
  original_feature: string;
  transformed_features: string[];
  status?: string | null;
}

export interface FeatureSelectionSummary {
  enabled: boolean;
  method?: string | null;
  configuration?: Record<string, unknown>;
  fit_partition?: string | null;
  fit_rows?: number | null;
  original_source_features?: number | null;
  input_features?: number | null;
  retained_features?: number | null;
  importance_scores_available?: boolean | null;
  selected: FeatureSelectionRowGroup;
  excluded: FeatureSelectionRowGroup;
  selection_order?: Array<{ step?: number; action?: string; feature: string }>;
  original_feature_mapping?: {
    available: boolean;
    mapping_method?: string | null;
    rows: FeatureSelectionMappingRow[];
    shown: number;
    total: number;
    display_truncated: number;
    uncertainties: string[];
  };
}

export interface FeatureSelectionExecution {
  source?: string;
  outcome?: string | null;
  fallback_used?: boolean | null;
  recommendation_id?: string | null;
  opt_out?: { source?: string; reason?: string } | null;
  policy?: {
    config?: Record<string, unknown> | null;
    policy_rule_id?: string;
    policy_version?: string;
    applied?: boolean;
    fallback_plan?: unknown;
    decision_reason?: string;
  };
  attempts?: Array<{
    attempt?: number;
    method?: string;
    configuration?: Record<string, unknown> | null;
    status?: string;
    failure_phase?: string;
    failure_category?: string;
    final_effective_method?: boolean;
  }>;
  effective?: {
    applied?: boolean;
    method?: string | null;
    configuration?: Record<string, unknown> | null;
    selected_feature_count?: number | null;
    excluded_feature_count?: number | null;
  };
  dataset_fingerprint?: {
    status?: string;
    algorithm?: string;
    sha256?: string;
  };
  benchmark_provenance?: {
    benchmark_id: string;
    candidate_id?: string;
    benchmark_fingerprint?: string;
    config_fingerprint?: string;
    method?: string;
    rank?: number;
    is_best?: boolean;
    primary_metric?: string;
    primary_metric_mean?: number;
    primary_metric_std?: number;
    mean_pairwise_jaccard?: number;
    runtime_seconds?: number;
  };
}

export interface FeatureSelectionShadow {
  status?: string | null;
  applied: false;
  proposed_method?: string | null;
  proposed_configuration?: Record<string, unknown>;
  decision_reason?: string | null;
  policy_rule_id?: string | null;
  policy_version?: string | null;
  dataset_fingerprint?: { status?: string; algorithm?: string; sha256?: string };
}

export interface FeatureSelectionDisplay {
  summary: FeatureSelectionSummary | null;
  execution: FeatureSelectionExecution | null;
  shadow: FeatureSelectionShadow | null;
  statusLabel: string;
  sourceLabel: string | null;
}


function rowGroup(value: unknown): FeatureSelectionRowGroup {
  const group = isRecord(value) ? value : {};
  const rows = Array.isArray(group.rows)
    ? group.rows.filter(
        (row): row is FeatureSelectionFeatureRow =>
          isRecord(row) && typeof row.name === "string",
      )
    : [];
  const number = (key: string) =>
    typeof group[key] === "number" ? (group[key] as number) : 0;
  return {
    rows,
    shown: number("shown") || rows.length,
    recorded: number("recorded") || rows.length,
    total: number("total") || rows.length,
    recorded_truncated: number("recorded_truncated"),
    display_truncated: number("display_truncated"),
  };
}

export function parseFeatureSelectionSummary(
  value: unknown,
): FeatureSelectionSummary | null {
  if (!isRecord(value) || typeof value.enabled !== "boolean") return null;
  const mapping = isRecord(value.original_feature_mapping)
    ? value.original_feature_mapping
    : null;
  return {
    enabled: value.enabled,
    method: typeof value.method === "string" ? value.method : null,
    configuration: isRecord(value.configuration) ? value.configuration : undefined,
    fit_partition:
      typeof value.fit_partition === "string" ? value.fit_partition : null,
    fit_rows: typeof value.fit_rows === "number" ? value.fit_rows : null,
    original_source_features:
      typeof value.original_source_features === "number"
        ? value.original_source_features
        : null,
    input_features:
      typeof value.input_features === "number" ? value.input_features : null,
    retained_features:
      typeof value.retained_features === "number" ? value.retained_features : null,
    importance_scores_available:
      typeof value.importance_scores_available === "boolean"
        ? value.importance_scores_available
        : null,
    selected: rowGroup(value.selected),
    excluded: rowGroup(value.excluded),
    selection_order: Array.isArray(value.selection_order)
      ? value.selection_order.filter(
          (step): step is { step?: number; action?: string; feature: string } =>
            isRecord(step) && typeof step.feature === "string",
        )
      : undefined,
    original_feature_mapping: mapping
      ? {
          available: mapping.available === true,
          mapping_method:
            typeof mapping.mapping_method === "string"
              ? mapping.mapping_method
              : null,
          rows: Array.isArray(mapping.rows)
            ? mapping.rows.filter(
                (row): row is FeatureSelectionMappingRow =>
                  isRecord(row) && typeof row.original_feature === "string",
              )
            : [],
          shown: typeof mapping.shown === "number" ? mapping.shown : 0,
          total: typeof mapping.total === "number" ? mapping.total : 0,
          display_truncated:
            typeof mapping.display_truncated === "number"
              ? mapping.display_truncated
              : 0,
          uncertainties: Array.isArray(mapping.uncertainties)
            ? mapping.uncertainties.filter(
                (item): item is string => typeof item === "string",
              )
            : [],
        }
      : undefined,
  };
}

const SOURCE_LABELS: Record<string, string> = {
  simple_agent_auto_policy: "Simple Auto policy",
  advanced_recommendation: "Advanced approved recommendation",
  manual: "Manual configuration",
};

export function featureSelectionDisplay(model: {
  metrics?: Record<string, unknown> | null;
  training_configuration?: Record<string, unknown> | null;
}): FeatureSelectionDisplay {
  const metrics = model.metrics ?? {};
  const config = model.training_configuration ?? {};
  const summary = parseFeatureSelectionSummary(metrics.feature_selection);
  const executionRaw = metrics.feature_selection_execution ?? config.feature_selection_execution;
  const execution = isRecord(executionRaw)
    ? (executionRaw as FeatureSelectionExecution)
    : null;
  const shadowRaw = metrics.feature_selection_shadow ?? config.feature_selection_shadow;
  const shadow = isRecord(shadowRaw)
    ? (shadowRaw as unknown as FeatureSelectionShadow)
    : null;

  let statusLabel: string;
  if (summary?.enabled && summary.method) {
    statusLabel = `Selector applied: ${summary.method}`;
  } else if (execution?.outcome === "opted_out") {
    statusLabel = "Not applied: user opted out (baseline)";
  } else if (execution?.outcome === "baseline_after_selection_failures") {
    statusLabel = "Not applied: baseline after selector failures";
  } else if (execution?.outcome === "baseline_better_than_selector") {
    statusLabel = "Not applied: baseline beat the selector in cross-validation";
  } else if (execution) {
    statusLabel = "Not applied: baseline trained";
  } else if (summary && !summary.enabled) {
    statusLabel = "Not applied: baseline trained";
  } else if (shadow) {
    statusLabel = "Not applied: shadow proposal only";
  } else {
    statusLabel = "Feature selection not recorded for this version";
  }

  const source = execution?.source ?? (summary?.enabled ? "manual" : null);
  return {
    summary,
    execution,
    shadow,
    statusLabel,
    sourceLabel: source ? (SOURCE_LABELS[source] ?? source) : null,
  };
}

export function truncationNote(group: FeatureSelectionRowGroup): string | null {
  if (!group.recorded_truncated && !group.display_truncated) return null;
  return (
    `Showing ${group.shown} of ${group.total}. The saved record kept ` +
    `${group.recorded} details (${group.recorded_truncated} truncated when recorded)` +
    (group.display_truncated
      ? `; this view displays the first ${group.shown}.`
      : ".")
  );
}

export type PlaygroundFeatureSelectionBadge =
  | "selected"
  | "excluded"
  | "partially_selected";

/**
 * Mark original input columns by their recorded selection outcome. A source
 * column whose transformed features were partly kept is "partially
 * selected"; columns absent from the bounded record get no badge rather
 * than a guessed one.
 */
export function playgroundFeatureSelectionBadges(
  display: FeatureSelectionDisplay,
): Map<string, PlaygroundFeatureSelectionBadge> {
  const badges = new Map<string, PlaygroundFeatureSelectionBadge>();
  const summary = display.summary;
  if (!summary?.enabled) return badges;
  const selectedSources = new Set<string>();
  const excludedSources = new Set<string>();
  for (const row of summary.selected.rows) {
    if (row.source_feature) selectedSources.add(row.source_feature);
  }
  for (const row of summary.excluded.rows) {
    if (row.source_feature) excludedSources.add(row.source_feature);
  }
  for (const name of selectedSources) {
    badges.set(name, excludedSources.has(name) ? "partially_selected" : "selected");
  }
  for (const name of excludedSources) {
    if (!badges.has(name)) badges.set(name, "excluded");
  }
  return badges;
}

export function playgroundBadgeLabel(
  badge: PlaygroundFeatureSelectionBadge,
): string {
  return badge === "selected"
    ? "Selected"
    : badge === "excluded"
      ? "Excluded by feature selection"
      : "Partially selected";
}
