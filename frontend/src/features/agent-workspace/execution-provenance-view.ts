import type {
  CanonicalExecutionConfiguration,
  ExecutionConfiguration,
  ExecutionOrigin,
} from "@/types/api";

export interface ProvenanceRow {
  label: string;
  value: string;
}

export function executionOriginLabel(origin: ExecutionOrigin): string {
  switch (origin) {
    case "standard_manual": return "Standard AutoML · Manual";
    case "standard_ai_assisted": return "Standard AutoML · AI-assisted";
    case "targetless_manual": return "Targetless execution";
    case "agent": return "AI Agent";
  }
  return origin;
}

export function effectiveConfigurationRows(configuration: CanonicalExecutionConfiguration): ProvenanceRow[] {
  if ("operation_kind" in configuration) {
    return [
      { label: "Operation", value: configuration.operation_kind },
      { label: "Task", value: configuration.task_type },
      { label: "Estimator", value: configuration.estimator_id },
      { label: "Features", value: configuration.feature_columns.join(", ") },
      {
        label: "Evaluation label",
        value: configuration.evaluation_target_column ?? "Not selected",
      },
      {
        label: "Feature selection",
        value: configuration.feature_selection?.method ?? "Disabled",
      },
      {
        label: "Execution limit",
        value: `${configuration.resource_limits.max_execution_seconds} seconds`,
      },
    ];
  }
  const training = configuration.effective_training;
  const rows: ProvenanceRow[] = [
    { label: "Target", value: configuration.target_column },
    { label: "Task", value: `${configuration.task_type} (${configuration.task_type_source})` },
    { label: "Model candidates", value: training.model_candidates.join(", ") },
    { label: "Cross-validation", value: `${training.cv_folds} folds · ${training.cv_scoring}` },
    { label: "Holdout", value: `${Math.round(training.test_size * 100)}%` },
    { label: "Random seed", value: String(training.random_state) },
    {
      label: "Hyperparameter tuning",
      value: training.tuning_enabled ? `Enabled · ${training.tuning_trials} trials` : "Disabled",
    },
    { label: "Report", value: configuration.report_mode },
  ];

  const selection = configuration.feature_selection;
  rows.push({
    label: "Feature selection",
    value: selection
      ? [
          selection.method,
          selection.top_k == null ? null : `top ${selection.top_k}`,
          `minimum ${selection.min_features ?? 1}`,
          selection.threshold == null ? null : `threshold ${selection.threshold}`,
          selection.n_estimators == null ? null : `${selection.n_estimators} trees`,
        ].filter(Boolean).join(" · ")
      : "Disabled",
  });

  const preprocessing = configuration.preprocessing;
  const preprocessingLabels: Array<[keyof NonNullable<ExecutionConfiguration["preprocessing"]>, string]> = [
    ["numeric_imputation", "Numeric imputation"],
    ["numeric_fill_value", "Numeric fill value"],
    ["numeric_missing_indicator", "Numeric missing indicator"],
    ["categorical_imputation", "Categorical imputation"],
    ["categorical_fill_value", "Categorical fill value"],
    ["categorical_missing_indicator", "Categorical missing indicator"],
    ["scaling", "Scaling"],
    ["categorical_unknown_handling", "Unknown categories"],
    ["rare_threshold", "Rare category threshold"],
    ["max_categories", "Maximum categories"],
  ];
  const configuredPreprocessing = preprocessingLabels.flatMap(([key, label]) => {
    const value = preprocessing?.[key];
    return value === undefined || value === null
      ? []
      : [{ label, value: String(value) }];
  });
  rows.push(...(configuredPreprocessing.length > 0
    ? configuredPreprocessing
    : [{ label: "Preprocessing", value: "Backend defaults" }]));
  return rows;
}
