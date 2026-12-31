/** API response shapes verified against the current FastAPI/Pydantic schemas. */
export interface UserRead {
  id: string;
  email: string;
  display_name?: string | null;
  is_active: boolean;
  created_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  user: UserRead;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface RegisterRequest {
  email: string;
  password: string;
  terms_accepted: boolean;
  invite_code?: string;
}

export interface RegisterResponse {
  message: string;
}

/** Compact item returned by GET /api/sessions and included in SessionRead. */
export interface SessionListItem {
  id: string;
  name: string;
  modality?: "tabular" | "image";
  source_type?: string;
  status: string;
  target_column: string | null;
  task_type: string | null;
  archived_at?: string | null;
  created_at: string;
  updated_at?: string | null;
  row_count?: number | null;
  column_count?: number | null;
  total_images?: number | null;
  class_count?: number | null;
}

/** Fields needed from GET /api/sessions/{session_id}; source_path is deliberately omitted. */
export interface SessionDetails extends SessionListItem {
  source_type: string;
  updated_at: string;
  dataset_meta: Record<string, unknown>;
}

export interface SessionDeleteResult {
  deleted: boolean;
  cleanup_pending: boolean;
  preserved_prediction_history_count?: number;
}

export interface SessionDeletePreviewRun {
  id: string;
  status: string;
  current_step: string | null;
  created_at: string;
}

export interface SessionDeletePreviewArtifact {
  id: string;
  artifact_type: string;
  name: string;
  run_id: string | null;
  size_bytes: number | null;
  shared_with_other_sessions: boolean;
}

export interface SessionDeletePreview {
  session: {
    id: string;
    name: string;
    source_type: string;
    status: string;
    archived_at: string | null;
  };
  runs: SessionDeletePreviewRun[];
  blocking_runs: SessionDeletePreviewRun[];
  experiments: Array<{ id: string; name: string; run_id: string; created_at: string }>;
  model_versions: Array<{
    id: string;
    model_name: string;
    version: number;
    artifact_available: boolean;
  }>;
  artifacts: SessionDeletePreviewArtifact[];
  storage_files: Array<{
    name: string;
    size_bytes: number;
    shared_with_other_sessions: boolean;
  }>;
  record_counts: {
    dataset_sources: number;
    recent_usage_entries: number;
    messages: number;
    operations: number;
    run_events: number;
    analysis_plans: number;
  };
  preserved_prediction_history_count: number;
  unsafe_storage_paths: string[];
  active_session_status: string | null;
  safe_to_delete: boolean;
  can_delete: boolean;
  dependency_fingerprint: string;
  confirmation_phrase: string;
}

export interface SessionRecentDismissalResult {
  dismissed: boolean;
}

/** A recent list item enriched when its full session metadata was fetched. */
export interface DashboardSession extends SessionListItem {
  updated_at?: string | null;
  dataset_meta?: Record<string, unknown>;
}

export interface DashboardActivityItem {
  id: string;
  kind: "dataset" | "run" | "model";
  title: string;
  detail: string;
  created_at: string;
  modality?: "tabular" | "image";
}

export interface DashboardRecentRun {
  id: string;
  session_id: string;
  session_name: string;
  status: string;
  progress_percent: number;
  created_at: string;
  updated_at: string;
  modality?: "tabular" | "image";
}

export interface DashboardSummary {
  datasets_total: number;
  datasets_by_modality?: Record<string, number>;
  runs_total: number;
  runs_completed: number;
  runs_failed: number;
  runs_active: number;
  run_status_counts: Record<string, number>;
  models_total: number;
  activity: DashboardActivityItem[];
  recent_runs: DashboardRecentRun[];
}

export interface AnalysisOptions {
  target_column?: string;
  task_type?: "classification" | "regression";
  feature_selection?: FeatureSelectionConfig;
  feature_selection_opt_out?: boolean;
  /** Explicitly approved Advanced recommendation reserved for the run. */
  feature_selection_recommendation_id?: string;
  preprocessing?: PreprocessingConfig;
  model_selection?: ModelSelection[];
  cv_folds?: number;
  cv_scoring?: CvScoring;
  tuning_enabled?: boolean;
  tuning_trials?: number;
  split_strategy?: "random" | "group" | "time";
  group_column?: string;
  time_column?: string;
}

export interface PreprocessingConfig {
  numeric_imputation?: "median" | "mean" | "most_frequent" | "constant";
  numeric_fill_value?: number;
  numeric_missing_indicator?: boolean;
  categorical_imputation?: "most_frequent" | "constant";
  categorical_fill_value?: string;
  categorical_missing_indicator?: boolean;
  scaling?: "automatic" | "standard" | "none";
  categorical_unknown_handling?: "infrequent_if_exist" | "ignore";
  rare_threshold?: number;
  max_categories?: number;
  keep_identifier_columns?: boolean;
}

/** Existing public config value (legacy name) or a stable catalog identifier. */
export type ModelSelection = string;

export interface DimensionalityReductionCapabilities {
  supports_fit_transform: boolean;
  supports_transform: boolean;
  supports_inverse_transform: boolean;
  inverse_transform_requires: string[];
  supports_partial_fit: boolean;
  supports_explained_variance: boolean;
  explained_variance_attributes: string[];
  explained_variance_semantics: string | null;
  supports_reconstruction_error: boolean;
  reconstruction_error_attribute: string | null;
  component_metadata_type:
    | "feature_loadings"
    | "right_singular_vectors"
    | "kernel_sample_eigenvectors"
    | "nonnegative_basis"
    | "ica_mixing_and_unmixing";
  component_metadata_attributes: string[];
  supports_random_state: boolean;
  sparse_input_restrictions: string[];
  resource_profile:
    | "feature_factorization"
    | "incremental_dense_batches"
    | "sparse_low_rank_factorization"
    | "kernel_matrix_quadratic"
    | "nonnegative_factor_matrices"
    | "dense_whitening";
  resource_notes: string[];
  output_representation: "dense";
  output_size_estimate: "rows_times_components";
}

export interface ModelCatalogEntry {
  id: string;
  display_name: string;
  description: string;
  task_type: "classification" | "regression" | "clustering" | "anomaly_detection" | "dimensionality_reduction";
  family: string;
  legacy_name: string;
  aliases: string[];
  requires_scaling: boolean;
  supports_sparse_input: boolean;
  supports_dense_input: boolean;
  supports_missing_values: boolean;
  requires_nonnegative_input: boolean;
  requires_target: boolean;
  supported_methods: string[];
  training_operations: string[];
  inference_operations: string[];
  new_row_operations: string[];
  fitted_dataset_outputs: string[];
  output_semantics: Record<string, string>;
  raw_score_methods: string[];
  raw_score_direction: string | null;
  raw_score_directions: Record<string, string>;
  output_label_semantics: Record<string, number>;
  threshold_semantics: string | null;
  threshold_source_attribute: string | null;
  capability_mode_parameter: string | null;
  mode_capabilities: Record<string, {
    supported_methods: string[];
    training_operations: string[];
    inference_operations: string[];
    new_row_operations: string[];
    fitted_dataset_outputs: string[];
    output_semantics: Record<string, string>;
    new_row_inference: boolean;
    supports_probability: boolean;
  }>;
  new_row_inference: boolean;
  supports_probability: boolean;
  supports_multiclass: boolean;
  resource_class: "low" | "medium" | "high";
  resource_units: number;
  max_training_iterations: number | null;
  is_fast: boolean;
  max_training_rows: number | null;
  max_dense_features: number | null;
  max_estimator_jobs?: number | null;
  tuning_parameters: string[];
  optional_dependency: string | null;
  default_parameters: Record<string, string | number | boolean | null>;
  parameter_schemas: ModelCatalogParameter[];
  dimensionality_reduction?: DimensionalityReductionCapabilities | null;
}

export interface ModelCatalogParameter {
  name: string;
  value_type: "integer" | "number" | "boolean" | "string" | "number_or_auto" | "number_or_mode" | "integer_or_fraction" | "integer_fraction_or_auto";
  minimum: number | null;
  maximum: number | null;
  allowed_values: Array<string | number | boolean>;
  allow_none: boolean;
}

export type CvScoring = "Accuracy" | "F1_Weighted" | "F1_Macro" | "Balanced_Accuracy" | "R2" | "RMSE" | "MAE";

export interface FeatureSelectionConfig {
  method:
    | "variance_filter"
    | "correlation_filter"
    | "mutual_information"
    | "univariate_test"
    | "chi2"
    | "extra_trees"
    | "l1_model"
    | "rfe"
    | "sfs";
  threshold?: number;
  top_k?: number;
  min_features?: number;
  n_estimators?: number;
  alpha?: number;
  C?: number;
  max_iter?: number;
  step?: number;
  direction?: "forward" | "backward";
}

export type FeatureSelectionRecommendationLifecycle =
  | "pending"
  | "approved"
  | "reserved"
  | "rejected"
  | "expired"
  | "stale"
  | "consumed";

export interface PlannedFallbackAttempt {
  method: string;
  configuration: FeatureSelectionConfig | null;
  policy_selected: boolean;
}

export interface FeatureSelectionRecommendationRequest {
  session_id: string;
  selection_request:
    | { mode: "auto" }
    | { mode: "manual"; config: FeatureSelectionConfig };
  options: Omit<
    AnalysisOptions,
    "feature_selection" | "feature_selection_opt_out" | "feature_selection_recommendation_id"
  >;
}

export interface FeatureSelectionRecommendation {
  contract_version: "melyron.feature_selection.recommendation.v2";
  recommendation_id: string;
  context_digest: string;
  request_mode: "manual" | "auto";
  proposed_configuration: FeatureSelectionConfig | null;
  policy_version: string | null;
  policy_rule_id: string | null;
  decision_reason: string;
  decision_inputs: Record<string, unknown>;
  estimated_transformed_width: number | null;
  planned_fallback_chain: string[];
  planned_fallback_attempts: PlannedFallbackAttempt[];
  dataset_fingerprint: {
    status: "available" | "unavailable";
    algorithm: string;
    sha256: string | null;
    reason: string | null;
    row_count: number;
    column_count: number;
  };
  applicability_status: "applicable" | "not_applicable" | "unresolved";
  applicability_reason: string;
  proposal_status: "proposal_only";
  execution_status: "not_executed" | "reserved_for_training" | "authorization_consumed";
  lifecycle_status: FeatureSelectionRecommendationLifecycle;
  created_at: string | null;
  expires_at: string | null;
  approved_at: string | null;
  approved_by: string | null;
  rejected_at: string | null;
  rejected_by: string | null;
  expired_at: string | null;
  stale_at: string | null;
  stale_reason: string | null;
  consumed_at: string | null;
  reserved_at: string | null;
  released_at: string | null;
  release_reason: string | null;
  reservation_count: number;
  training_run_id: string | null;
  last_training_run_id: string | null;
}

export type FeatureSelectionMethod = FeatureSelectionConfig["method"];

/** P3 benchmark contract (melyron.feature_selection.benchmark.v1). */
export type FeatureSelectionBenchmarkStatus =
  | "queued"
  | "running"
  | "cancelling"
  | "completed"
  | "partial_success"
  | "failed"
  | "cancelled"
  | "stale";

export type FeatureSelectionBenchmarkCandidateStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export interface FeatureSelectionBenchmarkRequest {
  session_id: string;
  /** Selector configurations to compare; the baseline is added server-side. */
  candidates: FeatureSelectionConfig[];
  options: Omit<
    AnalysisOptions,
    | "feature_selection"
    | "feature_selection_opt_out"
    | "feature_selection_recommendation_id"
    | "tuning_enabled"
    | "tuning_trials"
  >;
}

export interface FeatureSelectionBenchmarkMetricSummary {
  mean: number;
  std: number;
  fold_values: number[];
  aggregation?: string;
}

export interface FeatureSelectionBenchmarkFoldResult {
  fold_index: number;
  fold_signature: string;
  status: "completed" | "failed" | "cancelled";
  train_row_count: number;
  validation_row_count: number;
  metrics: Record<string, number> | null;
  selected_features: string[];
  selected_feature_count: number;
  selected_features_truncated: number;
  runtime_seconds: number | null;
  error_code: string | null;
  error_message: string | null;
}

export interface FeatureSelectionBenchmarkStability {
  mean_pairwise_jaccard: number;
  fold_count: number;
  selection_frequency: Record<string, number>;
  selection_frequency_truncated: number;
}

export interface FeatureSelectionBenchmarkCandidate {
  candidate_id: string;
  position: number;
  method: "baseline" | FeatureSelectionMethod;
  configuration: FeatureSelectionConfig | null;
  configuration_fingerprint: string;
  status: FeatureSelectionBenchmarkCandidateStatus;
  metrics: Record<string, FeatureSelectionBenchmarkMetricSummary> | null;
  primary_metric_mean: number | null;
  primary_metric_std: number | null;
  rank: number | null;
  is_best: boolean;
  selected_feature_count_mean: number | null;
  selected_feature_count_min: number | null;
  selected_feature_count_max: number | null;
  stability: FeatureSelectionBenchmarkStability | null;
  runtime_seconds: number | null;
  error_code: string | null;
  error_message: string | null;
  fold_results: FeatureSelectionBenchmarkFoldResult[];
  recommendation_id: string | null;
  recommendation_status: string | null;
  recommendation_training_run_id: string | null;
  adopted_at: string | null;
}

export interface FeatureSelectionBenchmarkResourceEstimate {
  method: string;
  sfs_estimated_total_estimator_fits?: number;
  sfs_estimated_fits_per_fold?: number;
  rfe_estimated_cycles_per_fold?: number;
  rfe_estimated_total_cycles?: number;
}

export interface FeatureSelectionBenchmarkResourceLimits {
  max_candidates?: number;
  max_folds?: number;
  max_rows?: number;
  max_feature_columns?: number;
  max_runtime_seconds?: number;
  max_memory_mb?: number;
  sfs_max_total_estimator_fits?: number;
  rfe_max_total_cycles?: number;
}

/** Resolved benchmark context stored by the server in `config`. */
export interface FeatureSelectionBenchmarkConfig {
  contract_version?: string;
  engine_version?: string;
  policy_version?: string;
  target_column?: string;
  task_type?: "classification" | "regression";
  task_type_source?: string;
  model_name?: string;
  model_selection_source?: "explicit" | "default_first_candidate" | string;
  preprocessing?: PreprocessingConfig;
  cv_folds?: number;
  cv_scoring?: string;
  random_state?: number;
  test_size?: number;
  holdout_policy?: string;
  training_row_count?: number;
  holdout_row_count?: number;
  feature_column_count?: number;
  estimated_transformed_width?: number;
  estimated_memory_mb?: number;
  candidates?: Array<{
    method: string;
    configuration: FeatureSelectionConfig | null;
  }>;
  resource_estimates?: FeatureSelectionBenchmarkResourceEstimate[];
  resource_limits?: FeatureSelectionBenchmarkResourceLimits;
  warnings?: string[];
}

export interface FeatureSelectionBenchmark {
  contract_version: "melyron.feature_selection.benchmark.v1";
  benchmark_id: string;
  session_id: string;
  status: FeatureSelectionBenchmarkStatus;
  target_column: string;
  task_type: "classification" | "regression";
  model_name: string;
  cv_folds: number;
  cv_scoring: string;
  random_state: number;
  holdout_policy: "reserved_not_used_for_selection";
  holdout_row_count: number;
  holdout_rows_used_for_selection: 0;
  training_row_count: number;
  feature_column_count: number;
  estimated_transformed_width: number | null;
  dataset_fingerprint: FeatureSelectionRecommendation["dataset_fingerprint"];
  config_fingerprint: string;
  benchmark_fingerprint: string;
  config: FeatureSelectionBenchmarkConfig;
  progress_percent: number;
  current_step: string | null;
  total_units: number;
  completed_units: number;
  attempt_count: number;
  heartbeat_at: string | null;
  error_code: string | null;
  error_message: string | null;
  stale_reason: string | null;
  adoption_eligible: boolean;
  best_candidate_id: string | null;
  candidates: FeatureSelectionBenchmarkCandidate[];
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  cancel_requested_at: string | null;
  cancelled_at: string | null;
  stale_at: string | null;
}

export interface FeatureSelectionBenchmarkListResponse {
  benchmarks: FeatureSelectionBenchmark[];
}

export interface FeatureSelectionBenchmarkAdoptionResponse {
  benchmark_id: string;
  candidate_id: string;
  benchmark_fingerprint: string;
  /** Pending P2 recommendation; approval is still required. */
  recommendation: FeatureSelectionRecommendation;
}

export interface ChatRequest {
  message: string;
  mode?: "simple" | "advanced";
  analysis_options?: AnalysisOptions;
  report_mode?: "standard";
}

export interface ChatAcceptedResponse {
  run_id: string;
  status: string;
  status_url: string;
}

export interface EffectiveTrainingSettings {
  model_candidates: ModelSelection[];
  cv_folds: number;
  cv_scoring: CvScoring;
  tuning_enabled: boolean;
  tuning_trials: number | null;
  test_size: number;
  random_state: number;
}

export interface ExecutionConfiguration extends AnalysisOptions {
  session_id: string;
  target_column: string;
  task_type: "classification" | "regression";
  task_type_source: "explicit" | "inferred";
  effective_training: EffectiveTrainingSettings;
  report_mode: "standard";
}

export type TargetlessTaskType =
  | "clustering"
  | "anomaly_detection"
  | "dimensionality_reduction";

export interface TargetlessFeatureSelectionConfig {
  method: "variance_filter" | "correlation_filter";
  threshold?: number | null;
  top_k?: number | null;
  min_features?: number;
}

export interface TargetlessPreprocessingConfig extends PreprocessingConfig {
  nonnegative_transform?: "minmax" | null;
}

export interface TargetlessExecutionOptions {
  operation_kind: "targetless";
  task_type: TargetlessTaskType;
  estimator_id: string;
  feature_columns?: string[] | "all" | null;
  evaluation_target_column?: string | null;
  evaluation_anomaly_label_value?: string | number | boolean | null;
  estimator_parameters?: Record<string, unknown>;
  preprocessing?: TargetlessPreprocessingConfig | null;
  feature_selection?: TargetlessFeatureSelectionConfig | null;
}

export interface TargetlessExecutionConfiguration extends TargetlessExecutionOptions {
  session_id: string;
  feature_columns: string[];
  excluded_session_target_column?: string | null;
  resource_limits: {
    max_rows: number;
    max_features: number;
    max_memory_mb: number;
    max_execution_seconds: number;
  };
}

export interface TargetlessRunRequest {
  session_id: string;
  execution_configuration: TargetlessExecutionOptions | TargetlessCompositionOptions;
}

export interface TargetlessCompositionOptions {
  operation_kind: "targetless_composition";
  schema_version: 1;
  session_id: string;
  feature_columns: string[];
  preprocessing?: TargetlessPreprocessingConfig;
  feature_selection?: TargetlessFeatureSelectionConfig | null;
  excluded_session_target_column?: string | null;
  stages: [
    { stage: "dimensionality_reduction"; estimator_id: string; estimator_parameters: Record<string, unknown>; output_component_count: number },
    { stage: "clustering"; estimator_id: string; estimator_parameters: Record<string, unknown>; evaluation: { max_metric_rows: number } },
  ];
}

export interface CompositionProvenance {
  run_id: string;
  session_id: string;
  status: string;
  stages: Array<{
    stage: "dimensionality_reduction" | "clustering";
    estimator_id: string;
    approved_parameters: Record<string, unknown>;
    status: string;
    input_dimensions?: { rows: number; columns: number } | null;
    output_dimensions?: { rows: number; columns: number } | null;
    artifacts: { model_artifact_id: string | null; result_artifact_id: string | null };
    started_at?: string | null;
    ended_at?: string | null;
  }>;
  row_alignment?: { scope: string; row_count: number; mapping_sha256?: string | null } | null;
  component_schema?: { component_count: number; names_preview: string[] } | null;
  resources?: { peak_estimate_bytes?: number | null } | null;
  feature_selection?: TargetlessFeatureSelectionTracking | null;
}

export interface TargetlessFeatureSelectionTracking {
  schema_version: number;
  task_type: string;
  status: "not_configured" | "applied" | "fallback_baseline";
  config: TargetlessFeatureSelectionConfig | null;
  effective_config: TargetlessFeatureSelectionConfig | null;
  fallback: { applied: boolean; policy: string; reason: string } | null;
  excluded_session_target: { column: string; reason: string } | null;
  input_feature_count: number;
  transformed_feature_count: number;
  selected_count: number;
  dropped_count: number;
  score_kind: string | null;
  selected: Array<{ name: string; original_feature: string | null; score: number | null; reason: string }>;
  selected_truncated_count: number;
  dropped: Array<{ name: string; original_feature: string | null; score: number | null; reason: string }>;
  dropped_truncated_count: number;
  original_feature_mapping: Array<{ transformed_feature: string; original_feature: string | null }>;
  original_feature_mapping_total_count: number;
  original_feature_mapping_truncated_count: number;
  preprocessing_dropped_count: number;
  warnings: string[];
}

export interface CompositionHistorySummary {
  run_id: string;
  session_id: string;
  status: string;
  stages: Array<{
    stage: "dimensionality_reduction" | "clustering";
    estimator_id: string;
    status: string;
    input_dimensions: { rows: number; columns: number } | null;
    output_dimensions: { rows: number; columns: number } | null;
    artifacts: { model_artifact_id: string | null; result_artifact_id: string | null };
    artifacts_available: boolean;
  }>;
  fitted_row_count: number | null;
  original_feature_count: number;
  prepared_dimensions: { rows: number; columns: number } | null;
  component_count: number | null;
  component_names: string[];
  input_schema: Record<string, string>;
  input_schema_truncated: boolean;
  dr_operations: string[];
  clustering_operations: string[];
  dependency_compatibility: string;
  prediction_available: boolean;
  cluster_summary: Record<string, number>;
  warnings: string[];
  report_artifact_id: string | null;
  notebook_artifact_id: string | null;
}

export interface CompositeModelDescription {
  run_id: string;
  dr_model_artifact_id: string;
  dr_result_artifact_id: string;
  clustering_model_artifact_id: string;
  clustering_result_artifact_id: string;
  dr_estimator_id: string;
  clustering_estimator_id: string;
  input_columns: string[];
  input_feature_schema: Record<string, string>;
  feature_metadata?: Record<string, { logical_type: "date_like" }>;
  prepared_feature_names: string[];
  component_names: string[];
  clustering_input_columns: string[];
  dr_operations: string[];
  clustering_operations: string[];
  prediction_available: boolean;
  dependency_versions: Record<string, string>;
}

export interface CompositePrediction {
  operation: "composite_prediction";
  run_id: string;
  dr_estimator_id: string;
  clustering_estimator_id: string;
  row_count: number;
  component_names: string[];
  coordinates: number[][];
  cluster_assignments: number[];
  row_indices: number[];
  duration_seconds: number;
  chunked: boolean;
  batch_size: number;
  estimated_workspace_bytes: number;
  warnings: string[];
  prediction_available: boolean;
}

export type TargetlessRunAcceptedResponse = ChatAcceptedResponse;

export interface DimensionalityReductionExecutionSummary {
  fitted_row_count: number;
  raw_selected_feature_count: number;
  prepared_feature_count: number;
  output_component_count: number;
  input_shape: [number, number];
  output_shape: [number, number];
  output_dtype: string;
  output_feature_name_count: number;
  output_feature_names_preview: string[];
  source_row_scope: "full_source" | "loaded_sample" | "provided_frame";
  source_row_id_kind: string;
  source_row_mapping_sha256: string;
  execution_duration_seconds: number;
  estimator_statistics: Record<string, unknown>;
  resource_estimates: Record<string, number>;
}

export interface TargetlessExecutionResult {
  operation_kind: "targetless";
  task_type: TargetlessTaskType;
  estimator_id: string;
  estimator_name: string;
  input_row_count: number;
  processed_row_count: number;
  input_feature_count: number;
  output_feature_count: number;
  output_scope: "fitted_rows" | "new_rows" | null;
  supported_operations: string[];
  executed_operations: string[];
  warnings: string[];
  output_summary: Record<string, unknown>;
  clustering_summary?: Record<string, unknown> | null;
  anomaly_summary?: Record<string, unknown> | null;
  dimensionality_reduction_summary?: DimensionalityReductionExecutionSummary | null;
  effective_parameters: Record<string, unknown>;
  resource_usage: Record<string, number>;
  execution_metadata: Record<string, unknown>;
  artifact_id: string | null;
  model_artifact_id?: string | null;
  result_artifact_id?: string | null;
}

export interface DimensionalityReductionSummary {
  estimator_id: string;
  manifest_schema_version: 3;
  fitted_row_count: number;
  input_shape: [number, number];
  output_shape: [number, number];
  input_feature_count: number;
  prepared_feature_count: number;
  component_count: number;
  output_feature_names: string[];
  source_row_scope: string;
  source_row_id_kind: string;
  estimator_statistics: Record<string, unknown>;
  resource_estimates: Record<string, number>;
}

export interface DimensionalityReductionResultsPage {
  operation: "dimensionality_reduction_results";
  output_scope: "fitted_rows";
  source_row_scope: string;
  offset: number;
  limit: number;
  total: number;
  component_names: string[];
  items: Array<{
    row_index: number;
    source_row_id: string | number | boolean | null;
    values: Record<string, number>;
  }>;
}

export interface DimensionalityReductionVisualization {
  session_id: string;
  run_id: string;
  result_artifact_id: string;
  estimator_id: string;
  estimator_name: string;
  row_count: number;
  sample_count: number;
  sampled: boolean;
  source_row_scope: string;
  component_names: string[];
  x_index: number;
  y_index: number | null;
  diagnostics: Record<string, unknown>;
  data: Array<{ row_index: number; source_row_id: string | number | boolean | null; x: number; y: number | null; cluster_id?: number }>;
}

export interface CompositeVisualization extends DimensionalityReductionVisualization {
  clustering_estimator_id: string;
  dr_model_artifact_id: string;
  clustering_result_artifact_id: string;
}

export interface DimensionalityReductionModelManifest {
  manifest_schema_version: 3;
  estimator_id: string;
  estimator_parameters: Record<string, unknown>;
  input_columns: string[];
  input_feature_schema: Record<string, string>;
  prepared_feature_names: string[];
  output_feature_names: string[];
  input_shape: [number, number];
  output_shape: [number, number];
  preprocessing: Record<string, unknown>;
  capabilities: { fit_transform: boolean; transform: boolean; inverse_transform: boolean };
  estimator_statistics: Record<string, unknown>;
  dependency_versions: Record<string, string>;
  dependency_compatibility: string;
}

export interface DimensionalityReductionTransformResponse {
  operation: "transform";
  estimator_id: string;
  output_feature_names: string[];
  records: Array<Record<string, number>>;
}

export interface DimensionalityReductionInverseResponse {
  operation: "inverse_transform";
  estimator_id: string;
  output_space: "prepared_feature_space";
  output_feature_names: string[];
  records: Array<Record<string, number>>;
}

export interface ExecutionPlanRequest {
  session_id: string;
  request: string;
}

export interface ExecutionPlanExplanation {
  setting: string;
  explanation: string;
}

export interface ExecutionPlanResponse {
  summary: string;
  suggested_options: AnalysisOptions;
  validated_configuration: ExecutionConfiguration;
  setting_explanations: ExecutionPlanExplanation[];
  approval_token: string;
  plan_id: string;
  planning_provider: ProviderAttribution;
}

export type StandardRunRequest =
  | { session_id: string; options: AnalysisOptions; execution_configuration?: never }
  | {
      session_id: string;
      execution_configuration: ExecutionConfiguration;
      planning_approval_token: string;
      options?: never;
    };

/** Persisted conversation item returned by GET /api/chat/{session_id}/messages. */
export interface AgentMessageRead {
  id: string;
  role: string;
  content: string;
  created_at: string;
}

export type AgentResponseOutcome =
  | "answered"
  | "completed"
  | "partial"
  | "failed"
  | "cancelled"
  | "awaiting_input"
  | "awaiting_approval";

export interface AgentResultLink {
  label: string;
  href: string;
}

export interface AgentUserResponse {
  outcome: AgentResponseOutcome;
  summary: string;
  achievements: string[];
  results: AgentResultLink[];
  limitations: string[];
  next_action: string | null;
  dimensionality_reduction?: DimensionalityReductionAgentSummary | null;
  composition?: {
    run_id: string;
    session_id: string;
    status: string;
    dr_estimator_id: string;
    clustering_estimator_id: string;
    fitted_row_count: number | null;
    prepared_feature_count: number | null;
    dr_component_count: number | null;
    cluster_summary: Record<string, number>;
    warnings: string[];
    stages: Array<{ stage: string; status: string; artifacts: { model_artifact_id: string | null; result_artifact_id: string | null } }>;
    report_available: boolean;
    notebook_available: boolean;
  } | null;
}

export interface DimensionalityReductionHistorySummary {
  estimator_name: string;
  fitted_row_count: number;
  raw_selected_feature_count: number;
  prepared_feature_count: number;
  output_component_count: number;
  output_component_names: string[];
  diagnostics: Record<string, unknown>;
  duration_seconds: number;
  warnings: string[];
  resource_usage: Record<string, number>;
  model_artifact_id: string | null;
  result_artifact_id: string | null;
  report_artifact_id: string | null;
  notebook_artifact_id: string | null;
}

export interface DimensionalityReductionAgentSummary {
  run_id: string;
  session_id: string;
  status: string;
  estimator_id: string;
  estimator_name: string;
  fitted_row_count: number;
  raw_selected_feature_count: number;
  prepared_feature_count: number;
  output_component_count: number;
  output_component_names: string[];
  diagnostics: Record<string, unknown>;
  warnings: string[];
  resource_usage: Record<string, number>;
  model_artifact_id: string | null;
  result_artifact_id: string | null;
  report_available: boolean;
  notebook_available: boolean;
}

/** Current run snapshot returned by GET /api/runs/{run_id}. */
export interface AnalysisRunStatus {
  id: string;
  session_id: string;
  status: string;
  current_step: string | null;
  progress_percent: number;
  message: string | null;
  error_message: string | null;
  error_code?: string | null;
  created_at: string;
  updated_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  user_response?: AgentUserResponse | null;
  event_sequence: number;
  provider_attributions?: ProviderAttribution[];
  execution_provenance?: ExecutionProvenance | null;
  targetless_result?: TargetlessExecutionResult | null;
  composition_provenance?: CompositionProvenance | null;
  pending_dimensionality_reduction_plan?: { plan_id: string; options: TargetlessExecutionOptions } | null;
  pending_composition_plan?: { plan_id: string; configuration: TargetlessCompositionOptions & { resource_limits: Record<string, number> } } | null;
  pending_image_plan?: {
    plan_id: string;
    architecture: string;
    epochs: number;
    batch_size: number;
    image_size: number;
    class_names: string[];
    training_mode: string;
    augmentation: Record<string, number>;
  } | null;
}

export interface ProviderAttribution {
  agent_role: string;
  provider_id: string;
  provider_name: string;
  profile_id: string | null;
  profile_name: string | null;
  model_identifier: string;
  resolved_at: string;
}

export type ExecutionOrigin =
  | "standard_manual"
  | "standard_ai_assisted"
  | "targetless_manual"
  | "agent";

export type CanonicalExecutionConfiguration =
  | ExecutionConfiguration
  | TargetlessExecutionConfiguration;

export interface EffectiveConfigurationSnapshot {
  execution_id: string;
  validated_at: string;
  configuration: CanonicalExecutionConfiguration;
  execution_provider: ProviderAttribution | null;
  configuration_digest?: string | null;
}

export interface ExecutionProvenance {
  schema_version: 1;
  run_id: string;
  session_id: string;
  origin: ExecutionOrigin;
  created_at: string;
  execution_provider_required: boolean;
  planning: { plan_id: string; provider: ProviderAttribution } | null;
  rerun_of: string | null;
  effective_configurations: EffectiveConfigurationSnapshot[];
  experiment_ids: string[];
}

/** Owner-scoped item returned by GET /api/runs history. */
export interface RunHistoryItem {
  id: string;
  session_id: string;
  dataset_name: string;
  session_archived?: boolean;
  status: string;
  progress_percent: number;
  operation_kind?: string | null;
  task_type: string | null;
  estimator_id?: string | null;
  anomaly_summary?: Record<string, unknown> | null;
  dimensionality_reduction_summary?: DimensionalityReductionHistorySummary | null;
  composition_summary?: CompositionHistorySummary | null;
  target_column: string | null;
  created_at: string;
  updated_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  current_step?: string | null;
  error_summary?: string | null;
  can_rerun: boolean;
  user_response?: AgentUserResponse | null;
  provider_attributions?: ProviderAttribution[];
}

/** Paginated response returned by GET /api/runs. */
export interface RunHistoryPage {
  items: RunHistoryItem[];
  page: number;
  page_size: number;
  total: number;
  total_pages: number;
  has_next: boolean;
  has_previous: boolean;
}

/** Model registry response returned by GET /api/predict/models/{session_id}. */
export interface RegisteredModelVersion {
  id: string;
  model_name: string;
  version: number;
  metrics: Record<string, unknown>;
  status: string;
  run_id?: string;
  experiment_id?: string;
  experiment_name?: string | null;
  task_type?: string | null;
  target_column?: string | null;
}

/** Owner-scoped record from GET /api/models. Filesystem paths are never returned. */
export interface ModelRegistryItem {
  id: string;
  model_name: string | null;
  version: number;
  lifecycle_status: string;
  modality: "tabular" | "image";
  experiment_id: string;
  experiment_name: string | null;
  experiment_created_at: string;
  run_id: string;
  session_id: string;
  dataset_name: string | null;
  task_type: string | null;
  target_column: string | null;
  created_at: string;
  metrics: Record<string, unknown>;
  version_count: number;
  artifact_available: boolean;
  bundle_format_version: number | null;
  artifact_format_version: number | null;
  manifest_schema_version: number | null;
  estimator_id: string | null;
  legacy_model_name: string | null;
  supported_operations: Record<string, string[]>;
  output_semantics: Record<string, string>;
  probability_available: boolean | null;
  new_row_inference: boolean;
  dependency_versions: Record<string, string>;
  dependency_compatibility: "verified" | "unverified" | "incompatible";
  /** Image models only; null/empty for tabular models. */
  image_architecture: string | null;
  image_class_names: string[];
}

/** Recorded image model contract (detail only; null for tabular models). */
export interface ImageModelMetadata {
  schema_version: number;
  kind: string;
  architecture: string;
  class_names: string[];
  preprocessing: Record<string, unknown>;
  checkpoint: {
    format: string;
    filename: string;
    sha256: string;
    size_bytes: number;
    architecture: string;
    class_names: string[];
    epoch: number;
    best_metric_name: string | null;
    best_metric_value: number | null;
  };
  provenance: Record<string, unknown>;
}

export interface ModelRegistryDetail extends ModelRegistryItem {
  feature_schema: Record<string, string>;
  feature_metadata?: Record<string, { logical_type: "date_like" }>;
  training_configuration: Record<string, unknown>;
  hyperparameters: Record<string, unknown>;
  versions: ModelRegistryItem[];
  image_model: ImageModelMetadata | null;
  image_config: ImageTrainingConfig | null;
  image_evaluation: ImageEvaluationSummary | null;
}

/** GET /api/sessions/{id}/image-summary (ImageDatasetMeta). */
export interface ImageDatasetMeta {
  schema_version: number;
  kind: string;
  classes: Array<{ name: string; count: number }>;
  total_images: number;
  total_bytes: number;
  format_counts: Record<string, number>;
  dimensions: {
    min_width: number | null;
    max_width: number | null;
    mean_width: number | null;
    min_height: number | null;
    max_height: number | null;
    mean_height: number | null;
  };
  imbalance_ratio: number;
  duplicate_group_count: number;
  duplicate_image_count: number;
  cross_class_duplicate_count: number;
  dataset_fingerprint: string;
  manifest_filename: string;
  preview: Array<{ class_name: string; relative_path: string }>;
}

export type ImageArchitecture = "resnet18" | "mobilenet_v3_small" | "efficientnet_b0";

/** ImageTrainingConfig snapshot; class order/fingerprint pinned server-side. */
export interface ImageTrainingConfig {
  schema_version?: number;
  kind?: string;
  architecture: ImageArchitecture;
  pretrained: boolean;
  pretrained_weights: string | null;
  epochs: number;
  batch_size: number;
  learning_rate: number;
  weight_decay: number;
  optimizer: "adamw" | "sgd";
  training_mode: "transfer" | "feature_extraction" | "fine_tuning";
  loss: "cross_entropy" | "focal";
  label_smoothing: number;
  class_weighting: "none" | "balanced";
  freeze_backbone_epochs: number;
  early_stopping_patience: number | null;
  early_stopping_min_delta?: number;
  device: "auto" | "cpu" | "cuda";
  seed: number;
  deterministic_algorithms?: boolean;
  preprocessing: {
    image_size: number;
    normalize_mean?: [number, number, number];
    normalize_std?: [number, number, number];
    interpolation?: "bilinear" | "bicubic" | "nearest";
    augmentation?: {
      horizontal_flip_p: number;
      rotation_degrees: number;
      color_jitter_brightness: number;
      color_jitter_contrast: number;
      color_jitter_saturation: number;
      random_resized_crop_scale_min: number;
      random_resized_crop_enabled?: boolean;
      label_safety_confirmed?: boolean;
    };
  };
  splits: {
    train_ratio: number;
    val_ratio: number;
    test_ratio: number;
    seed: number;
    stratify?: boolean;
    group_duplicates?: boolean;
    strategy?: "stratified" | "group" | "time" | "source_split";
    group_by?: "filename_prefix" | "source_split" | "duplicate" | "explicit";
    group_manifest?: Record<string, string>;
    group_manifest_csv?: string | null;
  };
  class_names?: string[];
  dataset_fingerprint?: string | null;
}

/** POST /api/runs/image response. */
export interface ImageRunAccepted {
  run_id: string;
  status: string;
  status_url: string;
}

export interface ImagePerClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

/** Recorded evaluation at ModelVersion.metrics_json["image"]. */
export interface ImageEvaluationSummary {
  schema_version: number;
  evaluated_on: "val" | "test";
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_precision: number;
  weighted_recall: number;
  weighted_f1: number;
  loss: number | null;
  sample_count: number;
  balanced_accuracy?: number | null;
  matthews_correlation?: number | null;
  cohen_kappa?: number | null;
  top_3_accuracy?: number | null;
  brier_score?: number | null;
  expected_calibration_error?: number | null;
  selection_split?: "train" | "val" | "test" | null;
  evaluation_is_selection_split?: boolean;
  roc_auc: number | null;
  pr_auc: number | null;
  roc_curve: Array<{ x: number; y: number }>;
  pr_curve: Array<{ x: number; y: number }>;
  per_class: Record<string, ImagePerClassMetrics>;
  confusion_matrix: number[][];
  class_names: string[];
}

export interface ModelRegistryPage {
  items: ModelRegistryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  has_more: boolean;
}

/** Safe fields used from GET /api/artifacts/{session_id}; file_path is intentionally omitted. */
export interface SessionArtifact {
  id: string;
  session_id: string;
  artifact_type: string;
  formats?: Array<"pdf" | "html">;
  created_at?: string | null;
  /** The AI value is retained only when reading historical artifact metadata. */
  report_mode?: "standard" | "ai" | null;
  report_type?: string | null;
  generator?: string | null;
  /** Same vocabulary as ReportGenerationResponse.status (Gate 5). */
  generation_status?: "success" | "html_only" | "failed" | null;
  run_id?: string | null;
  download_filenames?: Record<string, string>;
  /** Present for targetless artifacts and their run-scoped deliverables; these are not supervised ModelVersions. */
  artifact_kind?: "fitted_model" | "fitted_dataset_results" | "legacy_combined_targetless" | "clustering_report" | "clustering_reproduction_notebook" | "anomaly_report" | "anomaly_reproduction_notebook" | "dimensionality_reduction_report" | "dimensionality_reduction_reproduction_notebook" | null;
  composition_stage?: "dimensionality_reduction" | "clustering" | null;
  task_type?: string | null;
  operation_kind?: string | null;
  estimator_id?: string | null;
  feature_schema?: Record<string, string>;
  feature_schema_truncated?: boolean;
  owner_id?: string | null;
  prepared_feature_names?: string[];
  prepared_feature_count?: number | null;
  output_feature_names?: string[];
  output_feature_count?: number | null;
  capabilities?: { fit_transform?: boolean; transform?: boolean; inverse_transform?: boolean };
  supported_operations?: string[];
  new_row_operations?: string[];
  training_operations?: string[];
  output_semantics?: Record<string, string>;
  anomaly_output_contract?: Record<string, unknown>;
  effective_parameters?: Record<string, unknown>;
  anomaly_summary?: Record<string, unknown>;
  dimensionality_reduction_summary?: Record<string, unknown>;
  inverse_transform_available?: boolean;
  output_scope?: "fitted_rows" | "new_rows" | null;
  source_row_scope?: string | null;
  source_row_id_kind?: string | null;
  source_row_count?: number | null;
  source_row_mapping_sha256?: string | null;
  artifact_format_version?: number | null;
  manifest_schema_version?: number | null;
  dependency_versions?: Record<string, string>;
  dependency_compatibility?: "verified" | "unverified" | "incompatible" | "unsupported" | null;
  compatibility_message?: string | null;
  related_artifact_id?: string | null;
}

export interface TargetlessClusterAssignmentResponse {
  operation: "cluster_assignment";
  estimator_id: string;
  records: Array<{ row_index: number; cluster_id: number }>;
}

export interface TargetlessFittedRowsPage {
  operation: "fitted_dataset_results";
  output_scope: "fitted_rows";
  source_row_scope: string;
  offset: number;
  limit: number;
  total: number;
  items: Array<{ row_index: number; source_row_id: unknown; cluster_id: number }>;
}

export interface AnomalyResultsPage {
  operation: "anomaly_results";
  output_scope: "fitted_rows";
  source_row_scope: string;
  offset: number;
  limit: number;
  total: number;
  label_filter: "all" | "inlier" | "anomaly";
  order: "source_order" | "most_anomalous";
  raw_score_method: string;
  raw_score_direction: string;
  normalized_score_direction: "higher_is_more_anomalous";
  threshold: Record<string, unknown>;
  items: Array<{
    row_index: number;
    source_row_id: unknown;
    model_label: -1 | 1;
    normalized_label: "inlier" | "anomaly";
    raw_score: number;
    raw_score_method: string;
    raw_score_direction: string;
    anomaly_score: number;
    threshold_classification: "inlier" | "anomaly" | null;
  }>;
}

export interface AnomalyScoreResponse {
  operation: "anomaly_score";
  estimator_id: string;
  result_scope: "new_rows";
  normalized_score_direction: "higher_is_more_anomalous";
  threshold: Record<string, unknown>;
  records: Array<{
    row_index: number;
    model_label: -1 | 1;
    normalized_label: "inlier" | "anomaly";
    raw_score: number;
    raw_score_method: "score_samples" | "decision_function";
    raw_score_direction: string;
    anomaly_score: number;
  }>;
}

export interface AnomalyVisualizationResponse {
  session_id: string;
  run_id: string;
  estimator_id: string;
  row_count: number;
  sample_count: number;
  sampled: boolean;
  source_row_scope: string;
  features: string[];
  x: string | null;
  y: string | null;
  fitted_row_outputs_available: boolean;
  model_score_method: string | null;
  model_score_direction: string | null;
  normalized_score_direction: "higher_is_more_anomalous";
  threshold: Record<string, unknown>;
  distribution: Record<string, number>;
  anomaly_percentage: number | null;
  score_quantiles: Record<string, number>;
  score_histogram: Array<{ start: number; end: number; count: number }>;
  top_anomalies: Array<{ row_index: number; source_row_id: unknown; normalized_label: "inlier" | "anomaly"; anomaly_score: number; x_value: number | null; y_value: number | null }>;
  data: Array<{ row_index: number; source_row_id: unknown; normalized_label: "inlier" | "anomaly"; anomaly_score: number; x_value: number | null; y_value: number | null }>;
  external_evaluation: Record<string, unknown> | null;
  limitations: string[];
}

export interface ClusteringVisualizationResponse {
  session_id: string;
  run_id: string;
  estimator_id: string;
  x: string;
  y: string;
  row_count: number;
  sample_count: number;
  sampled: boolean;
  source_row_scope: string;
  features: string[];
  cluster_summary: Record<string, unknown>;
  center_dimensions: string[];
  centers: Array<{ cluster_id: number; coordinates: Record<string, number> }>;
  centers_truncated: boolean;
  data: Array<{ row_index: number; source_row_id: string | number | boolean | null; cluster_id: number; x: number; y: number }>;
  limitations: string[];
}

/** Persisted event shape returned by the run history endpoint and embedded in SSE data. */
export interface RunEventRead {
  id: string;
  run_id: string;
  sequence: number;
  event_type: string;
  step: string | null;
  progress_percent: number;
  message: string | null;
  payload: Record<string, unknown>;
  created_at: string;
}

/** Cursor page returned by GET /api/runs/{run_id}/events/history. */
export interface RunEventHistoryPage {
  items: RunEventRead[];
  next_cursor: string | null;
  has_more: boolean;
}

/** Response returned by POST /api/runs/{run_id}/cancel. */
export interface RunCancellationResponse {
  run_id: string;
  status: string;
  event_sequence: number;
  cancellation_requested: boolean;
  message: string;
}

export interface PredictRequest {
  records: Array<Record<string, unknown>>;
}

export interface PredictResponse {
  predictions: Array<string | number | boolean>;
  probabilities?: number[][] | null;
  class_labels?: Array<string | number | boolean> | null;
  confidences?: number[] | null;
  model_version_id: string;
  model_name: string;
}

/** Image Playground (POST /api/predict/image/{modelVersionId}/single|batch). */
export interface ImagePredictionItem {
  index: number;
  filename: string;
  status: "success" | "error";
  predicted_class: string | null;
  confidence: number | null;
  probabilities: Array<{ class_name: string; probability: number }>;
  error: string | null;
}

export interface ImagePredictionResponse {
  model_version_id: string;
  model_name: string | null;
  model_version: number;
  architecture: string;
  class_names: string[];
  total_images: number;
  successful_images: number;
  failed_images: number;
  predictions: ImagePredictionItem[];
  history_id: string | null;
  duration_ms: number;
}

export interface ImageModelOption {
  model_version_id: string;
  model_name: string | null;
  version: number;
  lifecycle_status: string;
  architecture: string;
  class_names: string[];
  session_id: string;
  dataset_name: string | null;
  accuracy: number | null;
  macro_f1: number | null;
  artifact_available: boolean;
}

export interface ApiErrorBody {
  detail?: string | Record<string, unknown> | unknown[];
  error?: {
    code: string;
    message: string;
  };
}
