/** API response shapes verified against the current FastAPI/Pydantic schemas. */
export interface UserRead {
  id: string;
  email: string;
  is_active: boolean;
  push_subscription: Record<string, unknown> | null;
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
}

export interface RegisterResponse {
  message: string;
}

/** Compact item returned by GET /api/sessions and included in SessionRead. */
export interface SessionListItem {
  id: string;
  name: string;
  source_type?: string;
  status: string;
  target_column: string | null;
  task_type: string | null;
  archived_at?: string | null;
  created_at: string;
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
  updated_at?: string;
  dataset_meta?: Record<string, unknown>;
}

export interface DashboardActivityItem {
  id: string;
  kind: "dataset" | "run" | "model";
  title: string;
  detail: string;
  created_at: string;
}

export interface DashboardRecentRun {
  id: string;
  session_id: string;
  session_name: string;
  status: string;
  progress_percent: number;
  created_at: string;
  updated_at: string;
}

export interface DashboardSummary {
  datasets_total: number;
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
  preprocessing?: PreprocessingConfig;
  model_selection?: ModelSelection[];
  cv_folds?: number;
  cv_scoring?: CvScoring;
  tuning_enabled?: boolean;
  tuning_trials?: number;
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
}

export type ModelSelection =
  | "LogisticRegression"
  | "LinearRegression"
  | "Ridge"
  | "DecisionTree"
  | "RandomForest"
  | "HistGradientBoosting"
  | "GradientBoosting";

export type CvScoring = "Accuracy" | "F1_Weighted" | "F1_Macro" | "R2" | "RMSE" | "MAE";

export interface FeatureSelectionConfig {
  method:
    | "variance_filter"
    | "correlation_filter"
    | "mutual_information"
    | "univariate_test"
    | "extra_trees";
  threshold?: number;
  top_k?: number;
  min_features?: number;
  n_estimators?: number;
}

export interface ChatRequest {
  message: string;
  mode?: "simple" | "advanced";
  analysis_options?: AnalysisOptions;
  report_mode?: "standard" | "ai";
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
  report_mode: "standard" | "ai";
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

export type ExecutionOrigin = "standard_manual" | "standard_ai_assisted" | "agent";

export interface EffectiveConfigurationSnapshot {
  execution_id: string;
  validated_at: string;
  configuration: ExecutionConfiguration;
  execution_provider: ProviderAttribution | null;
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
  status: string;
  progress_percent: number;
  task_type: string | null;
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
  experiment_id: string;
  experiment_name: string | null;
  experiment_created_at: string;
  run_id: string;
  session_id: string;
  dataset_name: string | null;
  task_type: "classification" | "regression" | null;
  target_column: string | null;
  created_at: string;
  metrics: Record<string, unknown>;
  version_count: number;
  artifact_available: boolean;
  bundle_format_version: number | null;
}

export interface ModelRegistryDetail extends ModelRegistryItem {
  feature_schema: Record<string, string>;
  feature_metadata?: Record<string, { logical_type: "date_like" }>;
  training_configuration: Record<string, unknown>;
  hyperparameters: Record<string, unknown>;
  versions: ModelRegistryItem[];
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
  report_mode?: "standard" | "ai" | null;
  report_type?: string | null;
  generator?: string | null;
  generation_status?: string | null;
  run_id?: string | null;
  download_filenames?: Record<string, string>;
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

export interface ApiErrorBody {
  detail?: string | Record<string, unknown> | unknown[];
  error?: {
    code: string;
    message: string;
  };
}
