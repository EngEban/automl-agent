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

/** Persisted conversation item returned by GET /api/chat/{session_id}/messages. */
export interface AgentMessageRead {
  id: string;
  role: string;
  content: string;
  tool_calls?: Record<string, unknown> | null;
  tool_results?: Record<string, unknown> | null;
  created_at: string;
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
  event_sequence: number;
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
  predictions: Array<string | number>;
  probabilities: number[][] | null;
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
