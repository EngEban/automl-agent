"use client";

import dynamic from "next/dynamic";
import { isRecord, dateTimeLabel } from "../../lib/shared.ts";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowUpRight, Download, FileCode2, FileSpreadsheet, FileText } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { Modal } from "@/components/ui/modal";
import { useAuth } from "@/features/auth/auth-provider";
import { getAgentRun, getAgentSession, listAgentSessions } from "@/features/agent-workspace/agent-api";
import { DatasetPicker } from "@/features/datasets/dataset-picker";
import { isTerminalRunStatus, shouldAcceptRunSnapshot } from "@/features/agent-workspace/run-state";
import {
  downloadSessionArtifact,
  downloadSessionArtifactById,
  exportPortableNotebook,
  listRunModelVersions,
  listSessionArtifacts,
  listSessionModelVersions,
} from "@/features/results/results-api";
import type { DownloadableArtifactType, NotebookEnvironment } from "@/features/results/results-api";
import {
  NOTEBOOK_PROVIDERS,
  notebookExportNotice,
} from "@/features/results/notebook-export-state";
const NotebookHandoffPanel = dynamic(() => import("@/features/results/notebook-handoff-panel").then((m) => m.NotebookHandoffPanel), { loading: () => <Skeleton /> });
const ImageResultsPanel = dynamic(() => import("@/features/image/image-panels").then((m) => m.ImageResultsPanel), { loading: () => <Skeleton /> });
import { sessionModality } from "@/features/image/image-state";
import {
  evaluationMetricBars,
  latestArtifactsForRun,
  metricPresentation,
  readEvaluation,
  readFeatureSelectionExecution,
  sessionLevelArtifactsForRun,
  unassociatedSessionArtifacts,
} from "@/features/results/results-state";
import { modelVersionDetailHref } from "@/features/models/model-registry-state";
const ResultsVisualizationWorkspace = dynamic(() => import("@/features/results/visualization/results-visualization-workspace").then((m) => m.ResultsVisualizationWorkspace), { loading: () => <Skeleton /> });
const ClusteringRunResults = dynamic(() => import("@/features/results/clustering-run-results").then((m) => m.ClusteringRunResults), { loading: () => <Skeleton /> });
const AnomalyRunResults = dynamic(() => import("@/features/results/anomaly-run-results").then((m) => m.AnomalyRunResults), { loading: () => <Skeleton /> });
const DimensionalityReductionRunResults = dynamic(() => import("@/features/results/dimensionality-reduction-run-results").then((m) => m.DimensionalityReductionRunResults), { loading: () => <Skeleton /> });
const CompositeRunResults = dynamic(() => import("@/features/results/composite-run-results").then((m) => m.CompositeRunResults), { loading: () => <Skeleton /> });
import { compositeVisualizationRefs } from "@/features/results/composite-workflow-state";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import type {
  AnalysisRunStatus,
  RegisteredModelVersion,
  SessionArtifact,
  SessionDetails,
  SessionListItem,
} from "@/types/api";
import styles from "./results-page.module.css";

const SESSION_PAGE_SIZE = 50;
const RESULT_IMAGE = "/images/automl-agent-illustrations/04-results-analytics.webp";
const EMPTY_MODELS: RegisteredModelVersion[] = [];
const EMPTY_METRICS: Record<string, unknown> = {};
const RESULT_READY_STATUSES = new Set(["succeeded", "partially_completed"]);
const METRIC_DIRECTIONS: Record<string, "higher" | "lower"> = {
  Accuracy: "higher",
  F1_Weighted: "higher",
  F1_Macro: "higher",
  R2: "higher",
  MAE: "lower",
  MSE: "lower",
  RMSE: "lower",
};

interface ResultData {
  key: string;
  session: SessionDetails | null;
  sessionError: string;
  run: AnalysisRunStatus | null;
  runError: string;
  models: RegisteredModelVersion[];
  modelsTruncated?: boolean;
  modelsError: string;
  artifacts: SessionArtifact[];
  artifactsError: string;
}

interface ComparisonRow {
  model: string;
  values: Record<string, number>;
  originalIndex: number;
}

const DOWNLOADABLE_ARTIFACTS: Record<string, {
  label: string;
  fileName: string;
  downloadType: DownloadableArtifactType;
  icon: typeof FileCode2;
}> = {
  notebook: { label: "Jupyter notebook", fileName: "analysis_pipeline.ipynb", downloadType: "notebook", icon: FileCode2 },
  cleaned_data: { label: "Cleaned dataset", fileName: "cleaned_data.csv", downloadType: "cleaned_data", icon: FileSpreadsheet },
};

function selectionKey(sessionId: string | null, runId: string | null, generation: number): string {
  return JSON.stringify([sessionId ?? "", runId ?? "", generation]);
}

function agentWorkspaceHref(sessionId: string, runId?: string | null, intent?: "generate_report"): string {
  const query = new URLSearchParams({ session_id: sessionId });
  if (runId) query.set("run_id", runId);
  if (intent) query.set("intent", intent);
  return `/workspace/agent?${query.toString()}`;
}


function recordOf(value: unknown): Record<string, unknown> {
  return isRecord(value) ? value : {};
}

function finiteNumbers(value: unknown): Record<string, number> {
  if (!isRecord(value)) return {};
  return Object.fromEntries(
    Object.entries(value).filter((entry): entry is [string, number] =>
      typeof entry[1] === "number" && Number.isFinite(entry[1]),
    ),
  );
}

function readComparisonRows(metrics: Record<string, unknown>): ComparisonRow[] {
  if (!Array.isArray(metrics.results)) return [];
  return metrics.results.flatMap((item, originalIndex) => {
    if (!isRecord(item) || typeof item.model !== "string") return [];
    return [{ model: item.model, values: finiteNumbers(item), originalIndex }];
  });
}

function safeErrorMessage(error: unknown, resource: "session" | "run" | "models" | "artifacts"): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return "The request took too long. Check your connection and try again.";
  if (error instanceof ApiError) {
    if (error.status === 404) return resource === "run"
      ? "This run is unavailable to your account."
      : resource === "session"
        ? "This session is unavailable to your account."
        : resource === "artifacts"
          ? "Artifact information is unavailable for this session."
          : "Registered model results are unavailable for this session.";
    if (error.status >= 500) return "The service is temporarily unavailable. Please try again shortly.";
  }
  if (error instanceof ApiNetworkError) return error.message;
  return resource === "run"
    ? "The selected run could not be verified."
    : resource === "session"
      ? "Session details could not be loaded."
      : resource === "artifacts"
        ? "Available artifacts could not be loaded."
        : "Model results could not be loaded.";
}

function isAuthorizationError(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 401);
}

const dateLabel = dateTimeLabel;

function metricLabel(metric: string): string {
  const names: Record<string, string> = {
    F1_Weighted: "F1 weighted",
    F1_Macro: "F1 macro",
    R2: "R²",
  };
  return names[metric] ?? metric.replaceAll("_", " ");
}

function metricValueLabel(metric: string, value: number): string {
  if (["Accuracy", "F1_Weighted", "F1_Macro"].includes(metric) && value >= 0 && value <= 1) {
    return `${(value * 100).toLocaleString(undefined, { maximumFractionDigits: 1 })}%`;
  }
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 4 }).format(value);
}

function statusTone(status: string): "neutral" | "blue" | "green" | "amber" | "red" {
  if (["succeeded", "trained", "reported", "production"].includes(status)) return "green";
  if (["queued", "running", "candidate"].includes(status)) return "blue";
  if (["partially_completed", "awaiting_input", "awaiting_approval", "cancelling"].includes(status)) return "amber";
  if (["failed", "cancelled", "archived"].includes(status)) return status === "failed" ? "red" : "neutral";
  return "neutral";
}

function commonComparisonMetrics(rows: ComparisonRow[]): string[] {
  if (rows.length === 0) return [];
  return Object.keys(rows[0].values).filter((key) =>
    key !== "model"
    && key in METRIC_DIRECTIONS
    && rows.every((row) => typeof row.values[key] === "number" && Number.isFinite(row.values[key])),
  );
}

function sortComparisonRows(rows: ComparisonRow[], metric: string): ComparisonRow[] {
  const direction = METRIC_DIRECTIONS[metric];
  if (!direction) return rows;
  return [...rows].sort((left, right) => {
    const delta = left.values[metric] - right.values[metric];
    return (direction === "higher" ? -delta : delta) || left.originalIndex - right.originalIndex;
  });
}

function SessionSkeleton() {
  return <div className="results-loading-card"><Skeleton /><Skeleton /><Skeleton /></div>;
}

function RunStatusCard({ run, sessionId, runError }: {
  run: AnalysisRunStatus | null;
  sessionId: string;
  runError: string;
}) {
  if (runError) {
    return <Alert tone="warning" title="Run status unavailable">
      {runError} Session results remain available separately when returned by the model registry.
    </Alert>;
  }
  if (!run) return null;
  const isReady = RESULT_READY_STATUSES.has(run.status);
  const tone = run.status === "failed" ? "error" : isReady ? (run.status === "partially_completed" ? "warning" : "success") : "info";
  const message = run.message || (isReady
    ? "The backend marked this run as complete."
      : isTerminalRunStatus(run.status)
      ? "This run did not complete with final results."
      : "Final results are not available until this run reaches a terminal state.");

  return (
    <Card className="results-run-card">
      <div className="results-run-heading">
        <div><span className="section-overline">SELECTED RUN</span><h2>Run lifecycle</h2></div>
        <Badge tone={statusTone(run.status)}>{run.status}</Badge>
      </div>
      <dl className="results-run-meta">
        <div><dt>Run ID</dt><dd><code>{run.id}</code></dd></div>
        <div><dt>Created</dt><dd>{dateLabel(run.created_at)}</dd></div>
        {run.finished_at && <div><dt>Finished</dt><dd>{dateLabel(run.finished_at)}</dd></div>}
        {run.current_step && <div><dt>Current step</dt><dd>{run.current_step}</dd></div>}
      </dl>
      <Alert tone={tone} title={`Run status: ${run.status}`}>{message}</Alert>
      {!isReady && (
        <Link className="button button-outline results-return-link" href={agentWorkspaceHref(sessionId, run?.id)}>
          Return to Agent Workspace <ArrowUpRight size={14} aria-hidden="true" />
        </Link>
      )}
    </Card>
  );
}

function ModelDetails({ model, session }: { model: RegisteredModelVersion; session: SessionDetails }) {
  const metrics = model.metrics ?? {};
  const evaluation = readEvaluation(metrics);
  const rows = readComparisonRows(metrics);
  const selectionMetric = typeof metrics.selection_metric === "string" ? metrics.selection_metric : null;
  const score = typeof metrics.cv_selection_score === "number" && Number.isFinite(metrics.cv_selection_score)
    ? metrics.cv_selection_score
    : typeof metrics.best_score === "number" && Number.isFinite(metrics.best_score)
      ? metrics.best_score
      : null;

  return (
    <div className="results-model-detail">
      <dl className="results-detail-list">
        <div><dt>Model name</dt><dd>{model.model_name}</dd></div>
        <div><dt>Model version</dt><dd>{model.version}</dd></div>
        <div><dt>Model ID</dt><dd><code>{model.id}</code></dd></div>
        <div><dt>Registry status</dt><dd><Badge tone={statusTone(model.status)}>{model.status}</Badge></dd></div>
        {session.task_type && <div><dt>Task type</dt><dd>{session.task_type}</dd></div>}
        {session.target_column && <div><dt>Target column</dt><dd>{session.target_column}</dd></div>}
        {model.experiment_name && <div><dt>Experiment</dt><dd>{model.experiment_name}</dd></div>}
        {model.experiment_id && <div><dt>Experiment ID</dt><dd><code>{model.experiment_id}</code></dd></div>}
        {model.run_id && <div><dt>Associated run</dt><dd><code>{model.run_id}</code></dd></div>}
        {selectionMetric && <div><dt>Selection metric</dt><dd>{metricLabel(selectionMetric)}</dd></div>}
        {score !== null && selectionMetric && <div><dt>Cross-validation score</dt><dd>{metricValueLabel(selectionMetric, score)}</dd></div>}
        {evaluation.available && evaluation.testRows !== null && <div><dt>Holdout rows</dt><dd>{evaluation.testRows.toLocaleString()}</dd></div>}
        <div><dt>Compared candidates</dt><dd>{rows.length > 0 ? rows.length.toLocaleString() : "Not returned"}</dd></div>
      </dl>
      {evaluation.available && Object.keys(evaluation.metrics).length > 0 && (
        <div className="results-detail-metrics">
          <h3>Backend-reported holdout metrics</h3>
          <ul>{Object.entries(evaluation.metrics).map(([name, value]) => <li key={name}><span>{metricLabel(name)}</span><strong>{metricValueLabel(name, value)}</strong></li>)}</ul>
        </div>
      )}
      <p className="results-detail-note">Registry details include the stored training configuration and hyperparameters when available. Artifact paths are never exposed.</p>
      <Link className="button button-outline" href={modelVersionDetailHref(model.id)}>Open full registry details <ArrowUpRight size={14} aria-hidden="true" /></Link>
    </div>
  );
}

function EvaluationSection({ taskType, evaluation }: { taskType: string | null; evaluation: ReturnType<typeof readEvaluation> }) {
  if (!evaluation.available) {
    return (
      <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">GENERALIZATION</span><h2>Independent holdout evaluation</h2></div></div>
        <p className="results-unavailable-copy">No structured holdout metrics were returned for this model version.</p>
      </Card>
    );
  }

  const classification = taskType === "classification";
  const regression = taskType === "regression";
  const metricBars = evaluationMetricBars(taskType, evaluation.metrics);
  return (
    <Card className="results-section-card">
      <div className="results-section-heading">
        <div><span className="section-overline">GENERALIZATION</span><h2>Independent holdout evaluation</h2></div>
        <span className="results-section-caption">
          {evaluation.testRows !== null ? `${evaluation.testRows.toLocaleString()} test rows` : "Holdout metrics"}
          {evaluation.method ? ` · ${evaluation.method.replaceAll("_", " ")}` : ""}
        </span>
      </div>
      <ul className="results-metric-grid">
        {Object.entries(evaluation.metrics).map(([name, value]) => {
          const presentation = metricPresentation(taskType, name, value);
          return (
            <li className="results-metric-card" key={name}>
              <span>{metricLabel(name)}</span>
              <strong>{metricValueLabel(name, value)}</strong>
              {presentation.guidance && <small>{presentation.guidance}</small>}
            </li>
          );
        })}
      </ul>
      <ul className="results-metric-chart" aria-label="Evaluation metric visualization">
        {metricBars.map((metric) => (
          <li className={`results-metric-chart-item results-metric-chart-${metric.color}`} key={metric.name}>
            <div className="results-metric-chart-track" aria-hidden="true">
              <span className="results-metric-chart-bar" style={{ height: `${metric.fraction * 100}%` }} />
            </div>
            <div className="results-metric-chart-label">
              <span>{metricLabel(metric.name)}</span>
              <strong>{metricValueLabel(metric.name, metric.value)}</strong>
            </div>
          </li>
        ))}
      </ul>
      {metricBars.length > 0 && !classification && <p className="results-evaluation-note results-chart-note">Bar length shows relative magnitude only; metric direction is shown on each metric card.</p>}
      {classification && evaluation.perClass.length > 0 && (
        <div className="results-per-class">
          <h3>Per-class holdout metrics</h3>
          <table>
            <thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Support</th></tr></thead>
            <tbody>
              {evaluation.perClass.map((row) => (
                <tr key={row.label}>
                  <th scope="row">{row.label}</th>
                  <td>{(row.precision * 100).toFixed(1)}%</td>
                  <td>{(row.recall * 100).toFixed(1)}%</td>
                  <td>{(row.f1 * 100).toFixed(1)}%</td>
                  <td>{row.support.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {classification && evaluation.confusion && (
        <div className="results-confusion">
          <h3>Confusion matrix (rows: actual, columns: predicted)</h3>
          <table>
            <thead>
              <tr><th scope="col">Actual \ Predicted</th>{evaluation.confusion.labels.map((label) => <th key={label} scope="col">{label}</th>)}</tr>
            </thead>
            <tbody>
              {evaluation.confusion.matrix.map((row, index) => (
                <tr key={evaluation.confusion!.labels[index]}>
                  <th scope="row">{evaluation.confusion!.labels[index]}</th>
                  {row.map((cell, cellIndex) => <td key={cellIndex}>{cell.toLocaleString()}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {classification && evaluation.perClass.length === 0 && <p className="results-evaluation-note">Per-class metrics and confusion-matrix values were not included for this model version.</p>}
      {regression && <p className="results-evaluation-note">The backend returns aggregate regression metrics here. Actual-versus-predicted samples and residual values are not included in this API response.</p>}
      {!classification && !regression && <p className="results-evaluation-note">Task-specific charts are hidden because the session does not identify a classification or regression task.</p>}
    </Card>
  );
}

function FeatureSelectionSection({ metrics }: { metrics: Record<string, unknown> }) {
  const autoPolicy = readFeatureSelectionExecution(metrics);
  const selection = recordOf(metrics.feature_selection);
  const enabled = selection.enabled === true;
  const selected = Array.isArray(selection.selected_features)
    ? selection.selected_features.filter((item): item is Record<string, unknown> => isRecord(item))
    : [];
  const excluded = Array.isArray(selection.excluded_features)
    ? selection.excluded_features.filter((item): item is Record<string, unknown> => isRecord(item))
    : [];
  const folds = Array.isArray(selection.cross_validation_folds)
    ? selection.cross_validation_folds.filter((item): item is Record<string, unknown> => isRecord(item))
    : [];
  const configuration = recordOf(selection.configuration);
  const foldSets = folds.map((fold) => typeof fold.selected_feature_signature === "string"
    ? fold.selected_feature_signature
    : Array.isArray(fold.selected_feature_names)
      ? fold.selected_feature_names.filter((name): name is string => typeof name === "string").sort().join("\u0000")
      : "");
  const foldVariability = new Set(foldSets).size > 1;

  return (
    <Card className="results-section-card">
      <div className="results-section-heading"><div><span className="section-overline">TRAINING FEATURE SELECTION</span><h2>Selected features</h2></div></div>
      {autoPolicy && (
        <section className="results-auto-policy" aria-label="Feature selection decision">
          <h3>{autoPolicy.source === "advanced_recommendation" ? "Approved recommendation decision" : "Simple Auto selection decision"}</h3>
          <p className="results-selection-summary">
            {autoPolicy.outcome === "selector_applied" ? (
              <>{autoPolicy.source === "advanced_recommendation" ? "Approved" : "Policy selected"} <strong>{autoPolicy.effectiveMethod?.replaceAll("_", " ") ?? "a selector"}</strong> and it was applied to training data.</>
            ) : autoPolicy.outcome === "selector_applied_after_fallback" ? (
              <>The approved selector failed, so the planned fallback <strong>{autoPolicy.effectiveMethod?.replaceAll("_", " ") ?? "selector"}</strong> was applied instead.</>
            ) : autoPolicy.outcome === "baseline_after_selection_failures" ? (
              <>Selector attempts failed and the baseline pipeline was used.</>
            ) : autoPolicy.outcome === "baseline_approved" ? (
              <>The approved recommendation kept the baseline pipeline.</>
            ) : autoPolicy.outcome === "no_selection_required" ? (
              <>The policy kept the baseline pipeline because the dataset did not need feature selection.</>
            ) : autoPolicy.outcome === "opted_out" ? (
              <>Automatic feature selection was turned off at your request; all features were kept.</>
            ) : (
              <>The policy selected the baseline pipeline.</>
            )}
            {autoPolicy.policyRuleId && ` · Policy ${autoPolicy.policyRuleId}`}
            {autoPolicy.policyVersion && ` · Policy version ${autoPolicy.policyVersion}`}
            {autoPolicy.excludedFeatureCount !== null && autoPolicy.outcome.startsWith("selector_applied") && ` · ${autoPolicy.excludedFeatureCount} transformed features excluded`}
            {autoPolicy.outcome.startsWith("selector_applied") && autoPolicy.selectedFeatureCount !== null && ` · ${autoPolicy.selectedFeatureCount} transformed features retained`}
            {autoPolicy.outcome === "baseline_after_selection_failures" && autoPolicy.attempts.filter((attempt) => attempt.status === "selector_failed").length > 0 && ` · ${autoPolicy.attempts.filter((attempt) => attempt.status === "selector_failed").length} selector attempts failed`}
          </p>
          {autoPolicy.decisionReason && <p className="results-selection-note">{autoPolicy.decisionReason}</p>}
          {Object.keys(autoPolicy.parameters).length > 0 && (
            <dl className="results-selection-config">{Object.entries(autoPolicy.parameters).map(([key, value]) => (
              <div key={key}><dt>{key.replaceAll("_", " ")}</dt><dd>{String(value)}</dd></div>
            ))}</dl>
          )}
          {autoPolicy.datasetFingerprint && <p className="results-selection-note">Dataset fingerprint: {autoPolicy.datasetFingerprint.slice(0, 16)}…</p>}
          {autoPolicy.attempts.some((attempt) => attempt.status === "selector_failed") && (
            <ul className="results-auto-policy-attempts">
              {autoPolicy.attempts.filter((attempt) => attempt.status === "selector_failed").map((attempt, index) => (
                <li key={`${attempt.method}-${index}`}>
                  <strong>{attempt.method.replaceAll("_", " ")}</strong>
                  <span>{attempt.failureReason ?? "The selector could not complete safely."}</span>
                </li>
              ))}
            </ul>
          )}
          {autoPolicy.outcome.startsWith("selector_applied") && autoPolicy.featureMappingAvailable && autoPolicy.selectedOriginalFeatureNames.length > 0 && (
            <p className="results-selection-note">
              Selected source features: {autoPolicy.selectedOriginalFeatureNames.slice(0, 15).join(", ")}
              {autoPolicy.selectedOriginalFeatureNames.length > 15 ? `, and ${autoPolicy.selectedOriginalFeatureNames.length - 15} more` : ""}.
            </p>
          )}
        </section>
      )}
      {!enabled ? (
        <p className="results-unavailable-copy">{autoPolicy ? "No selector was used in the final model." : selection.enabled === false ? "Feature selection was disabled for this run." : "No feature-selection result was recorded for this model version."}</p>
      ) : (
        <>
          <p className="results-selection-summary">
            <strong>{typeof selection.method === "string" ? selection.method.replaceAll("_", " ") : "Configured method"}</strong>
            {typeof selection.original_source_features === "number" && ` · ${selection.original_source_features} original source features`}
            {typeof selection.input_features === "number" && ` · ${selection.input_features} transformed inputs`}
            {typeof selection.retained_features === "number" && ` · ${selection.retained_features} retained`}
            {typeof selection.fit_rows === "number" && ` · fitted on ${selection.fit_rows.toLocaleString()} training rows`}
          </p>
          <p className="results-selection-note">Selector scores and retained features describe training-only fitting. Holdout metrics are evaluated separately; permutation importance is a separate post-training analysis.</p>
          <p className="results-selection-note">Scores are specific to the selected method and should not be compared across different selector methods.</p>
          {Object.keys(configuration).length > 0 && (
            <dl className="results-selection-config">{Object.entries(configuration).filter(([, value]) => value !== null).map(([key, value]) => (
              <div key={key}><dt>{key.replaceAll("_", " ")}</dt><dd>{typeof value === "number" || typeof value === "string" ? String(value) : "Recorded"}</dd></div>
            ))}</dl>
          )}
          {folds.length > 0 && <p className="results-selection-note">Cross-validation recorded {folds.length} fold-specific selector fit{folds.length === 1 ? "" : "s"}{foldVariability ? "; retained feature sets differed between folds." : "; retained feature sets were consistent across folds."}</p>}
          {selected.length > 0 ? (
            <div className="results-table-scroll"><table className="results-table">
              <thead><tr><th scope="col">Transformed feature</th><th scope="col">Source feature</th><th scope="col">Training selector score</th><th scope="col">Rank</th></tr></thead>
              <tbody>{selected.map((item, index) => <tr key={`${String(item.name ?? "feature")}-${index}`}>
                <th scope="row">{typeof item.name === "string" ? item.name : "Unnamed feature"}</th>
                <td>{typeof item.source_feature === "string" ? item.source_feature : "Unavailable"}</td>
                <td>{typeof item.score === "number" && Number.isFinite(item.score) ? item.score.toPrecision(5) : "—"}</td>
                <td>{typeof item.rank === "number" && Number.isSafeInteger(item.rank) ? item.rank : "—"}</td>
              </tr>)}</tbody>
            </table></div>
          ) : <p className="results-unavailable-copy">The selector ran, but selected feature details were not returned.</p>}
          {typeof selection.selected_feature_names_truncated === "number" && selection.selected_feature_names_truncated > 0 && (
            <p className="results-selection-note">Showing the first 300 selected transformed features; {selection.selected_feature_names_truncated.toLocaleString()} more names were omitted from the metadata for size.</p>
          )}
          {excluded.length > 0 && (
            <details className="results-selection-excluded">
              <summary>Excluded features ({excluded.length + (typeof selection.excluded_features_truncated === "number" ? selection.excluded_features_truncated : 0)})</summary>
              <ul>{excluded.slice(0, 30).map((item, index) => <li key={`${String(item.name ?? "feature")}-${index}`}><strong>{typeof item.name === "string" ? item.name : "Unnamed feature"}</strong><span>{typeof item.reason === "string" ? item.reason : "Excluded by fitted preprocessing or selector."}</span></li>)}</ul>
              {(excluded.length > 30 || (typeof selection.excluded_features_truncated === "number" && selection.excluded_features_truncated > 0)) && <p className="results-unavailable-copy">Showing up to 30 exclusions from the recorded details.</p>}
            </details>
          )}
        </>
      )}
    </Card>
  );
}

export function ResultsPage({
  initialSessionId,
  initialRunId,
  selectionError,
  onContextChange,
  embedded = false,
}: {
  initialSessionId: string | null;
  initialRunId: string | null;
  selectionError: string;
  onContextChange: (sessionId: string | null, runId: string | null) => void;
  embedded?: boolean;
}) {
  const { accessToken, logout } = useAuth();
  const [selectedSessionId, setSelectedSessionId] = useState(initialSessionId);
  const selectedRunId = initialRunId;
  const [selectionErrorMessage, setSelectionErrorMessage] = useState(selectionError);
  const [sessions, setSessions] = useState<SessionListItem[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(true);
  const [sessionsError, setSessionsError] = useState("");
  const [sessionReloadVersion, setSessionReloadVersion] = useState(0);
  const [resultData, setResultData] = useState<ResultData | null>(null);
  const [reloadGeneration, setReloadGeneration] = useState(0);
  const [modelSearch, setModelSearch] = useState("");
  const [modelStatusFilter, setModelStatusFilter] = useState("");
  const [manualSortMetric, setManualSortMetric] = useState<string | null>(null);
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const [detailModelId, setDetailModelId] = useState<string | null>(null);
  const [downloadingArtifact, setDownloadingArtifact] = useState("");
  const [downloadError, setDownloadError] = useState("");
  const [downloadNotice, setDownloadNotice] = useState("");

  const replaceResultsUrl = useCallback(onContextChange, [onContextChange]);

  useEffect(() => {
    if (!accessToken) return;
    const controller = new AbortController();
    listAgentSessions(accessToken, SESSION_PAGE_SIZE, 0, controller.signal)
      .then((page) => {
        if (controller.signal.aborted) return;
        setSessions(page);
        setSessionsError("");
        setSessionsLoading(false);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        if (isApiCancelled(error)) {
          setSessionsError("");
          setSessionsLoading(false);
          return;
        }
        if (isAuthorizationError(error)) {
          logout();
          return;
        }
        setSessionsError(safeErrorMessage(error, "session"));
        setSessionsLoading(false);
      });
    return () => controller.abort();
  }, [accessToken, logout, sessionReloadVersion]);

  const currentRequestKey = selectionKey(selectedSessionId, selectedRunId, reloadGeneration);
  useEffect(() => {
    if (!accessToken || selectionErrorMessage || (!selectedSessionId && !selectedRunId)) return;
    if (resultData?.key === currentRequestKey) return;

    const token = accessToken;
    const controller = new AbortController();
    let active = true;
    const requestedSessionId = selectedSessionId;
    const requestedRunId = selectedRunId;

    async function loadResults() {
      let run: AnalysisRunStatus | null = null;
      let runError = "";
      let resolvedSessionId = requestedSessionId;

      if (requestedRunId) {
        try {
          run = await getAgentRun(token, requestedRunId!, controller.signal);
          if (!resolvedSessionId) resolvedSessionId = run.session_id;
          else if (run.session_id !== resolvedSessionId) {
            runError = "The selected run does not belong to the selected session.";
          }
        } catch (error) {
          if (controller.signal.aborted) return;
          if (isApiCancelled(error)) {
            if (active) setResultData({
              key: selectionKey(requestedSessionId, requestedRunId, reloadGeneration),
              session: null,
              sessionError: "",
              run: null,
              runError: "",
              models: [],
              modelsError: "",
              artifacts: [],
              artifactsError: "",
            });
            return;
          }
          if (isAuthorizationError(error)) {
            logout();
            return;
          }
          runError = safeErrorMessage(error, "run");
        }
      }

      if (!resolvedSessionId || runError === "The selected run does not belong to the selected session.") {
        if (!active) return;
        setResultData({
          key: selectionKey(resolvedSessionId, requestedRunId, reloadGeneration),
          session: null,
          sessionError: "",
          run,
          runError,
          models: [],
          modelsError: "",
          artifacts: [],
          artifactsError: "",
        });
        return;
      }

      const sessionId = resolvedSessionId!;
      let session: SessionDetails;
      try {
        session = await getAgentSession(token, sessionId, controller.signal);
      } catch (error) {
        if (controller.signal.aborted) return;
        if (isApiCancelled(error)) {
          if (active) setResultData({
            key: selectionKey(sessionId, requestedRunId, reloadGeneration),
            session: null,
            sessionError: "",
            run,
            runError: "",
            models: [],
            modelsError: "",
            artifacts: [],
            artifactsError: "",
          });
          return;
        }
        if (isAuthorizationError(error)) {
          logout();
          return;
        }
        if (!active) return;
        setResultData({
          key: selectionKey(sessionId, requestedRunId, reloadGeneration),
          session: null,
          sessionError: safeErrorMessage(error, "session"),
          run,
          runError,
          models: [],
          modelsError: "",
          artifacts: [],
          artifactsError: "",
        });
        return;
      }

      const [modelsResult, artifactsResult] = await Promise.allSettled([
        requestedRunId
          ? listRunModelVersions(token, requestedRunId, controller.signal)
          : listSessionModelVersions(token, sessionId, controller.signal),
        listSessionArtifacts(token, sessionId, controller.signal),
      ]);
      if (!active || controller.signal.aborted) return;

      const authorizationFailure = [modelsResult, artifactsResult].find((result) =>
        result.status === "rejected" && isAuthorizationError(result.reason),
      );
      if (authorizationFailure?.status === "rejected") {
        logout();
        return;
      }

      const modelResponse = modelsResult.status === "fulfilled" ? modelsResult.value : [];
      const models = Array.isArray(modelResponse) ? modelResponse : modelResponse.models;
      const modelsTruncated = !Array.isArray(modelResponse) && modelResponse.hasMore;
      const artifacts = artifactsResult.status === "fulfilled" && Array.isArray(artifactsResult.value) ? artifactsResult.value : [];
      const finalKey = selectionKey(sessionId, requestedRunId, reloadGeneration);
      setResultData({
        key: finalKey,
        session,
        sessionError: "",
        run,
        runError,
        models,
        modelsTruncated,
        modelsError: modelsResult.status === "rejected" ? safeErrorMessage(modelsResult.reason, "models") : "",
        artifacts,
        artifactsError: artifactsResult.status === "rejected" ? safeErrorMessage(artifactsResult.reason, "artifacts") : "",
      });
      if (!requestedSessionId) {
        setSelectedSessionId(sessionId);
        replaceResultsUrl(sessionId, requestedRunId);
      }
    }

    void loadResults();
    return () => {
      active = false;
      controller.abort();
    };
  }, [accessToken, currentRequestKey, logout, reloadGeneration, replaceResultsUrl, resultData?.key, selectedRunId, selectedSessionId, selectionErrorMessage]);

  const visibleData = resultData?.key === currentRequestKey ? resultData : null;
  const monitoredRunId = visibleData?.run?.id;
  const monitoredRunStatus = visibleData?.run?.status;
  const monitoredResultKey = visibleData?.key;
  useEffect(() => {
    if (
      !accessToken
      || !monitoredRunId
      || !monitoredRunStatus
      || !monitoredResultKey
      || isTerminalRunStatus(monitoredRunStatus)
    ) return;

    const controller = new AbortController();
    let active = true;
    let requestInFlight = false;
    const refreshRun = async () => {
      if (requestInFlight || document.hidden) return;
      requestInFlight = true;
      try {
        const latest = await getAgentRun(accessToken, monitoredRunId, controller.signal);
        if (!active) return;
        if (isTerminalRunStatus(latest.status)) {
          // Models/artifacts were fetched before completion; reload once
          // so the finished run's outputs appear without a manual retry.
          setReloadGeneration((current) => current + 1);
          return;
        }
        setResultData((current) => {
          if (!current || current.key !== monitoredResultKey || !current.run) return current;
          if (!shouldAcceptRunSnapshot(current.run, latest, current.run.event_sequence)) return current;
          return { ...current, run: latest, runError: "" };
        });
      } catch (error) {
        if (!active || isApiCancelled(error)) return;
        if (isAuthorizationError(error)) {
          logout();
          return;
        }
        setResultData((current) => current?.key === monitoredResultKey
          ? { ...current, runError: safeErrorMessage(error, "run") }
          : current);
      } finally {
        requestInFlight = false;
      }
    };

    void refreshRun();
    const timer = setInterval(() => { void refreshRun(); }, 2500);
    return () => {
      active = false;
      clearInterval(timer);
      controller.abort();
    };
  }, [accessToken, logout, monitoredResultKey, monitoredRunId, monitoredRunStatus]);
  const selectedSession = visibleData?.session ?? null;
  const models = visibleData?.models ?? EMPTY_MODELS;
  const selectedModel = models.find((model) => model.id === activeModelId) ?? models[0] ?? null;
  const modelMetrics = selectedModel?.metrics ?? EMPTY_METRICS;
  const comparisonRows = useMemo(() => readComparisonRows(modelMetrics), [modelMetrics]);
  const commonMetrics = useMemo(() => commonComparisonMetrics(comparisonRows), [comparisonRows]);
  const primaryMetric = typeof modelMetrics.selection_metric === "string"
    ? modelMetrics.selection_metric
    : typeof modelMetrics.metric === "string" ? modelMetrics.metric : "";
  const defaultSortMetric = commonMetrics.includes(primaryMetric) ? primaryMetric : "";
  const activeSortMetric = manualSortMetric ?? defaultSortMetric;
  const filteredComparison = useMemo(() => {
    const query = modelSearch.trim().toLocaleLowerCase();
    const filtered = comparisonRows.filter((row) => !query || row.model.toLocaleLowerCase().includes(query));
    return sortComparisonRows(filtered, activeSortMetric);
  }, [activeSortMetric, comparisonRows, modelSearch]);
  const modelStatuses = useMemo(() => [...new Set(models.map((model) => model.status))].sort(), [models]);
  const filteredModels = useMemo(() => {
    const query = modelSearch.trim().toLocaleLowerCase();
    return models.filter((model) =>
      (!query || model.model_name.toLocaleLowerCase().includes(query) || model.id.toLocaleLowerCase().includes(query))
      && (!modelStatusFilter || model.status === modelStatusFilter),
    );
  }, [modelSearch, modelStatusFilter, models]);
  const selectedEvaluation = useMemo(() => readEvaluation(modelMetrics), [modelMetrics]);
  const artifactsForDisplay = useMemo(
    () => latestArtifactsForRun(visibleData?.artifacts ?? [], selectedRunId)
      .filter((artifact) => artifact.artifact_kind == null
        && (artifact.artifact_type === "notebook" || artifact.artifact_type === "cleaned_data")),
    [selectedRunId, visibleData?.artifacts],
  );
  const targetlessArtifactsForDisplay = useMemo(
    () => latestArtifactsForRun(visibleData?.artifacts ?? [], selectedRunId)
      .filter((artifact) => artifact.artifact_kind != null),
    [selectedRunId, visibleData?.artifacts],
  );
  const sessionLevelArtifacts = useMemo(
    () => {
      const artifacts = visibleData?.artifacts ?? [];
      const unassociated = selectedRunId
        ? visibleData?.run && !visibleData.runError
          ? sessionLevelArtifactsForRun(artifacts, selectedRunId)
          : []
        : unassociatedSessionArtifacts(artifacts);
      return unassociated.filter((artifact) =>
        ["report", "notebook", "cleaned_data", "model"].includes(artifact.artifact_type),
      );
    },
    [selectedRunId, visibleData?.artifacts, visibleData?.run, visibleData?.runError],
  );
  const detailModel = models.find((model) => model.id === detailModelId) ?? null;
  const clusteringRun = visibleData?.run?.targetless_result?.task_type === "clustering" && selectedRunId
    ? {
      runId: selectedRunId,
      featureSchema: (visibleData.artifacts.find((artifact) => artifact.artifact_kind === "fitted_model" && artifact.estimator_id === visibleData.run?.targetless_result?.estimator_id)?.feature_schema ?? {}),
      summary: visibleData.run.targetless_result.clustering_summary ?? {},
    }
    : null;
  const anomalyRun = visibleData?.run?.targetless_result?.task_type === "anomaly_detection" && selectedRunId
    ? { runId: selectedRunId }
    : null;
  const dimensionalityReductionRun = visibleData?.run?.targetless_result?.task_type === "dimensionality_reduction" && selectedRunId
    ? { runId: selectedRunId }
    : null;
  const composition = useMemo(() => compositeVisualizationRefs(visibleData?.run, selectedRunId), [visibleData?.run, selectedRunId]);
  const isLoadingResults = Boolean(
    accessToken && !selectionErrorMessage && (selectedSessionId || selectedRunId) && !visibleData,
  );
  const canShowFinalResults = !selectedRunId
    || Boolean(visibleData?.run && !visibleData.runError && RESULT_READY_STATUSES.has(visibleData.run.status));

  function selectSession(value: string) {
    setSelectionErrorMessage("");
    setActiveModelId(null);
    setDetailModelId(null);
    setModelSearch("");
    setModelStatusFilter("");
    setManualSortMetric(null);
    setResultData(null);
    setDownloadError("");
    setDownloadNotice("");
    replaceResultsUrl(value || null, null);
  }

  function clearRunSelection() {
    setResultData(null);
    replaceResultsUrl(selectedSessionId, null);
  }

  function retrySessions() {
    setSessionsError("");
    setSessionsLoading(true);
    setSessions([]);
    setSessionReloadVersion((current) => current + 1);
  }

  function retryResults() {
    setResultData(null);
    setReloadGeneration((current) => current + 1);
  }

  async function handleDownload(artifact: SessionArtifact, downloadType: DownloadableArtifactType) {
    if (!accessToken || !selectedSession) return;
    const config = DOWNLOADABLE_ARTIFACTS[downloadType];
    if (!config) return;
    const downloadKey = `${artifact.id}:${downloadType}`;
    setDownloadingArtifact(downloadKey);
    setDownloadError("");
    setDownloadNotice("");
    try {
      const file = await downloadSessionArtifact(
        accessToken,
        selectedSession.id,
        config.downloadType,
        undefined,
        selectedRunId ?? undefined,
      );
      const objectUrl = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      const filenameKey = downloadType === "report"
        ? "pdf"
        : downloadType === "report_html" ? "html" : downloadType;
      anchor.download = file.filename
        || artifact.download_filenames?.[filenameKey]
        || config.fileName;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      setDownloadNotice(`${config.label} download started.`);
    } catch (error) {
      if (isApiCancelled(error)) {
        setDownloadError("");
        return;
      }
      if (isAuthorizationError(error)) {
        logout();
        return;
      }
      setDownloadError(error instanceof ApiError && error.status === 404
        ? "This artifact file is no longer available."
        : error instanceof ApiError && error.status === 409
          ? "This targetless artifact failed integrity or environment compatibility checks. Review its compatibility status or retrain it."
        : safeErrorMessage(error, "artifacts"));
    } finally {
      setDownloadingArtifact("");
    }
  }

  async function handleSessionLevelArtifactDownload(
    artifact: SessionArtifact,
    format?: "pdf" | "html",
  ) {
    if (!accessToken || !selectedSession) return;
    const downloadKey = `${artifact.id}:${format ?? artifact.artifact_type}`;
    const artifactLabel = artifact.artifact_type === "report"
      ? `${format?.toUpperCase() ?? "PDF"} report`
      : artifact.artifact_type === "notebook"
        ? "Jupyter notebook"
          : artifact.artifact_type === "cleaned_data"
            ? "Cleaned dataset"
            : artifact.artifact_kind === "fitted_model"
              ? "Targetless fitted model"
              : artifact.artifact_kind === "fitted_dataset_results"
                ? "Targetless fitted-row results"
                : artifact.artifact_kind === "legacy_combined_targetless"
                  ? "Legacy targetless artifact"
                  : "Model artifact";
    setDownloadingArtifact(downloadKey);
    setDownloadError("");
    setDownloadNotice("");
    try {
      const file = await downloadSessionArtifactById(
        accessToken,
        selectedSession.id,
        artifact.id,
        undefined,
        format,
      );
      const objectUrl = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      const fallbackFilename = artifact.artifact_type === "report"
        ? `report.${format ?? "pdf"}`
        : artifact.artifact_type === "notebook"
          ? "analysis_pipeline.ipynb"
          : artifact.artifact_type === "cleaned_data"
            ? "cleaned_data.csv"
            : artifact.artifact_kind === "fitted_model"
              ? "targetless_model.joblib"
              : artifact.artifact_kind === "fitted_dataset_results"
                ? "fitted_dataset_results.joblib"
                : artifact.artifact_kind === "legacy_combined_targetless"
                  ? "targetless_legacy.joblib"
                  : "model.pkl";
      anchor.download = file.filename
        || artifact.download_filenames?.[format ?? artifact.artifact_type]
        || fallbackFilename;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      setDownloadNotice(`${artifactLabel} download started.`);
    } catch (error) {
      if (isApiCancelled(error)) {
        setDownloadError("");
        return;
      }
      if (isAuthorizationError(error)) {
        logout();
        return;
      }
      setDownloadError(error instanceof ApiError && error.status === 404
        ? "This artifact file is no longer available."
        : safeErrorMessage(error, "artifacts"));
    } finally {
      setDownloadingArtifact("");
    }
  }

  async function handleNotebookExport(environment: NotebookEnvironment) {
    if (!accessToken || !selectedSession || !selectedRunId || downloadingArtifact) return;
    const downloadKey = `notebook-export:${environment}`;
    setDownloadingArtifact(downloadKey);
    setDownloadError("");
    setDownloadNotice(
      environment === "download"
        ? "Preparing notebook…"
        : `Preparing notebook for ${NOTEBOOK_PROVIDERS[environment].label}…`,
    );
    try {
      const file = await exportPortableNotebook(
        accessToken,
        selectedSession.id,
        selectedRunId,
        environment,
      );
      const objectUrl = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = file.filename || `melyron-${environment}-notebook.ipynb`;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      if (environment !== "download") {
        window.open(NOTEBOOK_PROVIDERS[environment].url, "_blank", "noopener,noreferrer");
      }
      setDownloadNotice(notebookExportNotice(environment));
    } catch (error) {
      if (isApiCancelled(error)) {
        setDownloadError("");
        return;
      }
      if (isAuthorizationError(error)) {
        logout();
        return;
      }
      setDownloadNotice("");
      setDownloadError(
        error instanceof ApiError && error.status === 422
          ? "Export failed: this run does not have complete saved reproducibility metadata, so a faithful portable notebook cannot be generated."
          : error instanceof ApiError && error.status === 409
            ? "Export failed: wait for this run to finish before exporting its notebook."
            : "Export failed. The notebook could not be prepared; no file was sent to an external provider.",
      );
    } finally {
      setDownloadingArtifact("");
    }
  }

  const runIsPending = Boolean(visibleData?.run && !isTerminalRunStatus(visibleData.run.status));
  const runDidNotSucceed = Boolean(visibleData?.run && ["failed", "cancelled"].includes(visibleData.run.status));
  return (
    <AppShell
      title="Results & Model Insights"
      eyebrow="MODEL EVALUATION"
      description="Review model comparisons, holdout metrics, and available analysis files for your dataset sessions."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Results" }]}
      activeItem="Results & reports"
      homeHref="/workspace"
            embedded={embedded}
    >
      <div className={`results-page ${styles.page}`}>
        {selectionErrorMessage && <Alert tone="error" title="Invalid results link">{selectionErrorMessage}</Alert>}
        {sessionsError && <div className="results-error-row"><Alert tone="error" title="Sessions unavailable">{sessionsError}</Alert><Button variant="outline" onClick={retrySessions}>Retry</Button></div>}

        <Card className="results-selector-card">
          <div className="results-selector-copy"><span className="section-overline">ANALYSIS CONTEXT</span><h2>Select a dataset session</h2><p>Results are loaded only after the backend confirms access to the selected session.</p></div>
          <div className="results-session-select">
            <DatasetPicker
              accessToken={accessToken ?? ""}
              value={selectedSessionId ?? ""}
              selectedSession={selectedSession}
              disabled={!accessToken}
              onChange={(session) => selectSession(session.id)}
              hint="Select an existing session to reuse its saved results and artifacts. Search covers all of your dataset sessions."
            />
          </div>
        </Card>

        {selectedRunId && (
          <div className="results-selected-run-line">
            <span>Run context · <code>{selectedRunId}</code></span>
            <Button type="button" variant="ghost" onClick={clearRunSelection}>Clear run</Button>
          </div>
        )}

        {visibleData?.sessionError && (
          <div className="results-error-row">
            <Alert tone="error" title="Session unavailable">{visibleData.sessionError}</Alert>
            <Button variant="outline" onClick={retryResults}>Retry</Button>
          </div>
        )}
        {visibleData?.runError && <Alert tone="warning" title="Run could not be verified">{visibleData.runError}</Alert>}

        {isLoadingResults ? (
          <div className="results-loading-grid" aria-label="Loading results" role="status"><SessionSkeleton /><SessionSkeleton /><SessionSkeleton /></div>
        ) : visibleData?.session && (
          <>
            {visibleData.run && <RunStatusCard run={visibleData.run} sessionId={visibleData.session.id} runError={visibleData.runError} />}
            {sessionModality(visibleData.session) === "image" && accessToken && (
              <Card className="results-section-card">
                <div className="results-section-heading">
                  <div><span className="section-overline">IMAGE CLASSIFICATION</span><h2>Evaluation results</h2></div>
                  <Badge tone="brand">Image</Badge>
                </div>
                <ImageResultsPanel
                  token={accessToken}
                  sessionId={visibleData.session.id}
                  runId={selectedRunId}
                />
              </Card>
            )}
            {(sessionLevelArtifacts.length > 0 || Boolean(selectedRunId && visibleData.artifactsError))
              && (!selectedRunId || (visibleData.run && !visibleData.runError)) && (
              <Alert tone="info" title="Run-specific model registry">
                Model and Run artifacts below use this exact Run. Session-level artifacts are listed separately and are not attributed to it.
              </Alert>
            )}

            {selectedRunId && visibleData.run && !visibleData.runError && (
              <Card className="results-section-card">
                <div className="results-section-heading"><div><span className="section-overline">SESSION-LEVEL ARTIFACTS</span><h2>Not associated with a specific Run</h2></div></div>
                <p className="results-ranking-note">These files belong to this dataset session and have no verified Run association. They are separate from outputs linked to a specific Run.</p>
                {visibleData.artifactsError ? (
                  <div className="results-error-row"><Alert tone="error" title="Artifact list unavailable">{visibleData.artifactsError}</Alert><Button variant="outline" onClick={retryResults}>Retry</Button></div>
                ) : sessionLevelArtifacts.length === 0 ? (
                  <p className="results-unavailable-copy">No session-level artifacts are available.</p>
                ) : (
                  <ul className="results-artifact-list">
                    {sessionLevelArtifacts.map((artifact) => {
                      const typeLabel = artifact.artifact_type === "report"
                        ? "Historical report"
                        : artifact.artifact_type === "notebook"
                          ? "Jupyter notebook"
                          : artifact.artifact_type === "cleaned_data"
                            ? "Cleaned dataset"
                            : "Model artifact";
                      const formats = artifact.artifact_type === "report" ? artifact.formats ?? [] : [];
                      return (
                        <li key={artifact.id}>
                          <span className="results-artifact-icon">
                            {artifact.artifact_type === "notebook"
                              ? <FileCode2 size={16} aria-hidden="true" />
                              : artifact.artifact_type === "cleaned_data"
                                ? <FileSpreadsheet size={16} aria-hidden="true" />
                                : <FileText size={16} aria-hidden="true" />}
                          </span>
                          <div>
                            <strong>{typeLabel}</strong>
                            <small>
                              {artifact.created_at ? dateLabel(artifact.created_at) : "Historical artifact"}
                              {artifact.artifact_type === "report" && formats.length === 0
                                ? " · No downloadable report format is available"
                                : ` · Artifact ${artifact.id}`}
                            </small>
                          </div>
                          {artifact.artifact_type === "report" ? (
                            formats.map((format) => {
                              const key = `${artifact.id}:${format}`;
                              return (
                                <Button key={format} type="button" variant="outline" loading={downloadingArtifact === key} disabled={Boolean(downloadingArtifact)} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void handleSessionLevelArtifactDownload(artifact, format); }}>
                                  Download {format.toUpperCase()}
                                </Button>
                              );
                            })
                          ) : (
                            <Button type="button" variant="outline" loading={downloadingArtifact === `${artifact.id}:${artifact.artifact_type}`} disabled={Boolean(downloadingArtifact)} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void handleSessionLevelArtifactDownload(artifact); }}>
                              Download
                            </Button>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                )}
                {downloadError && <Alert tone="error" title="Download failed">{downloadError}</Alert>}
                {downloadNotice && <Alert tone="success" title="Download started">{downloadNotice}</Alert>}
              </Card>
            )}

            {runIsPending && (
              <Card className="results-no-final-card">
                <div className="results-empty-state">
                  <h2>Final results are not ready</h2>
                  <p>The selected run is still in progress. Check its live timeline in the Agent Workspace.</p>
                  <Link className="button button-outline" href={agentWorkspaceHref(visibleData.session.id, selectedRunId)}>
                    Open Agent Workspace <ArrowUpRight size={14} aria-hidden="true" />
                  </Link>
                </div>
              </Card>
            )}
            {runDidNotSucceed && (
              <Card className="results-no-final-card">
                <div className="results-empty-state">
                  <h2>This run has no final results</h2>
                  <p>Its exact backend status is shown above. Model versions returned for the session cannot be reliably associated with this run.</p>
                  <Link className="button button-outline" href={agentWorkspaceHref(visibleData.session.id, selectedRunId)}>
                    Return to Agent Workspace <ArrowUpRight size={14} aria-hidden="true" />
                  </Link>
                </div>
              </Card>
            )}

            {visibleData.session.modality !== "image" && (!visibleData.run?.composition_provenance || composition) && <ResultsVisualizationWorkspace
              token={accessToken ?? ""}
              sessionId={visibleData.session.id}
              runId={selectedRunId}
              clusteringRun={clusteringRun}
              anomalyRun={anomalyRun}
              dimensionalityReductionRun={dimensionalityReductionRun}
              composition={composition}
              onUnauthorized={logout}
            />}

            {visibleData.run?.composition_provenance && <CompositeRunResults token={accessToken ?? ""} run={visibleData.run} artifacts={visibleData.artifacts} onUnauthorized={logout} />}

            {canShowFinalResults && visibleData.run?.targetless_result?.task_type === "dimensionality_reduction" && <DimensionalityReductionRunResults
              token={accessToken ?? ""}
              sessionId={visibleData.session.id}
              datasetName={visibleData.session.name}
              run={visibleData.run}
              onUnauthorized={logout}
            />}

            {canShowFinalResults && visibleData.run?.targetless_result?.task_type === "dimensionality_reduction" && <Card className="results-section-card">
              <div className="results-section-heading"><div><span className="section-overline">RUN EXPORTS</span><h2>Report and notebook</h2></div></div>
              {visibleData.artifactsError && <Alert tone="error" title="Artifact list unavailable">{visibleData.artifactsError}</Alert>}
              <ul className="results-artifact-list">
                {([
                  ["dimensionality_reduction_report", "Dimensionality reduction report"],
                  ["dimensionality_reduction_reproduction_notebook", "Reproduction notebook"],
                ] as const).map(([kind, label]) => {
                  const artifact = targetlessArtifactsForDisplay.find((item) => item.artifact_kind === kind);
                  const format = kind === "dimensionality_reduction_report" && artifact?.formats?.includes("html") && !artifact.formats.includes("pdf") ? "html" : undefined;
                  return <li key={kind}><div><strong>{label}</strong><small>{artifact ? "Available for this run" : "Unavailable for this run"}</small></div>
                    {artifact && <Button type="button" variant="outline" disabled={Boolean(downloadingArtifact)} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void handleSessionLevelArtifactDownload(artifact, format); }}>Download {label}</Button>}
                  </li>;
                })}
              </ul>
              {downloadError && <Alert tone="error" title="Download failed">{downloadError}</Alert>}
              {downloadNotice && <Alert tone="success" title="Download started">{downloadNotice}</Alert>}
            </Card>}

            {canShowFinalResults && !visibleData.run?.composition_provenance && visibleData.run?.targetless_result?.task_type === "clustering" && <ClusteringRunResults
              token={accessToken ?? ""}
              sessionId={visibleData.session.id}
              datasetName={visibleData.session.name}
              run={visibleData.run}
              featureCount={visibleData.run.targetless_result.input_feature_count}
              onUnauthorized={logout}
            />}

            {canShowFinalResults && visibleData.run?.targetless_result?.task_type === "anomaly_detection" && <AnomalyRunResults
              token={accessToken ?? ""}
              sessionId={visibleData.session.id}
              datasetName={visibleData.session.name}
              runId={visibleData.run.id}
              runStatus={visibleData.run.status}
              result={visibleData.run.targetless_result}
              featureSchema={visibleData.artifacts.find((artifact) => artifact.artifact_kind === "fitted_model" && artifact.estimator_id === visibleData.run?.targetless_result?.estimator_id)?.feature_schema ?? {}}
              artifactId={visibleData.run.targetless_result.result_artifact_id ?? ""}
              onUnauthorized={logout}
            />}

            {canShowFinalResults && selectedRunId && (
              <Card className="results-section-card">
                <div className="results-section-heading">
                  <div><span className="section-overline">NOTEBOOK EXPORT</span><h2>Reproduce this run anywhere</h2></div>
                </div>
                <p className="results-unavailable-copy">
                  A self-contained notebook generated from this run&apos;s saved configuration.
                  Download it on its own, or open it directly in Colab or Kaggle after a
                  one-time account connection. Your dataset is never uploaded automatically;
                  you provide it in the provider yourself.
                </p>
                <NotebookHandoffPanel
                  accessToken={accessToken ?? ""}
                  sessionId={visibleData.session.id}
                  runId={selectedRunId}
                  downloadingArtifact={downloadingArtifact}
                  onUnauthorized={logout}
                  onDownloadNotebook={() => { void handleNotebookExport("download"); }}
                  onManualUpload={(provider) => { void handleNotebookExport(provider); }}
                />
                {downloadError && <Alert tone="error" title="Export failed">{downloadError}</Alert>}
                {downloadNotice && <Alert tone="success" title="Notebook export">{downloadNotice}</Alert>}
              </Card>
            )}

            {canShowFinalResults && sessionModality(visibleData.session) !== "image" && !visibleData.run?.composition_provenance && visibleData.run?.targetless_result?.task_type !== "clustering" && visibleData.run?.targetless_result?.task_type !== "anomaly_detection" && visibleData.run?.targetless_result?.task_type !== "dimensionality_reduction" && (
              <>
                <Card className="results-overview-card">
                  <div className="results-overview-heading">
                    <div><span className="section-overline">RESULTS OVERVIEW</span><h2>{visibleData.session.name}</h2></div>
                    <Badge tone={statusTone(visibleData.session.status)}>{visibleData.session.status}</Badge>
                  </div>
                  <dl className="results-overview-grid">
                    <div><dt>Session ID</dt><dd><code>{visibleData.session.id}</code></dd></div>
                    {visibleData.run && <div><dt>Run status</dt><dd><Badge tone={statusTone(visibleData.run.status)}>{visibleData.run.status}</Badge></dd></div>}
                    {visibleData.session.task_type && <div><dt>Task type</dt><dd>{visibleData.session.task_type}</dd></div>}
                    {visibleData.session.target_column && <div><dt>Target column</dt><dd>{visibleData.session.target_column}</dd></div>}
                    <div><dt>Session created</dt><dd>{dateLabel(visibleData.session.created_at)}</dd></div>
                    {selectedModel && <div><dt>Selected registry model</dt><dd>{selectedModel.model_name} · v{selectedModel.version}</dd></div>}
                    {selectedModel && primaryMetric && <div><dt>CV selection metric</dt><dd>{metricLabel(primaryMetric)}</dd></div>}
                    {selectedModel && primaryMetric && typeof modelMetrics.cv_selection_score === "number" && Number.isFinite(modelMetrics.cv_selection_score) && (
                      <div><dt>CV selection score</dt><dd>{metricValueLabel(primaryMetric, modelMetrics.cv_selection_score)}</dd></div>
                    )}
                    {selectedModel && comparisonRows.length > 0 && <div><dt>Evaluated candidates</dt><dd>{comparisonRows.length.toLocaleString()}</dd></div>}
                  </dl>
                  <div className="results-overview-actions">
                    <Link className="button button-ghost" href={agentWorkspaceHref(visibleData.session.id, selectedRunId)}>
                      Open Agent Workspace <ArrowUpRight size={14} aria-hidden="true" />
                    </Link>
                  </div>
                </Card>

                {visibleData.modelsError ? (
                  <div className="results-error-row"><Alert tone="error" title="Model results unavailable">{visibleData.modelsError}</Alert><Button variant="outline" onClick={retryResults}>Retry</Button></div>
                ) : visibleData.models.length === 0 ? (
                  <Card className="results-no-final-card results-empty-card">
                    <EmptyState
                      illustration={RESULT_IMAGE}
                      title="No registered model results"
                      description={selectedRunId
                        ? "No model versions are registered for this run. Other runs in this dataset session are not included."
                        : "This session has no model versions in the registry yet. Start or continue an analysis in the Agent Workspace."}
                      action={<Link className="button button-outline" href={agentWorkspaceHref(visibleData.session.id, selectedRunId)}>Open Agent Workspace <ArrowUpRight size={14} aria-hidden="true" /></Link>}
                    />
                  </Card>
                ) : (
                  <>
                    <Card className="results-section-card">
                      <div className="results-section-heading">
                        <div><span className="section-overline">MODEL COMPARISON</span><h2>Cross-validation candidates</h2></div>
                        <span className="results-section-caption">{comparisonRows.length.toLocaleString()} returned for the selected registry version</span>
                      </div>
                      <div className="results-control-grid">
                        <TextInput
                          label="Search models"
                          value={modelSearch}
                          onChange={(event) => setModelSearch(event.currentTarget.value)}
                          placeholder="Search model names"
                        />
                        {commonMetrics.length > 0 && (
                          <SelectField
                            label="Sort candidates by"
                            value={activeSortMetric}
                            options={[
                              { label: "Backend order (no ranking)", value: "" },
                              ...commonMetrics.map((metric) => ({
                                label: `${metricLabel(metric)} · ${METRIC_DIRECTIONS[metric]} is better`,
                                value: metric,
                              })),
                            ]}
                            onChange={(event) => setManualSortMetric(event.currentTarget.value)}
                          />
                        )}
                        {visibleData.models.length > 1 && (
                          <SelectField
                            label="Metrics record"
                            value={selectedModel?.id ?? ""}
                            options={visibleData.models.map((model) => ({ label: `${model.model_name} · v${model.version}`, value: model.id }))}
                            onChange={(event) => setActiveModelId(event.currentTarget.value)}
                          />
                        )}
                      </div>
                      {activeSortMetric
                        ? <p className="results-ranking-note">Sorted by {metricLabel(activeSortMetric)}; {METRIC_DIRECTIONS[activeSortMetric]} values rank higher. These are training-only cross-validation scores.</p>
                        : <p className="results-ranking-note">No shared supported ranking metric is available. Candidate rows retain the backend order; no winner is inferred.</p>}
                      {comparisonRows.length === 0 ? (
                        <p className="results-unavailable-copy">This registry record does not include candidate comparison rows.</p>
                      ) : filteredComparison.length === 0 ? (
                        <p className="results-unavailable-copy">No candidates match this search.</p>
                      ) : (
                        <div className="results-table-scroll">
                          <table className="results-table">
                            <thead><tr>
                              {activeSortMetric && <th scope="col">Rank</th>}
                              <th scope="col">Model</th>
                              {commonMetrics.map((metric) => <th scope="col" key={metric}>{metricLabel(metric)}</th>)}
                            </tr></thead>
                            <tbody>{filteredComparison.map((row, index) => (
                              <tr key={`${row.model}-${row.originalIndex}`}>
                                {activeSortMetric && <td>{index + 1}</td>}
                                <th scope="row">{row.model}</th>
                                {commonMetrics.map((metric) => <td key={metric}>{metricValueLabel(metric, row.values[metric])}</td>)}
                              </tr>
                            ))}</tbody>
                          </table>
                        </div>
                      )}
                    </Card>

                    <EvaluationSection taskType={visibleData.session.task_type} evaluation={selectedEvaluation} />

                    <Card className="results-section-card">
                      <div className="results-section-heading"><div><span className="section-overline">MODEL REGISTRY</span><h2>{selectedRunId ? "Versions for this run" : "Session model versions"}</h2></div><span className="results-section-caption">{visibleData.models.length.toLocaleString()} {selectedRunId ? "matched to the selected run" : "returned by the session endpoint"} · <Link href={selectedRunId ? `/workspace/models?run_id=${encodeURIComponent(selectedRunId)}` : "/workspace/models"}>Open registry</Link></span></div>
                      <p className="results-ranking-note">{selectedRunId
                        ? "This list uses the registry's run relationship. Experiment metadata and full model configuration are available from each registry detail page."
                        : "The session endpoint does not return run IDs, so these versions are shown only as session-level records."}</p>
                      {visibleData.modelsTruncated && <Alert tone="warning" title="More versions are available">The registry returned its first 100 versions for this run. <Link href={`/workspace/models?run_id=${encodeURIComponent(selectedRunId ?? "")}`}>Open the full run-filtered registry</Link>.</Alert>}
                      {modelStatuses.length > 1 && (
                        <div className="results-registry-toolbar">
                          <SelectField
                            label="Filter registered versions by status"
                            value={modelStatusFilter}
                            options={[{ label: "All statuses", value: "" }, ...modelStatuses.map((status) => ({ label: status, value: status }))]}
                            onChange={(event) => setModelStatusFilter(event.currentTarget.value)}
                          />
                        </div>
                      )}
                      {filteredModels.length > 0 ? (
                        <div className="results-table-scroll"><table className="results-table results-registry-table">
                          <thead><tr><th scope="col">Model</th><th scope="col">Version</th><th scope="col">Registry status</th><th scope="col">Selection metric</th><th scope="col">CV score</th><th scope="col"><span className="sr-only">Actions</span></th></tr></thead>
                          <tbody>{filteredModels.map((model) => {
                            const metricRecord = model.metrics ?? {};
                            const sortName = typeof metricRecord.selection_metric === "string" ? metricRecord.selection_metric : "";
                            const scoreValue = typeof metricRecord.cv_selection_score === "number" && Number.isFinite(metricRecord.cv_selection_score)
                              ? metricRecord.cv_selection_score
                              : null;
                            return <tr key={model.id}>
                              <th scope="row"><span className="results-model-name">{model.model_name}</span><code>{model.id}</code></th>
                              <td>v{model.version}</td>
                              <td><Badge tone={statusTone(model.status)}>{model.status}</Badge></td>
                              <td>{sortName ? metricLabel(sortName) : "Not returned"}</td>
                              <td>{scoreValue !== null && sortName ? metricValueLabel(sortName, scoreValue) : "—"}</td>
                              <td><Button type="button" variant="outline" onClick={() => { setActiveModelId(model.id); setDetailModelId(model.id); }}>Inspect</Button></td>
                            </tr>;
                          })}</tbody>
                        </table></div>
                      ) : <p className="results-unavailable-copy">No registered model versions match the current filters.</p>}
                    </Card>
                  </>
                )}

                <Card className="results-section-card">
                  <div className="results-section-heading"><div><span className="section-overline">FEATURE INSIGHTS</span><h2>Feature importance</h2></div></div>
                  <p className="results-unavailable-copy">Permutation importance is a separate post-training holdout analysis. Structured permutation-importance values are not included in the model registry response.</p>
                </Card>

                <FeatureSelectionSection metrics={modelMetrics} />

                <Card className="results-section-card">
                  <div className="results-section-heading"><div><span className="section-overline">{selectedRunId ? "RUN EXPORTS" : "LATEST SESSION EXPORTS"}</span><h2>{selectedRunId ? "Notebook and cleaned dataset" : "Latest notebook and cleaned dataset"}</h2></div></div>
                  {visibleData.artifactsError && (
                    <div className="results-error-row"><Alert tone="error" title="Artifact list unavailable">{visibleData.artifactsError}</Alert><Button variant="outline" onClick={retryResults}>Retry</Button></div>
                  )}
                  <ul className="results-artifact-list">
                    {(["notebook", "cleaned_data"] as const).map((artifactType) => {
                      const artifact = artifactsForDisplay.find((item) => item.artifact_type === artifactType);
                      const config = DOWNLOADABLE_ARTIFACTS[artifactType];
                      const Icon = config.icon;
                      return <li key={artifactType}>
                        <span className="results-artifact-icon"><Icon size={16} aria-hidden="true" /></span>
                        <div>
                          <strong>{config.label}</strong>
                          <small>{visibleData.artifactsError
                            ? "Availability could not be checked."
                            : artifact
                              ? artifactType === "notebook"
                                ? artifact.download_filenames?.notebook ?? config.fileName
                                : config.fileName
                              : `Unavailable for ${selectedRunId ? "this run" : "this session"}.`}</small>
                        </div>
                        {artifact && (
                          <Button type="button" variant="outline" loading={downloadingArtifact === `${artifact.id}:${config.downloadType}`} disabled={Boolean(downloadingArtifact)} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void handleDownload(artifact, config.downloadType); }}>
                            Download {artifactType === "notebook" ? "Notebook" : "Cleaned dataset"}
                          </Button>
                        )}
                      </li>;
                    })}
                  </ul>
                  {downloadError && <Alert tone="error" title="Download failed">{downloadError}</Alert>}
                  {downloadNotice && <Alert tone="success" title="Download started">{downloadNotice}</Alert>}
                </Card>
                {targetlessArtifactsForDisplay.length > 0 && (
                  <Card className="results-section-card">
                    <div className="results-section-heading"><div><span className="section-overline">UNSUPERVISED ARTIFACTS</span><h2>Fitted outputs and run files</h2></div></div>
                    <p className="results-ranking-note">These artifacts belong to a Clustering or Anomaly Detection run. They remain separate from supervised model versions and comparison.</p>
                    <ul className="results-artifact-list">
                      {targetlessArtifactsForDisplay.map((artifact) => {
                        const label = artifact.artifact_kind === "anomaly_report"
                          ? "Anomaly Detection report"
                          : artifact.artifact_kind === "anomaly_reproduction_notebook"
                            ? "Anomaly reproduction notebook"
                            : artifact.artifact_kind === "clustering_report"
                          ? "Clustering report"
                          : artifact.artifact_kind === "clustering_reproduction_notebook"
                            ? "Clustering reproduction notebook"
                            : artifact.artifact_kind === "fitted_model"
                          ? "Fitted model"
                          : artifact.artifact_kind === "fitted_dataset_results"
                            ? artifact.supported_operations?.length
                              ? "Fitted-row outputs"
                              : "Fitted dataset mapping"
                            : "Legacy combined fitted artifact";
                        const defaultFormat = (artifact.artifact_kind === "clustering_report" || artifact.artifact_kind === "anomaly_report")
                          && !artifact.formats?.includes("pdf")
                          && artifact.formats?.includes("html")
                          ? "html"
                          : undefined;
                        const key = `${artifact.id}:${defaultFormat ?? artifact.artifact_type}`;
                        return <li key={artifact.id}>
                          <span className="results-artifact-icon"><FileText size={16} aria-hidden="true" /></span>
                          <div>
                            <strong>{label}</strong>
                            <small>
                              {[artifact.task_type, artifact.estimator_id, artifact.output_scope]
                                .filter(Boolean).join(" · ") || "Targetless artifact"}
                              {artifact.dependency_compatibility === "unverified"
                                ? " · Legacy environment unverified"
                                : artifact.dependency_compatibility === "incompatible"
                                  ? " · Environment incompatible"
                                  : artifact.dependency_compatibility === "unsupported"
                                    ? " · Compatibility could not be verified"
                                    : ""}
                              {artifact.compatibility_message ? ` · ${artifact.compatibility_message}` : ""}
                            </small>
                          </div>
                          <Button type="button" variant="outline" loading={downloadingArtifact === key} disabled={Boolean(downloadingArtifact) || artifact.dependency_compatibility === "incompatible" || artifact.dependency_compatibility === "unsupported"} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void handleSessionLevelArtifactDownload(artifact, defaultFormat); }}>
                            Download {label}
                          </Button>
                        </li>;
                      })}
                    </ul>
                    {downloadError && <Alert tone="error" title="Download failed">{downloadError}</Alert>}
                    {downloadNotice && <Alert tone="success" title="Download started">{downloadNotice}</Alert>}
                  </Card>
                )}
              </>
            )}
          </>
        )}

        {!isLoadingResults && !selectedSessionId && !selectedRunId && !selectionErrorMessage && (
          <Card className="results-no-final-card results-empty-card">
            {sessions.length === 0 && !sessionsLoading && !sessionsError ? (
              <EmptyState
                illustration={RESULT_IMAGE}
                title="No dataset sessions yet"
                description="Create a dataset session in the Agent Workspace before reviewing model results."
                action={<Link className="button button-outline" href="/workspace/agent">Open Agent Workspace <ArrowUpRight size={14} aria-hidden="true" /></Link>}
              />
            ) : (
              <EmptyState
                illustration={RESULT_IMAGE}
                title="Choose a session to view results"
                description="Select one of your accessible dataset sessions above. Results appear only when the backend has registered model data."
              />
            )}
          </Card>
        )}

        {visibleData?.session && visibleData.modelsError && <Button type="button" variant="outline" onClick={retryResults}>Retry loading results</Button>}
      </div>

      <Modal open={Boolean(detailModel)} onClose={() => setDetailModelId(null)} title={detailModel?.model_name ?? "Model details"}>
        {detailModel && selectedSession && <ModelDetails model={detailModel} session={selectedSession} />}
      </Modal>
    </AppShell>
  );
}
