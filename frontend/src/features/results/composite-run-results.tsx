"use client";

import { useState } from "react";
import Link from "next/link";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { ApiError } from "@/lib/api/client";
import type { AnalysisRunStatus, SessionArtifact } from "@/types/api";
import { downloadDimensionalityReductionResults, downloadSessionArtifactById } from "./results-api";
import { ClusteringRunResults } from "./clustering-run-results";
import { compositePredictionAvailable, compositeStageArtifact, currentComposition } from "./composite-workflow-state";

export function CompositionStages({ run }: { run: AnalysisRunStatus }) {
  const composition = currentComposition(run, run.id);
  if (!composition) return null;
  return <div className="run-provenance-snapshot" aria-label="Composite stages">
    {composition.stages.map((stage, index) => <div key={stage.stage}>
      <strong>{index + 1} · {stage.stage === "dimensionality_reduction" ? "Dimensionality Reduction" : "Clustering"}</strong>
      {" · "}{stage.estimator_id} · {stage.status}
    </div>)}
  </div>;
}

export function CompositeRunResults({ token, run, artifacts, onUnauthorized }: { token: string; run: AnalysisRunStatus; artifacts: SessionArtifact[]; onUnauthorized: () => void }) {
  const composition = currentComposition(run, run.id);
  const [error, setError] = useState("");
  // FE-19: one busy key per download so buttons show progress and
  // cannot double-fire while a download is in flight.
  const [busyDownload, setBusyDownload] = useState<string | null>(null);
  if (!composition) return null;
  const dr = composition.stages[0], cluster = composition.stages[1];
  const drArtifact = compositeStageArtifact(artifacts, run.id, dr.artifacts.result_artifact_id);
  const clusterArtifact = compositeStageArtifact(artifacts, run.id, cluster.artifacts.result_artifact_id);
  const canPredict = compositePredictionAvailable(run, artifacts);
  const hasDeliverables = artifacts.some((item) => item.run_id === run.id && (item.artifact_type === "report" || item.artifact_type === "notebook"));
  const summary = run.targetless_result?.clustering_summary ?? {};
  const metrics = typeof summary.metrics === "object" && summary.metrics !== null ? Object.entries(summary.metrics) : [];
  const drSummary = drArtifact?.dimensionality_reduction_summary;
  const duration = run.started_at && run.finished_at ? (Date.parse(run.finished_at) - Date.parse(run.started_at)) / 1000 : null;
  async function runDownload(key: string, load: () => Promise<{ blob: Blob; filename?: string | null }>, fallbackName: string, failureMessage: string) {
    if (busyDownload) return;
    // FE-19: a new attempt clears the previous error instead of
    // leaving a stale failure beside a successful retry.
    setError("");
    setBusyDownload(key);
    try {
      const file = await load();
      const url = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = url; anchor.download = file.filename || fallbackName; anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 401) onUnauthorized();
      else setError(reason instanceof ApiError ? reason.message : failureMessage);
    } finally {
      setBusyDownload(null);
    }
  }
  async function exportCoordinates() {
    if (!dr.artifacts.result_artifact_id) return;
    const artifactId = dr.artifacts.result_artifact_id;
    await runDownload(
      "coordinates",
      () => downloadDimensionalityReductionResults(token, run.session_id, artifactId),
      "projection.csv",
      "Coordinate export failed.",
    );
  }
  async function downloadStage(artifactId: string) {
    await runDownload(
      `stage:${artifactId}`,
      () => downloadSessionArtifactById(token, run.session_id, artifactId),
      "stage-result",
      "Stage artifact download failed.",
    );
  }
  const playground = `/workspace/playground?composite_session_id=${encodeURIComponent(run.session_id)}&composite_run_id=${encodeURIComponent(run.id)}`;
  const completed = run.status === "succeeded" && composition.status === "completed";
  return <><Card className="results-section-card">
    <div className="results-section-heading"><div><span className="section-overline">COMPOSITE RUN</span><h2>DR + Clustering results</h2></div><Badge tone={completed ? "green" : "info"}>{run.status}</Badge></div>
    <dl className="results-overview-grid">
      <div><dt>Run</dt><dd>{run.id}</dd></div><div><dt>Dataset</dt><dd>{run.session_id}</dd></div>
      <div><dt>Duration</dt><dd>{duration !== null && Number.isFinite(duration) ? `${duration.toFixed(2)} s` : "Unavailable"}</dd></div>
      <div><dt>Selected features</dt><dd>{String(drSummary?.raw_selected_feature_count ?? "Unavailable")}</dd></div>
      <div><dt>Prepared features</dt><dd>{dr.input_dimensions?.columns ?? "Unavailable"}</dd></div>
      <div><dt>Components</dt><dd>{dr.output_dimensions?.columns ?? "Unavailable"}</dd></div>
      <div><dt>Fitted rows</dt><dd>{composition.row_alignment?.row_count ?? "Unavailable"}</dd></div>
      <div><dt>Row scope</dt><dd>{composition.row_alignment?.scope.replaceAll("_", " ") ?? "Unavailable"}</dd></div>
    </dl>
    {[dr, cluster].map((stage, index) => <section key={stage.stage} id={index ? "composite-clustering" : "composite-dr"}>
      <h3>{index ? "Clustering" : "Dimensionality Reduction"} · {stage.status}</h3>
      <p>{stage.estimator_id} · {stage.input_dimensions ? `${stage.input_dimensions.rows} × ${stage.input_dimensions.columns}` : "Input unavailable"} → {stage.output_dimensions ? `${stage.output_dimensions.rows} × ${stage.output_dimensions.columns}` : "Output unavailable"}</p>
      <dl className="run-provenance-settings">{Object.entries(stage.approved_parameters).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{String(value ?? "automatic")}</dd></div>)}</dl>
      {!index && <><p>Components {composition.component_schema?.names_preview.join(", ") || "Unavailable"}{composition.component_schema && composition.component_schema.component_count > composition.component_schema.names_preview.length ? " · preview" : ""}</p>
        {drSummary?.estimator_statistics && <p>Diagnostics {Object.entries(drSummary.estimator_statistics).filter(([, value]) => typeof value === "number" || typeof value === "boolean").map(([key, value]) => `${key}: ${value}`).join(" · ")}</p>}</>}
      {index === 1 && completed && <><p>Clusters {String(summary.cluster_count ?? "Unavailable")}{cluster.estimator_id === "clustering.dbscan" || Number(summary.noise_count) > 0 ? ` · noise ${String(summary.noise_count ?? 0)}` : ""}</p>
        <p>{metrics.filter(([, value]) => typeof value === "number").map(([name, value]) => `${name}: ${Number(value).toFixed(4)}`).join(" · ")}</p></>}
      {(index ? clusterArtifact : drArtifact) && stage.artifacts.result_artifact_id ? <p>Result artifact <code>{stage.artifacts.result_artifact_id}</code>{" "}
        <Button type="button" variant="outline" loading={busyDownload === `stage:${stage.artifacts.result_artifact_id}`} disabled={busyDownload !== null} onClick={() => { if (stage.artifacts.result_artifact_id) void downloadStage(stage.artifacts.result_artifact_id); }}>{busyDownload === `stage:${stage.artifacts.result_artifact_id}` ? "Downloading…" : "Download artifact"}</Button></p> : <p>Result artifact unavailable.</p>}
      {!index && completed && drArtifact && <Button type="button" variant="outline" loading={busyDownload === "coordinates"} disabled={busyDownload !== null} onClick={() => { void exportCoordinates(); }}>{busyDownload === "coordinates" ? "Exporting…" : "Export coordinates CSV"}</Button>}
    </section>)}
    {!completed && <Alert tone="info" title="Composite run did not complete">Stage statuses are shown above.</Alert>}
    {run.error_message && <Alert tone="error" title="Run failure">{run.error_message}</Alert>}
    {run.targetless_result?.warnings?.length ? <Alert tone="warning" title="Run notes">{run.targetless_result.warnings.join(" · ")}</Alert> : null}
    {error && <Alert tone="error" title="Export unavailable">{error}</Alert>}
    {completed && drArtifact && clusterArtifact && <div className="run-provenance-links">
      <a className="button button-outline" href="#dimensionality-reduction-visualization">Open colored projection</a>
      <a className="button button-outline" href="#composite-clustering">Inspect clustering</a>
      {canPredict ? <Link className="button button-outline" href={playground}>Open composite Playground</Link>
        : <span>New-row prediction unavailable for this fitted clustering model.</span>}
      {hasDeliverables && <Link className="button button-outline" href={`/workspace/reports?session_id=${encodeURIComponent(run.session_id)}&run_id=${encodeURIComponent(run.id)}`}>Reports and notebooks</Link>}
    </div>}
  </Card>
    {completed && clusterArtifact && run.targetless_result?.result_artifact_id === cluster.artifacts.result_artifact_id &&
      <ClusteringRunResults token={token} sessionId={run.session_id} datasetName={run.session_id}
        run={run} featureCount={cluster.input_dimensions?.columns ?? 0} onUnauthorized={onUnauthorized} />}
  </>;
}
