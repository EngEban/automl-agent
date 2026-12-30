"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { getTargetlessFittedRows } from "./results-api";
import type { AnalysisRunStatus, TargetlessFittedRowsPage } from "@/types/api";

const PAGE_SIZE = 100;
type FittedRowsState =
  | { key: string; state: "ready"; page: TargetlessFittedRowsPage }
  | { key: string; state: "error"; error: string }
  | { key: string; state: "cancelled" };
const METRIC_LABELS: Record<string, string> = {
  silhouette_score: "Silhouette Score",
  calinski_harabasz_score: "Calinski–Harabasz Index",
  davies_bouldin_score: "Davies–Bouldin Index",
  inertia: "Inertia",
};

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function metricSummary(summary: Record<string, unknown>): Array<[string, number]> {
  const raw = summary.metrics;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
  return Object.entries(raw as Record<string, unknown>)
    .flatMap(([key, value]) => {
      const normalized = key.toLowerCase().replaceAll(" ", "_");
      const label = METRIC_LABELS[normalized];
      const number = numberValue(value);
      return label && number !== null ? [[label, number] as [string, number]] : [];
    });
}

export function ClusteringRunResults({
  token,
  sessionId,
  datasetName,
  run,
  featureCount,
  onUnauthorized,
}: {
  token: string;
  sessionId: string;
  datasetName: string;
  run: AnalysisRunStatus;
  featureCount: number;
  onUnauthorized: () => void;
}) {
  const result = run.targetless_result;
  const summary = useMemo(() => result?.clustering_summary ?? {}, [result?.clustering_summary]);
  const distribution = useMemo(() => {
    const raw = summary.cluster_size_distribution;
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
    return Object.entries(raw as Record<string, unknown>)
      .flatMap(([cluster, size]) => typeof size === "number" && Number.isFinite(size) ? [[cluster, size] as [string, number]] : [])
      .sort(([left], [right]) => Number(left) - Number(right));
  }, [summary]);
  const metrics = metricSummary(summary);
  const resultArtifactId = result?.result_artifact_id ?? null;
  const [offset, setOffset] = useState(0);
  const [fittedRowsState, setFittedRowsState] = useState<FittedRowsState | null>(null);
  const requestKey = `${token}:${sessionId}:${resultArtifactId ?? ""}:${offset}`;
  const currentFittedRowsState = fittedRowsState?.key === requestKey ? fittedRowsState : null;
  const page = currentFittedRowsState?.state === "ready" ? currentFittedRowsState.page : null;
  const error = currentFittedRowsState?.state === "error" ? currentFittedRowsState.error : "";
  const loading = Boolean(resultArtifactId) && currentFittedRowsState === null;
  const noiseCount = numberValue(summary.noise_count) ?? 0;
  const processedRows = result?.processed_row_count ?? 0;
  const noiseRatio = numberValue(summary.noise_ratio);
  const duration = numberValue(result?.execution_metadata.duration_seconds);

  useEffect(() => {
    if (!resultArtifactId) return;
    const controller = new AbortController();
    getTargetlessFittedRows(token, sessionId, resultArtifactId, offset, controller.signal)
      .then((nextPage) => {
        if (!controller.signal.aborted) {
          setFittedRowsState({ key: requestKey, state: "ready", page: nextPage });
        }
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        if (isApiCancelled(reason)) {
          setFittedRowsState({ key: requestKey, state: "cancelled" });
          return;
        }
        if (reason instanceof ApiError && (reason.status === 401)) {
          setFittedRowsState({ key: requestKey, state: "cancelled" });
          onUnauthorized();
        } else setFittedRowsState({
          key: requestKey,
          state: "error",
          error: reason instanceof ApiError ? reason.message : "Fitted-row cluster outputs could not be loaded.",
        });
      });
    return () => controller.abort();
  }, [offset, onUnauthorized, requestKey, resultArtifactId, sessionId, token]);

  if (!result || result.task_type !== "clustering") return null;
  const largestCluster = distribution.filter(([cluster]) => cluster !== "-1").reduce<[string, number] | null>((largest, current) => !largest || current[1] > largest[1] ? current : largest, null);
  const smallestCluster = distribution.filter(([cluster]) => cluster !== "-1").reduce<[string, number] | null>((smallest, current) => !smallest || current[1] < smallest[1] ? current : smallest, null);

  return (
    <div className="clustering-run-results">
      <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">CLUSTERING RESULTS</span><h2>Fitted Dataset Summary</h2></div><Badge tone={run.status === "partially_completed" ? "amber" : "green"}>{run.status}</Badge></div>
        <dl className="results-overview-grid">
          <div><dt>Dataset</dt><dd>{datasetName}</dd></div>
          <div><dt>Algorithm</dt><dd>{result.estimator_name}</dd></div>
          <div><dt>Estimator ID</dt><dd><code>{result.estimator_id}</code></dd></div>
          <div><dt>Selected features</dt><dd>{featureCount.toLocaleString(intlLocale(currentLocale()))}</dd></div>
          <div><dt>Processed rows</dt><dd>{processedRows.toLocaleString(intlLocale(currentLocale()))}</dd></div>
          <div><dt>Data scope</dt><dd>{String(result.execution_metadata.source_row_scope ?? "unknown").replaceAll("_", " ")}</dd></div>
          <div><dt>Execution duration</dt><dd>{duration === null ? "Unavailable" : `${duration.toFixed(2)} s`}</dd></div>
          <div><dt>Run status</dt><dd>{run.status}</dd></div>
        </dl>
        {result.warnings.length > 0 && <Alert tone="warning" title="Clustering notes"><ul>{result.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul></Alert>}
      </Card>

      <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">CLUSTER DISTRIBUTION</span><h2>Clusters and Noise</h2></div></div>
        <dl className="results-overview-grid">
          <div><dt>Clusters discovered</dt><dd>{numberValue(summary.cluster_count)?.toLocaleString(intlLocale(currentLocale())) ?? "Unavailable"}</dd></div>
          <div><dt>Observations</dt><dd>{processedRows.toLocaleString(intlLocale(currentLocale()))}</dd></div>
          <div><dt>Largest cluster</dt><dd>{largestCluster ? `Cluster ${largestCluster[0]} · ${largestCluster[1].toLocaleString(intlLocale(currentLocale()))} rows` : "Unavailable"}</dd></div>
          <div><dt>Smallest cluster</dt><dd>{smallestCluster ? `Cluster ${smallestCluster[0]} · ${smallestCluster[1].toLocaleString(intlLocale(currentLocale()))} rows` : "Unavailable"}</dd></div>
          <div><dt>Noise observations</dt><dd>{noiseCount.toLocaleString(intlLocale(currentLocale()))}</dd></div>
          <div><dt>Noise share</dt><dd>{noiseRatio === null ? "Not applicable" : `${(noiseRatio * 100).toFixed(1)}%`}</dd></div>
        </dl>
        {distribution.length ? <div className="clustering-size-list" aria-label="Cluster size distribution">{distribution.map(([cluster, size]) => {
          const proportion = processedRows > 0 ? size / processedRows : 0;
          return <div className="clustering-size-row" key={cluster}><span>{cluster === "-1" ? "Noise" : `Cluster ${cluster}`}</span><div className="clustering-size-track" role="img" aria-label={`${size} observations, ${(proportion * 100).toFixed(1)} percent`}><span style={{ width: `${Math.min(100, proportion * 100)}%` }} /></div><strong>{size.toLocaleString(intlLocale(currentLocale()))} · {(proportion * 100).toFixed(1)}%</strong></div>;
        })}</div> : <p className="results-unavailable-copy">No cluster-size distribution was stored for this run.</p>}
      </Card>

      <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">CLUSTER QUALITY</span><h2>Available Evaluation Metrics</h2></div></div>
        {metrics.length ? <ul className="results-detail-metrics">{metrics.map(([name, value]) => <li key={name}><span>{name}</span><strong>{value.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 5 })}</strong></li>)}</ul> : <p className="results-unavailable-copy">No valid clustering metric was available. Degenerate or undersized clusterings are reported in the warnings above; unavailable metrics are not treated as zero.</p>}
        <p className="results-ranking-note">Silhouette and Davies–Bouldin scores use geometry-based quality criteria; Calinski–Harabasz compares between-cluster and within-cluster dispersion. Inertia is a fitted estimator objective when that algorithm provides it.</p>
      </Card>

      <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">FITTED ROW OUTPUTS</span><h2>Cluster Assignments by Source Row</h2></div></div>
        <p className="results-ranking-note">Rows are paged from the owner-scoped result artifact. Source-row identifiers and cluster labels remain aligned; no full result file is loaded into the browser.</p>
        <p className="results-section-caption">{page ? `${page.total.toLocaleString(intlLocale(currentLocale()))} fitted rows · ${page.source_row_scope.replaceAll("_", " ")} scope` : "Loading fitted-row mapping…"}</p>
        {error && <Alert tone="error" title="Fitted-row output unavailable">{error}</Alert>}
        {loading && <p role="status">Loading rows…</p>}
        {page && <>
          <div className="results-table-scroll"><table className="results-table"><thead><tr><th scope="col">Fitted row</th><th scope="col">Source row ID</th><th scope="col">Cluster</th></tr></thead><tbody>{page.items.map((item) => <tr key={item.row_index}><td data-label="Fitted row">{(item.row_index + 1).toLocaleString(intlLocale(currentLocale()))}</td><td data-label="Source row ID">{String(item.source_row_id)}</td><td data-label="Cluster">{item.cluster_id === -1 ? "Noise" : item.cluster_id}</td></tr>)}</tbody></table></div>
          <div className="playground-model-pagination"><span>Rows {page.total ? (page.offset + 1).toLocaleString(intlLocale(currentLocale())) : 0}–{Math.min(page.offset + page.items.length, page.total).toLocaleString(intlLocale(currentLocale()))} of {page.total.toLocaleString(intlLocale(currentLocale()))}</span><div><Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={offset === 0 || loading} onClick={() => setOffset((value) => Math.max(0, value - PAGE_SIZE))}>Previous</Button><Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={offset + PAGE_SIZE >= page.total || loading} onClick={() => setOffset((value) => value + PAGE_SIZE)}>Next</Button></div></div>
        </>}
      </Card>
    </div>
  );
}
