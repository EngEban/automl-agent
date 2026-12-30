"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Download } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { downloadAnomalyResults, getAnomalyResults } from "./results-api";
import type { AnomalyResultsPage, TargetlessExecutionResult } from "@/types/api";

const PAGE_SIZE = 100;

function recordOf(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function fmt(value: unknown, digits = 5): string {
  const number = finite(value);
  return number === null ? "Unavailable" : number.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: digits });
}

function safeSourceId(value: unknown): string {
  if (value === null || value === undefined) return "Unavailable";
  return typeof value === "string" || typeof value === "number" || typeof value === "boolean" ? String(value) : "Source row";
}

export function AnomalyRunResults({
  token,
  sessionId,
  datasetName,
  runId,
  runStatus,
  result,
  featureSchema,
  artifactId,
  onUnauthorized,
}: {
  token: string;
  sessionId: string;
  datasetName: string;
  runId: string;
  runStatus: string;
  result: TargetlessExecutionResult;
  featureSchema: Record<string, string>;
  artifactId: string;
  onUnauthorized?: () => void;
}) {
  const summary = recordOf(result.anomaly_summary ?? result.output_summary);
  const distribution = recordOf(summary.normal_anomalous_distribution);
  const threshold = recordOf(summary.threshold);
  const quantiles = recordOf(summary.anomaly_score_quantiles ?? summary.score_quantiles);
  const diagnostics = recordOf(summary.diagnostics);
  const external = recordOf(summary.external_evaluation);
  const externalMetrics = recordOf(external.metrics);
  const confusion = Array.isArray(externalMetrics.confusion_matrix) ? externalMetrics.confusion_matrix : [];
  const [label, setLabel] = useState<"all" | "inlier" | "anomaly">("all");
  const [order, setOrder] = useState<"source_order" | "most_anomalous">("source_order");
  const [offset, setOffset] = useState(0);
  const [pageState, setPageState] = useState<{ key: string; page: AnomalyResultsPage } | null>(null);
  const [settledQueryKey, setSettledQueryKey] = useState("");
  const [errorState, setErrorState] = useState<{ key: string; message: string }>({ key: "", message: "" });
  const [downloading, setDownloading] = useState(false);
  const queryKey = JSON.stringify([sessionId, artifactId, offset, label, order]);
  const page = pageState?.key === queryKey ? pageState.page : null;
  const loading = Boolean(artifactId) && settledQueryKey !== queryKey;
  const error = !artifactId
    ? "The fitted-row artifact reference is missing from this run."
    : errorState.key === queryKey ? errorState.message : "";

  useEffect(() => {
    if (!artifactId) return;
    const controller = new AbortController();
    getAnomalyResults(token, sessionId, artifactId, offset, label, order, controller.signal)
      .then((next) => { setPageState({ key: queryKey, page: next }); setErrorState({ key: queryKey, message: "" }); })
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) { onUnauthorized?.(); return; }
        setErrorState({ key: queryKey, message: reason instanceof ApiError ? reason.message : "Fitted anomaly rows could not be loaded." });
      })
      .finally(() => { if (!controller.signal.aborted) setSettledQueryKey(queryKey); });
    return () => controller.abort();
  }, [token, sessionId, artifactId, offset, label, order, onUnauthorized, queryKey]);

  async function handleDownload() {
    setDownloading(true);
    try {
      const file = await downloadAnomalyResults(token, sessionId, artifactId);
      const url = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = file.filename || "anomaly_results.csv";
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized?.();
      else setErrorState({ key: queryKey, message: reason instanceof ApiError ? reason.message : "The anomaly results CSV could not be downloaded." });
    } finally {
      setDownloading(false);
    }
  }

  const processed = finite(summary.processed_rows) ?? result.processed_row_count;
  const anomalies = finite(summary.detected_anomaly_count);
  const inliers = finite(summary.inlier_count ?? distribution.inlier);
  const anomalyPercent = finite(summary.anomaly_percentage);
  const params = result.effective_parameters;
  const novelty = params.novelty;
  const duration = finite(result.execution_metadata.duration_seconds);
  const features = result.execution_metadata.feature_columns;
  const featureCount = Array.isArray(features) ? features.length : result.input_feature_count;

  return (
    <div className="anomaly-run-results">
      <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">ANOMALY DETECTION RESULTS</span><h2>Run summary</h2></div><Badge tone={result.output_scope === "fitted_rows" ? "green" : "amber"}>{result.output_scope ?? "No fitted rows"}</Badge></div>
        <dl className="results-overview-grid">
          <div><dt>Dataset</dt><dd>{datasetName}</dd></div>
          <div><dt>Algorithm</dt><dd>{result.estimator_name}</dd></div>
          <div><dt>Estimator ID</dt><dd><code>{result.estimator_id}</code></dd></div>
          <div><dt>Processed rows</dt><dd>{processed.toLocaleString(intlLocale(currentLocale()))}</dd></div>
          <div><dt>Selected features</dt><dd>{featureCount.toLocaleString(intlLocale(currentLocale()))}</dd></div>
          <div><dt>Run status</dt><dd>{runStatus}</dd></div>
          <div><dt>Data scope</dt><dd>{String(result.execution_metadata.source_row_scope ?? "unknown").replaceAll("_", " ")}</dd></div>
          {novelty !== undefined && <div><dt>LOF novelty</dt><dd>{novelty ? "On · unseen-row scoring" : "Off · fitted-row detection"}</dd></div>}
          {duration !== null && <div><dt>Execution time</dt><dd>{duration.toFixed(2)} s</dd></div>}
        </dl>
        {result.warnings.length > 0 && <Alert tone="warning" title="Run notes"><ul>{result.warnings.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul></Alert>}
      </Card>

      <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">SCORE SUMMARY</span><h2>Normal and anomalous observations</h2></div></div>
        <dl className="results-overview-grid">
          <div><dt>Total rows analyzed</dt><dd>{processed.toLocaleString(intlLocale(currentLocale()))}</dd></div>
          <div><dt>Normal observations</dt><dd>{inliers?.toLocaleString(intlLocale(currentLocale())) ?? "Unavailable"}</dd></div>
          <div><dt>Anomalous observations</dt><dd>{anomalies?.toLocaleString(intlLocale(currentLocale())) ?? "Unavailable"}</dd></div>
          <div><dt>Anomaly share</dt><dd>{anomalyPercent === null ? "Unavailable" : `${anomalyPercent.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 3 })}%`}</dd></div>
          <div><dt>Raw score method</dt><dd>{String(summary.raw_score_method ?? "Unavailable")}</dd></div>
          <div><dt>Raw score direction</dt><dd>{String(summary.raw_score_direction ?? "Unavailable").replaceAll("_", " ")}</dd></div>
          <div><dt>Decision threshold</dt><dd>{threshold.available === true ? fmt(threshold.anomaly_score_threshold) : "Unavailable"}</dd></div>
        </dl>
        <p className="results-ranking-note">Higher normalized anomaly scores mean more anomalous. Raw estimator scores and normalized anomaly scores are distinct; neither is a probability or confidence percentage. Scores from different estimator methods are not directly comparable.</p>
        {!!Object.keys(quantiles).length && <div className="results-detail-metrics"><h3>Normalized anomaly score quantiles</h3><ul>{Object.entries(quantiles).map(([name, value]) => <li key={name}><span>{name.toUpperCase()}</span><strong>{fmt(value)}</strong></li>)}</ul></div>}
        {!!Object.keys(diagnostics).length && <details className="analysis-studio-section"><summary><span className="analysis-studio-section-copy"><strong>Estimator diagnostics</strong><small>Values returned by the fitted anomaly estimator.</small></span></summary><pre>{JSON.stringify(diagnostics, null, 2)}</pre></details>}
        {!!Object.keys(params).length && <details className="analysis-studio-section"><summary><span className="analysis-studio-section-copy"><strong>Effective estimator parameters</strong><small>Values used by the fitted model.</small></span></summary><pre>{JSON.stringify(params, null, 2)}</pre></details>}
      </Card>

      {external.status === "completed" && <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">OPTIONAL EXTERNAL EVALUATION</span><h2>In-sample label comparison</h2></div><Badge tone="amber">Post-fit · in-sample</Badge></div>
        <p className="results-ranking-note">These metrics compare fitted-row detections with the explicitly mapped evaluation labels. They are not independent test-set performance.</p>
        <ul className="results-detail-metrics">{["precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision"].flatMap((name) => {
          const value = finite(externalMetrics[name]);
          return value === null ? [] : [<li key={name}><span>{name.replaceAll("_", " ")}</span><strong>{fmt(value)}</strong></li>];
        })}</ul>
        {confusion.length === 2 && <p className="results-ranking-note">Confusion matrix (normal, anomaly): [[{String(confusion[0])}], [{String(confusion[1])}]]</p>}
        {Array.isArray(external.warnings) && external.warnings.length > 0 && <ul>{external.warnings.map((item, index) => <li key={index}>{String(item)}</li>)}</ul>}
      </Card>}

      {result.output_scope === "fitted_rows" ? <Card className="results-section-card">
        <div className="results-section-heading"><div><span className="section-overline">FITTED ROW OUTPUTS</span><h2>Anomaly results by source row</h2></div><Button type="button" variant="outline" loading={downloading} disabled={loading || downloading} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void handleDownload(); }}>Download CSV</Button></div>
        <p className="results-ranking-note">Rows are paged from the owner-scoped result artifact. Source IDs, labels, raw scores and normalized scores remain aligned.</p>
        <div className="results-control-grid">
          <SelectField label="Filter rows" value={label} options={[{ label: "All observations", value: "all" }, { label: "Normal observations", value: "inlier" }, { label: "Anomalous observations", value: "anomaly" }]} onChange={(event) => { setLabel(event.currentTarget.value as typeof label); setOffset(0); }} />
          <SelectField label="Row order" value={order} options={[{ label: "Source order", value: "source_order" }, { label: "Most anomalous first", value: "most_anomalous" }]} onChange={(event) => { setOrder(event.currentTarget.value as typeof order); setOffset(0); }} />
        </div>
        {error && <Alert tone="error" title="Anomaly rows unavailable">{error}</Alert>}
        {loading && <p role="status">Loading anomaly rows…</p>}
        {page && <>
          <p className="results-section-caption">{page.total.toLocaleString(intlLocale(currentLocale()))} rows · {page.source_row_scope.replaceAll("_", " ")} scope · raw {page.raw_score_method} ({page.raw_score_direction.replaceAll("_", " ")})</p>
          {page.items.length ? <div className="results-table-scroll"><table className="results-table"><thead><tr><th>Fitted row</th><th>Source row ID</th><th>Model label</th><th>Raw score</th><th>Normalized anomaly score</th><th>Threshold classification</th></tr></thead><tbody>{page.items.map((item) => <tr key={item.row_index}><td data-label="Fitted row">{(item.row_index + 1).toLocaleString(intlLocale(currentLocale()))}</td><td data-label="Source row ID">{safeSourceId(item.source_row_id)}</td><td data-label="Model label">{item.model_label === -1 ? "−1 · anomaly" : "+1 · inlier"}</td><td data-label="Raw score">{fmt(item.raw_score)}</td><td data-label="Normalized anomaly score">{fmt(item.anomaly_score)}</td><td data-label="Threshold classification">{item.threshold_classification ?? "Unavailable"}</td></tr>)}</tbody></table></div> : <p className="results-unavailable-copy">No fitted-row anomaly output is available for this filter.</p>}
          <div className="playground-model-pagination"><span>Rows {page.total ? (page.offset + 1).toLocaleString(intlLocale(currentLocale())) : 0}–{Math.min(page.offset + page.items.length, page.total).toLocaleString(intlLocale(currentLocale()))} of {page.total.toLocaleString(intlLocale(currentLocale()))}</span><div><Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={offset === 0 || loading} onClick={() => setOffset((value) => Math.max(0, value - PAGE_SIZE))}>Previous</Button><Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={offset + PAGE_SIZE >= page.total || loading} onClick={() => setOffset((value) => value + PAGE_SIZE)}>Next</Button></div></div>
        </>}
      </Card> : <Alert tone="info" title="Fitted-row outputs are unavailable">{novelty ? "LOF novelty mode scores unseen rows and does not produce fitted-row labels." : "This execution did not return fitted-row anomaly labels and scores."}</Alert>}
      {!!Object.keys(featureSchema).length && <Card className="results-section-card"><h3>Fitted feature schema</h3><ul>{Object.entries(featureSchema).map(([name, dataType]) => <li key={name}><strong>{name}</strong> · {dataType}</li>)}</ul></Card>}
      <span className="sr-only">Run {runId}</span>
    </div>
  );
}
