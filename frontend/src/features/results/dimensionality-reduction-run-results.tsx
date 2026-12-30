"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ChevronLeft, ChevronRight, Download, ExternalLink } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import {
  downloadDimensionalityReductionResults,
  getDimensionalityReductionResults,
  getDimensionalityReductionSummary,
} from "./results-api";
import type { AnalysisRunStatus, DimensionalityReductionResultsPage, DimensionalityReductionSummary } from "@/types/api";

const PAGE_SIZE = 100;
const COMPONENT_PAGE_SIZE = 12;

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function displayNumber(value: unknown, digits = 6): string {
  const number = numberValue(value);
  return number === null ? "Unavailable" : number.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: digits });
}

export function DimensionalityReductionRunResults({
  token,
  sessionId,
  datasetName,
  run,
  onUnauthorized,
}: {
  token: string;
  sessionId: string;
  datasetName: string;
  run: AnalysisRunStatus;
  onUnauthorized: () => void;
}) {
  const result = run.targetless_result;
  const resultArtifactId = result?.result_artifact_id ?? "";
  const modelArtifactId = result?.model_artifact_id ?? "";
  const [summaryState, setSummaryState] = useState<{ key: string; data?: DimensionalityReductionSummary; error?: string } | null>(null);
  const [pageState, setPageState] = useState<{ key: string; data: DimensionalityReductionResultsPage } | null>(null);
  const [pageSettled, setPageSettled] = useState("");
  const [pageError, setPageError] = useState("");
  const [offset, setOffset] = useState(0);
  const [componentOffset, setComponentOffset] = useState(0);
  const [downloading, setDownloading] = useState(false);
  const summaryKey = `${sessionId}:${resultArtifactId}`;
  const pageKey = `${summaryKey}:${offset}:${componentOffset}`;
  const summary = summaryState?.key === summaryKey ? summaryState.data : undefined;
  const page = pageState?.key === pageKey ? pageState.data : undefined;
  const loadingPage = Boolean(resultArtifactId) && pageSettled !== pageKey;
  const duration = numberValue(result?.execution_metadata.duration_seconds);
  const stats = result?.dimensionality_reduction_summary?.estimator_statistics ?? {};
  const varianceTotal = numberValue(stats.explained_variance_ratio__sum);
  const reconstructionError = numberValue(stats.reconstruction_error);
  const iterations = numberValue(stats.n_iter);

  useEffect(() => {
    if (!resultArtifactId) return;
    const controller = new AbortController();
    getDimensionalityReductionSummary(token, sessionId, resultArtifactId, controller.signal)
      .then((data) => setSummaryState({ key: summaryKey, data }))
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
        else setSummaryState({ key: summaryKey, error: reason instanceof ApiError ? reason.message : "The dimensionality reduction summary could not be loaded." });
      });
    return () => controller.abort();
  }, [onUnauthorized, resultArtifactId, sessionId, summaryKey, token]);

  useEffect(() => {
    if (!resultArtifactId) return;
    const controller = new AbortController();
    getDimensionalityReductionResults(token, sessionId, resultArtifactId, offset, componentOffset, controller.signal)
      .then((data) => { setPageState({ key: pageKey, data }); setPageError(""); })
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
        else setPageError(reason instanceof ApiError ? reason.message : "The fitted projection rows could not be loaded.");
      })
      .finally(() => { if (!controller.signal.aborted) setPageSettled(pageKey); });
    return () => controller.abort();
  }, [componentOffset, offset, onUnauthorized, pageKey, resultArtifactId, sessionId, token]);

  if (!result || result.task_type !== "dimensionality_reduction") return null;

  async function handleDownload() {
    if (!resultArtifactId || downloading) return;
    setDownloading(true);
    try {
      const file = await downloadDimensionalityReductionResults(token, sessionId, resultArtifactId);
      const url = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = file.filename || "dimensionality_reduction_results.csv";
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) {
      if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized();
      else setPageError(reason instanceof ApiError ? reason.message : "The projection CSV could not be downloaded.");
    } finally {
      setDownloading(false);
    }
  }

  const totalComponents = summary?.component_count ?? result.dimensionality_reduction_summary?.output_component_count ?? 0;
  const componentStart = page?.component_names.length ? componentOffset + 1 : 0;
  const componentEnd = page?.component_names.length ? componentOffset + page.component_names.length : 0;
  const playgroundHref = modelArtifactId
    ? `/workspace/playground?dr_model_id=${encodeURIComponent(modelArtifactId)}&dr_session_id=${encodeURIComponent(sessionId)}`
    : null;

  return <div className="dimensionality-reduction-run-results">
    <Card className="results-section-card">
      <div className="results-section-heading"><div><span className="section-overline">DIMENSIONALITY REDUCTION</span><h2>Projection summary</h2></div><Badge tone="green">{run.status}</Badge></div>
      <dl className="results-overview-grid">
        <div><dt>Dataset</dt><dd>{datasetName}</dd></div>
        <div><dt>Estimator</dt><dd>{result.estimator_name}</dd></div>
        <div><dt>Estimator ID</dt><dd><code>{result.estimator_id}</code></dd></div>
        <div><dt>Fitted rows</dt><dd>{result.dimensionality_reduction_summary?.fitted_row_count.toLocaleString(intlLocale(currentLocale())) ?? result.processed_row_count.toLocaleString(intlLocale(currentLocale()))}</dd></div>
        <div><dt>Selected input features</dt><dd>{result.dimensionality_reduction_summary?.raw_selected_feature_count.toLocaleString(intlLocale(currentLocale())) ?? "Unavailable"}</dd></div>
        <div><dt>Prepared features</dt><dd>{result.dimensionality_reduction_summary?.prepared_feature_count.toLocaleString(intlLocale(currentLocale())) ?? "Unavailable"}</dd></div>
        <div><dt>Output components</dt><dd>{totalComponents ? totalComponents.toLocaleString(intlLocale(currentLocale())) : "Unavailable"}</dd></div>
        <div><dt>Output shape</dt><dd>{summary ? `${summary.output_shape[0].toLocaleString(intlLocale(currentLocale()))} × ${summary.output_shape[1].toLocaleString(intlLocale(currentLocale()))}` : "Unavailable"}</dd></div>
        <div><dt>Source-row scope</dt><dd>{(summary?.source_row_scope ?? result.dimensionality_reduction_summary?.source_row_scope ?? "unknown").replaceAll("_", " ")}</dd></div>
        <div><dt>Execution duration</dt><dd>{duration === null ? "Unavailable" : `${duration.toFixed(2)} s`}</dd></div>
      </dl>
      {varianceTotal !== null && <p className="results-ranking-note">Sum of explained variance ratios reported by this estimator: {displayNumber(varianceTotal * 100, 3)}%. This appears only when the estimator exposes explained variance.</p>}
      {reconstructionError !== null && <p className="results-ranking-note">Fitted reconstruction error: {displayNumber(reconstructionError)}.</p>}
      {iterations !== null && <p className="results-ranking-note">FastICA iterations: {iterations.toLocaleString(intlLocale(currentLocale()))} · convergence: {stats.converged === true ? "converged" : stats.converged === false ? "not converged" : "not reported"}.</p>}
      {result.warnings.length > 0 && <Alert tone="warning" title="Run notes"><ul>{result.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul></Alert>}
      {playgroundHref && <Link className="button button-outline" href={playgroundHref}>Open fitted model in Playground <ExternalLink size={14} aria-hidden="true" /></Link>}
      <a className="button button-outline" href="#dimensionality-reduction-visualization">Open in Visualization Lab <ExternalLink size={14} aria-hidden="true" /></a>
    </Card>

    <Card className="results-section-card">
      <div className="results-section-heading"><div><span className="section-overline">FITTED TRANSFORM OUTPUT</span><h2>Projected values by source row</h2></div><Button type="button" variant="outline" loading={downloading} disabled={!resultArtifactId || downloading} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void handleDownload(); }}>Export CSV</Button></div>
      <p className="results-ranking-note">Values are component coordinates in the fitted transformed space. They are not predictions or probabilities. CSV export streams all components and source row IDs.</p>
      {!resultArtifactId && <Alert tone="error" title="Result artifact unavailable">This run does not contain a verified dimensionality reduction result artifact.</Alert>}
      {summaryState?.key === summaryKey && summaryState.error && <Alert tone="error" title="Projection summary unavailable">{summaryState.error}</Alert>}
      {pageError && <Alert tone="error" title="Projection rows unavailable">{pageError}</Alert>}
      {loadingPage && <p role="status">Loading projected rows…</p>}
      {page && <>
        <p className="results-section-caption">{page.total.toLocaleString(intlLocale(currentLocale()))} fitted rows · {componentStart.toLocaleString(intlLocale(currentLocale()))}–{componentEnd.toLocaleString(intlLocale(currentLocale()))} of {totalComponents.toLocaleString(intlLocale(currentLocale()))} components · {page.source_row_scope.replaceAll("_", " ")} scope</p>
        {page.items.length ? <div className="results-table-scroll"><table className="results-table"><thead><tr><th scope="col">Fitted row</th><th scope="col">Source row ID</th>{page.component_names.map((name) => <th scope="col" key={name}>{name}</th>)}</tr></thead><tbody>{page.items.map((item) => <tr key={item.row_index}><td data-label="Fitted row">{(item.row_index + 1).toLocaleString(intlLocale(currentLocale()))}</td><td data-label="Source row ID">{String(item.source_row_id ?? "Unavailable")}</td>{page.component_names.map((name) => <td key={name} data-label={name}>{displayNumber(item.values[name])}</td>)}</tr>)}</tbody></table></div> : <p className="results-unavailable-copy">No fitted projection rows are available for this page.</p>}
        <div className="playground-model-pagination"><span>Rows {page.total ? (page.offset + 1).toLocaleString(intlLocale(currentLocale())) : 0}–{Math.min(page.offset + page.items.length, page.total).toLocaleString(intlLocale(currentLocale()))} of {page.total.toLocaleString(intlLocale(currentLocale()))}</span><div><Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={offset === 0 || loadingPage} onClick={() => setOffset((value) => Math.max(0, value - PAGE_SIZE))}>Previous rows</Button><Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={offset + PAGE_SIZE >= page.total || loadingPage} onClick={() => setOffset((value) => value + PAGE_SIZE)}>Next rows</Button></div></div>
        {totalComponents > COMPONENT_PAGE_SIZE && <div className="playground-model-pagination"><span>Components {componentStart}–{componentEnd} of {totalComponents.toLocaleString(intlLocale(currentLocale()))}</span><div><Button type="button" variant="outline" leadingIcon={<ChevronLeft size={14} aria-hidden="true" />} disabled={componentOffset === 0 || loadingPage} onClick={() => setComponentOffset((value) => Math.max(0, value - COMPONENT_PAGE_SIZE))}>Previous components</Button><Button type="button" variant="outline" leadingIcon={<ChevronRight size={14} aria-hidden="true" />} disabled={componentOffset + COMPONENT_PAGE_SIZE >= totalComponents || loadingPage} onClick={() => setComponentOffset((value) => value + COMPONENT_PAGE_SIZE)}>Next components</Button></div></div>}
      </>}
    </Card>
  </div>;
}
