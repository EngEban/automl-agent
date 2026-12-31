"use client";
import { desktopAwareSessionMessage } from "@/lib/runtime";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useState } from "react";
import { Alert } from "@/components/ui/feedback";
import { SelectField } from "@/components/ui/form-controls";
import { Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { getAnomalyVisualization } from "../results-api";
import type { AnomalyVisualizationResponse } from "@/types/api";

function recordOf(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

const COLORS = { inlier: "var(--status-success)", anomaly: "var(--status-failed)" };

export function AnomalyVisualizationPanel({ token, sessionId, runId, onUnauthorized }: {
  token: string;
  sessionId: string;
  runId: string;
  onUnauthorized?: () => void;
}) {
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const [queryState, setQueryState] = useState<{ key: string; status: "loaded" | "error"; response?: AnomalyVisualizationResponse; error?: string } | null>(null);
  const queryKey = JSON.stringify([sessionId, runId, x, y]);
  const response = queryState?.key === queryKey ? queryState.response ?? null : null;
  const loading = queryState?.key !== queryKey;
  const error = queryState?.key === queryKey && queryState.status === "error" ? queryState.error ?? "Anomaly visualization could not be loaded." : "";

  useEffect(() => {
    const controller = new AbortController();
    getAnomalyVisualization(token, sessionId, runId, x || undefined, y || undefined, controller.signal)
      .then((next) => {
        setQueryState({ key: queryKey, status: "loaded", response: next });
        if (!x && next.features.length) setX(next.features[0]);
        if (x && !next.features.includes(x)) setX("");
        if (y && !next.features.includes(y)) setY("");
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) {
          setQueryState({ key: queryKey, status: "error", error: desktopAwareSessionMessage("Sign in again to load this anomaly visualization.") });
          onUnauthorized?.();
          return;
        }
        setQueryState({ key: queryKey, status: "error", error: reason instanceof ApiError ? reason.message : "Anomaly visualization could not be loaded." });
      });
    return () => controller.abort();
  }, [token, sessionId, runId, x, y, onUnauthorized, queryKey]);

  const scoreRange = useMemo(() => {
    const values = response?.score_histogram ?? [];
    if (!values.length) return { min: 0, max: 1 };
    return { min: Math.min(...values.map((item) => item.start)), max: Math.max(...values.map((item) => item.end)) };
  }, [response?.score_histogram]);
  const threshold = recordOf(response?.threshold);
  const thresholdScore = typeof threshold.anomaly_score_threshold === "number" && Number.isFinite(threshold.anomaly_score_threshold) ? threshold.anomaly_score_threshold : null;
  const thresholdPosition = thresholdScore === null || scoreRange.max === scoreRange.min
    ? null
    : Math.max(0, Math.min(100, (thresholdScore - scoreRange.min) / (scoreRange.max - scoreRange.min) * 100));
  const external = recordOf(response?.external_evaluation);
  const externalMetrics = recordOf(external.metrics);
  const featureOptions = (response?.features ?? []).map((feature) => ({ label: feature, value: feature }));
  const plotPoints = (response?.data ?? []).flatMap((point) => {
    const xv = point.x_value;
    const yv = y ? point.y_value : point.anomaly_score;
    return xv !== null && xv !== undefined && yv !== null && yv !== undefined && Number.isFinite(xv) && Number.isFinite(yv)
      ? [{ point, xv, yv }]
      : [];
  });
  const plotMinX = plotPoints.length ? Math.min(...plotPoints.map((item) => item.xv)) : 0;
  const plotMaxX = plotPoints.length ? Math.max(...plotPoints.map((item) => item.xv)) : 1;
  const plotMinY = plotPoints.length ? Math.min(...plotPoints.map((item) => item.yv)) : 0;
  const plotMaxY = plotPoints.length ? Math.max(...plotPoints.map((item) => item.yv)) : 1;

  return <Card className="visualization-card anomaly-visualization-card">
    <div className="results-section-heading"><div><span className="section-overline">VISUALIZATION LAB</span><h2>Anomaly detection views</h2></div></div>
    <p className="results-ranking-note">Normalized score orientation: higher means more anomalous. The score is not a probability. Feature points use a bounded sample aligned to fitted source-row IDs.</p>
    {error && <Alert tone="error" title="Anomaly visualization unavailable">{error}</Alert>}
    {loading && <p role="status">Loading bounded anomaly summaries…</p>}
    {response && <>
      <div className="clustering-visualization-metrics">
        <div><span>Normal observations</span><strong>{(response.distribution.inlier ?? 0).toLocaleString(intlLocale(currentLocale()))}</strong></div>
        <div><span>Anomalous observations</span><strong>{(response.distribution.anomaly ?? 0).toLocaleString(intlLocale(currentLocale()))}</strong></div>
        <div><span>Anomaly share</span><strong>{response.anomaly_percentage === null ? "Unavailable" : `${response.anomaly_percentage.toFixed(2)}%`}</strong></div>
        <div><span>Sample</span><strong>{response.sample_count.toLocaleString(intlLocale(currentLocale()))} / {response.row_count.toLocaleString(intlLocale(currentLocale()))}</strong></div>
      </div>
      {!response.fitted_row_outputs_available ? <Alert tone="info" title="Fitted-row scores are unavailable">LOF novelty mode fits a reference model but does not score its fitted rows. Score unseen records from Playground to inspect returned scores.</Alert> : <>
        <section className="results-section-card">
          <h3>Normalized anomaly score distribution</h3>
          <p className="results-ranking-note">Model method: {response.model_score_method ?? "Unavailable"} · raw direction: {response.model_score_direction?.replaceAll("_", " ") ?? "Unavailable"}.</p>
          <div className="anomaly-histogram" role="img" aria-label="Histogram of normalized anomaly scores. Higher values indicate more anomalous observations.">
            {response.score_histogram.map((bin, index) => {
              const max = Math.max(1, ...response.score_histogram.map((item) => item.count));
              const width = `${Math.max(1, 100 / response.score_histogram.length)}%`;
              return <div className="anomaly-histogram-bin" key={`${bin.start}-${index}`} title={`${bin.count} rows · ${bin.start.toPrecision(4)}–${bin.end.toPrecision(4)}`} style={{ width }}><span style={{ height: `${Math.max(1, bin.count / max * 100)}%` }} /></div>;
            })}
            {thresholdPosition !== null && <i className="anomaly-threshold-marker" style={{ left: `${thresholdPosition}%` }} aria-label="Decision threshold" />}
          </div>
          <div className="anomaly-histogram-axis"><span>{scoreRange.min.toPrecision(4)}</span><span>{thresholdScore === null ? "No threshold supplied" : `Threshold ${thresholdScore.toPrecision(4)}`}</span><span>{scoreRange.max.toPrecision(4)} · more anomalous</span></div>
        </section>
        <section className="results-section-card">
          <h3>Score quantiles</h3>
          <ul className="results-detail-metrics">{Object.entries(response.score_quantiles).map(([name, value]) => <li key={name}><span>{name.toUpperCase()}</span><strong>{value.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 5 })}</strong></li>)}</ul>
        </section>
        <section className="results-section-card">
          <div className="results-section-heading"><div><h3>{y ? "Two-feature anomaly view" : "Feature versus anomaly score"}</h3></div></div>
          <div className="results-control-grid"><SelectField label="Horizontal feature" value={x} options={featureOptions} onChange={(event) => { setX(event.currentTarget.value); if (event.currentTarget.value === y) setY(""); }} /><SelectField label="Second feature (optional)" value={y} options={[{ label: "Plot feature against anomaly score", value: "" }, ...featureOptions.filter((item) => item.value !== x)]} onChange={(event) => setY(event.currentTarget.value)} /></div>
          {!response.data.length ? <p className="results-unavailable-copy">No bounded points are available for the selected features.</p> : <div className="visualization-chart-scroll"><svg viewBox="0 0 800 360" className="visualization-chart anomaly-scatter" role="img" aria-label={y ? `Observations by ${x} and ${y}, colored by anomaly label` : `${x} plotted against normalized anomaly score`}>
            <line x1="58" y1="315" x2="780" y2="315" stroke="currentColor" opacity=".25"/><line x1="58" y1="20" x2="58" y2="315" stroke="currentColor" opacity=".25"/>
            {plotPoints.map(({ point, xv, yv }) => {
              const cx = 65 + ((xv - plotMinX) / (plotMaxX - plotMinX || 1)) * 700;
              const cy = 305 - ((yv - plotMinY) / (plotMaxY - plotMinY || 1)) * 275;
              return <circle key={point.row_index} cx={cx} cy={cy} r="3.4" fill={COLORS[point.normalized_label]} opacity=".72"><title>{point.normalized_label} · score {point.anomaly_score.toPrecision(4)} · source row {String(point.source_row_id)}</title></circle>;
            })}
            {!y && thresholdScore !== null && thresholdScore >= plotMinY && thresholdScore <= plotMaxY && <line x1="58" x2="780" y1={305 - ((thresholdScore - plotMinY) / (plotMaxY - plotMinY || 1)) * 275} y2={305 - ((thresholdScore - plotMinY) / (plotMaxY - plotMinY || 1)) * 275} stroke="var(--status-failed)" strokeDasharray="5 4" strokeWidth="2"><title>Normalized anomaly score threshold</title></line>}
          </svg></div>}
          <p className="results-ranking-note">{y ? `${x} vs ${y}; colors show model labels.` : `Horizontal axis: ${x}. Vertical position: normalized anomaly score.`} Green means normal observation; red means anomalous observation.</p>
        </section>
        <section className="results-section-card"><h3>Top anomalous observations</h3><div className="results-table-scroll"><table className="results-table"><thead><tr><th>Fitted row</th><th>Source row ID</th><th>Model label</th><th>Normalized anomaly score</th></tr></thead><tbody>{response.top_anomalies.slice(0, 25).map((point) => <tr key={point.row_index}><td data-label="Fitted row">{(point.row_index + 1).toLocaleString(intlLocale(currentLocale()))}</td><td data-label="Source row ID">{point.source_row_id == null ? "Unavailable" : String(point.source_row_id)}</td><td data-label="Model label">{point.normalized_label}</td><td data-label="Normalized anomaly score">{point.anomaly_score.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 6 })}</td></tr>)}</tbody></table></div></section>
        {external.status === "completed" && <section className="results-section-card"><h3>Optional in-sample evaluation</h3><p className="results-ranking-note">Post-fit evaluation from explicitly supplied labels; these values are not independent holdout metrics.</p><div className="clustering-visualization-metrics">{["precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision"].flatMap((name) => { const value = externalMetrics[name]; return typeof value === "number" && Number.isFinite(value) ? [<div key={name}><span>{name.replaceAll("_", " ")}</span><strong>{value.toFixed(4)}</strong></div>] : []; })}</div></section>}
      </>}
      {response.limitations.map((item) => <p className="results-ranking-note" key={item}>{item}</p>)}
    </>}
  </Card>;
}
