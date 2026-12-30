"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useState } from "react";
import { Alert } from "@/components/ui/feedback";
import { SelectField } from "@/components/ui/form-controls";
import { Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { getClusteringVisualization } from "../results-api";
import type { ClusteringVisualizationResponse } from "@/types/api";

const COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
  "color-mix(in srgb, var(--chart-1) 55%, var(--chart-2))",
  "color-mix(in srgb, var(--chart-3) 55%, var(--chart-5))",
  "color-mix(in srgb, var(--chart-4) 55%, var(--chart-2))",
];

type VisualizationRequestState =
  | { key: string; state: "ready"; result: ClusteringVisualizationResponse }
  | { key: string; state: "error"; error: string }
  | { key: string; state: "cancelled" };

function numericFeatures(schema: Record<string, string>): string[] {
  return Object.entries(schema)
    .filter(([, dtype]) => /^(u?int|float|double|decimal|number)/i.test(dtype) && !/^bool/i.test(dtype))
    .map(([name]) => name);
}

function record(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

export function ClusteringVisualizationPanel({
  token,
  sessionId,
  runId,
  featureSchema,
  summary,
  onUnauthorized,
}: {
  token: string;
  sessionId: string;
  runId: string;
  featureSchema: Record<string, string>;
  summary: Record<string, unknown>;
  onUnauthorized: () => void;
}) {
  const numeric = useMemo(() => numericFeatures(featureSchema), [featureSchema]);
  const featureKey = JSON.stringify(numeric);
  const [axisSelection, setAxisSelection] = useState<{ featureKey: string; x: string; y: string }>({
    featureKey: "",
    x: "",
    y: "",
  });
  const axesMatchFeatures = axisSelection.featureKey === featureKey;
  const x = axesMatchFeatures && numeric.includes(axisSelection.x) ? axisSelection.x : numeric[0] ?? "";
  const defaultY = numeric.find((name) => name !== x) ?? "";
  const y = axesMatchFeatures && numeric.includes(axisSelection.y) && axisSelection.y !== x
    ? axisSelection.y
    : defaultY;
  const [visualizationState, setVisualizationState] = useState<VisualizationRequestState | null>(null);
  const requestKey = JSON.stringify([token, sessionId, runId, x, y]);
  const currentVisualizationState = visualizationState?.key === requestKey ? visualizationState : null;
  const result = currentVisualizationState?.state === "ready" ? currentVisualizationState.result : null;
  const loading = Boolean(x && y && x !== y) && currentVisualizationState === null;
  const error = currentVisualizationState?.state === "error" ? currentVisualizationState.error : "";

  useEffect(() => {
    if (!x || !y || x === y) return;
    const controller = new AbortController();
    getClusteringVisualization(token, sessionId, runId, x, y, controller.signal)
      .then((nextResult) => {
        if (!controller.signal.aborted) {
          setVisualizationState({ key: requestKey, state: "ready", result: nextResult });
        }
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        if (isApiCancelled(reason)) {
          setVisualizationState({ key: requestKey, state: "cancelled" });
          return;
        }
        if (reason instanceof ApiError && (reason.status === 401)) {
          setVisualizationState({ key: requestKey, state: "cancelled" });
          onUnauthorized();
        } else {
          setVisualizationState({
            key: requestKey,
            state: "error",
            error: reason instanceof ApiError ? reason.message : "Clustering visualization could not be loaded.",
          });
        }
      });
    return () => controller.abort();
  }, [onUnauthorized, requestKey, runId, sessionId, token, x, y]);

  const distribution = Object.entries(record(summary.cluster_size_distribution))
    .flatMap(([cluster, size]) => typeof size === "number" && Number.isFinite(size) ? [[cluster, size] as [string, number]] : []);
  const colors = new Map<string, string>();
  distribution.filter(([cluster]) => cluster !== "-1").forEach(([cluster], index) => colors.set(cluster, COLORS[index % COLORS.length]));
  colors.set("-1", "var(--text-muted)");

  const points = result?.data ?? [];
  const rangeX = points.length ? [Math.min(...points.map((point) => point.x)), Math.max(...points.map((point) => point.x))] : [0, 1];
  const rangeY = points.length ? [Math.min(...points.map((point) => point.y)), Math.max(...points.map((point) => point.y))] : [0, 1];
  const width = 720;
  const height = 340;
  const pad = { left: 58, right: 20, top: 20, bottom: 48 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const xSpan = rangeX[1] - rangeX[0] || 1;
  const ySpan = rangeY[1] - rangeY[0] || 1;
  const metrics = record(record(summary).metrics);
  const metricLabels: Record<string, string> = {
    silhouette_score: "Silhouette Score",
    calinski_harabasz_score: "Calinski–Harabasz Index",
    davies_bouldin_score: "Davies–Bouldin Index",
    inertia: "Inertia",
  };
  const validMetrics = Object.entries(metrics).flatMap(([name, value]) => typeof value === "number" && Number.isFinite(value) && metricLabels[name.toLowerCase().replaceAll(" ", "_")] ? [[metricLabels[name.toLowerCase().replaceAll(" ", "_")], value] as [string, number]] : []);
  const noise = typeof summary.noise_count === "number" ? summary.noise_count : 0;
  const total = result?.row_count ?? 0;
  const centers = result?.centers ?? [];

  return (
    <Card className="visualization-card clustering-visualization-card">
      <div className="results-section-heading"><div><span className="section-overline">VISUALIZATION LAB</span><h2>Clustering Views</h2></div></div>
      <p className="results-ranking-note">Cluster labels color fitted observations. DBSCAN noise is shown separately. Scatter axes are two selected source features; no projection or new model is fitted for this view.</p>
      <div className="clustering-visualization-metrics">
        {validMetrics.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 5 })}</strong></div>)}
        {distribution.filter(([cluster]) => cluster !== "-1").map(([cluster, count]) => <div key={cluster}><span>Cluster {cluster} proportion</span><strong>{total ? `${(count / total * 100).toFixed(1)}%` : "Unavailable"}</strong></div>)}
        {noise > 0 && <div><span>Noise proportion</span><strong>{total ? `${(noise / total * 100).toFixed(1)}%` : "Unavailable"}</strong></div>}
      </div>
      <div className="clustering-visualization-distribution" aria-label="Cluster size distribution">
        <h3>Cluster size distribution</h3>
        {distribution.length ? distribution.map(([cluster, count]) => <div className="clustering-size-row" key={cluster}><span>{cluster === "-1" ? "Noise" : `Cluster ${cluster}`}</span><div className="clustering-size-track" role="img" aria-label={`${count} observations`}><span style={{ width: `${total ? Math.min(100, count / total * 100) : 0}%`, backgroundColor: colors.get(cluster) }} /></div><strong>{count.toLocaleString(intlLocale(currentLocale()))}</strong></div>) : <p>No cluster distribution is available.</p>}
      </div>
      {numeric.length < 2 ? <Alert tone="info" title="Scatter plot unavailable">This fitted run has fewer than two numeric input features. The cluster distribution remains available above.</Alert> : <>
        <div className="visualization-toolbar">
          <SelectField label="X feature" value={x} options={numeric.map((name) => ({ label: name, value: name }))} onChange={(event) => {
            const nextX = event.currentTarget.value;
            setAxisSelection({ featureKey, x: nextX, y: y === nextX ? numeric.find((name) => name !== nextX) ?? "" : y });
          }} />
          <SelectField label="Y feature" value={y} options={numeric.filter((name) => name !== x).map((name) => ({ label: name, value: name }))} onChange={(event) => {
            setAxisSelection({ featureKey, x, y: event.currentTarget.value });
          }} />
        </div>
        {error && <Alert tone="error" title="Scatter data unavailable">{error}</Alert>}
        {loading && <p role="status">Preparing a bounded, source-aligned sample…</p>}
        {points.length > 0 && <div className="visualization-chart-scroll"><svg className="visualization-chart clustering-scatter" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Fitted observations clustered by ${x} and ${y}`}>
          <line x1={pad.left} y1={pad.top + plotHeight} x2={pad.left + plotWidth} y2={pad.top + plotHeight} stroke="currentColor" opacity=".55" />
          <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + plotHeight} stroke="currentColor" opacity=".55" />
          {points.map((point) => <circle key={`${point.row_index}-${point.cluster_id}`} cx={pad.left + (point.x - rangeX[0]) / xSpan * plotWidth} cy={pad.top + (1 - (point.y - rangeY[0]) / ySpan) * plotHeight} r="3.4" fill={colors.get(String(point.cluster_id)) ?? COLORS[Math.abs(point.cluster_id) % COLORS.length]} fillOpacity=".72"><title>{`Source row ${String(point.source_row_id)} · ${point.cluster_id === -1 ? "Noise" : `Cluster ${point.cluster_id}`} · ${x}: ${point.x} · ${y}: ${point.y}`}</title></circle>)}
          <text x={pad.left + plotWidth / 2} y={height - 10} textAnchor="middle">{x}</text>
          <text x="16" y={pad.top + plotHeight / 2} textAnchor="middle" transform={`rotate(-90 16 ${pad.top + plotHeight / 2})`}>{y}</text>
        </svg></div>}
        {result && <p className="results-ranking-note">Showing {result.sample_count.toLocaleString(intlLocale(currentLocale()))} of {result.row_count.toLocaleString(intlLocale(currentLocale()))} fitted rows · {result.source_row_scope.replaceAll("_", " ")} · deterministic bounded sample. {result.limitations.join(" ")}</p>}
      </>}
      {centers.length > 0 && <div className="clustering-centers"><h3>Available cluster centers</h3><p className="results-ranking-note">Coordinates use the fitted, preprocessed feature space. This table is capped to 50 centers and 20 dimensions.</p><div className="results-table-scroll"><table className="results-table"><thead><tr><th scope="col">Cluster</th>{result?.center_dimensions.map((name) => <th scope="col" key={name}>{name}</th>)}</tr></thead><tbody>{centers.map((center) => <tr key={center.cluster_id}><th scope="row">{center.cluster_id}</th>{result?.center_dimensions.map((name) => <td key={name} data-label={name}>{center.coordinates[name]?.toLocaleString(intlLocale(currentLocale()), { maximumFractionDigits: 4 }) ?? "—"}</td>)}</tr>)}</tbody></table></div>{result?.centers_truncated && <p className="results-ranking-note">Additional center rows or dimensions are available only in the fitted model artifact.</p>}</div>}
      {result && result.sampled && <p className="results-ranking-note">Scatter plot sample size is bounded to protect browser and server memory.</p>}
    </Card>
  );
}
