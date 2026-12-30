"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useState } from "react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { DimensionalityReductionVisualization } from "@/types/api";
import { getCompositeVisualization, getDimensionalityReductionVisualization } from "../results-api";
import { clusterColor, compositeProjectionMatches, decimatePoints, finiteValues, projectionDisplayState, projectionRange, selectComponent, type ComponentSelection } from "./dimensionality-reduction-visualization-state";

function format(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString(intlLocale(currentLocale()), { maximumSignificantDigits: 5 }) : "Unavailable";
}

function Diagnostics({ data }: { data: DimensionalityReductionVisualization }) {
  const diagnostics = data.diagnostics;
  // FE-5: bound diagnostics DOM for very wide component counts.
  const ratios = finiteValues(diagnostics.explained_variance_ratio).slice(0, 100);
  const cumulative = finiteValues(diagnostics.cumulative_explained_variance);
  const eigenvalues = finiteValues(diagnostics.kernel_eigenvalues);
  if (typeof diagnostics.centered === "boolean") return <section className="results-section-card">
    <h3>Explained variance</h3>
    <p className="results-ranking-note">{diagnostics.centered ? "PCA centers the prepared input." : "Truncated SVD does not center the input like PCA."} Total ratio {format(diagnostics.ratio_total)}. Showing {ratios.length} of {format(diagnostics.ratio_count)} component ratios.</p>
    {ratios.length > 0 && <div className="visualization-chart-scroll"><svg className="visualization-chart" viewBox="0 0 540 180" role="img" aria-label="Explained variance ratios by component">
      <path d="M 34 12 V 148 H 530" fill="none" stroke="currentColor" opacity=".55" />
      {ratios.map((ratio, index) => <rect key={index} x={36 + index * 490 / ratios.length} y={148 - Math.max(0, Math.min(1, ratio)) * 130} width={0.8 * 490 / ratios.length} height={Math.max(0, Math.min(1, ratio)) * 130} fill="var(--chart-1)"><title>{`Component ${index + 1}: ratio ${format(ratio)}, cumulative ${format(cumulative[index])}`}</title></rect>)}
      <text x="270" y="172" textAnchor="middle">Component</text>
    </svg></div>}
    {ratios.length > 0 && <div className="results-table-scroll"><table className="results-table"><thead><tr><th>Component</th><th>Ratio</th><th>Cumulative</th></tr></thead><tbody>{ratios.map((ratio, index) => <tr key={index}><td data-label="Component">{index + 1}</td><td data-label="Ratio">{format(ratio)}</td><td data-label="Cumulative">{format(cumulative[index])}</td></tr>)}</tbody></table></div>}
  </section>;
  if (data.estimator_id === "dimensionality_reduction.kernel_pca") return <section className="results-section-card">
    <h3>Kernel eigenvalues</h3><p>These describe the centered kernel representation. Standard PCA explained variance is unavailable.</p>
    {eigenvalues.length ? <p>{eigenvalues.map(format).join(", ")}</p> : <p>Eigenvalues unavailable.</p>}
  </section>;
  if (data.estimator_id === "dimensionality_reduction.nmf") return <section className="results-section-card">
    <h3>NMF diagnostics</h3><p>Reconstruction error {format(diagnostics.reconstruction_error)}. NMF requires non-negative input.</p>
  </section>;
  if (data.estimator_id === "dimensionality_reduction.fast_ica") return <section className="results-section-card">
    <h3>FastICA diagnostics</h3><p>Convergence {diagnostics.converged === true ? "reported" : diagnostics.converged === false ? "not reached" : "unavailable"} · iterations {format(diagnostics.n_iter)}.</p>
    <p>Component matrix shape {finiteValues(diagnostics.components_shape).join(" × ") || "Unavailable"} · mixing matrix shape {finiteValues(diagnostics.mixing_shape).join(" × ") || "Unavailable"}.</p>
    <p>ICA signs and ordering can change between fits and do not establish stable feature rankings.</p>
  </section>;
  return null;
}

export function DimensionalityReductionVisualizationPanel({ token, sessionId, runId, onUnauthorized, composition }: {
  token: string; sessionId: string; runId: string; onUnauthorized?: () => void;
  composition?: { drResultId: string | null; clusteringResultId: string | null };
}) {
  const [selection, setSelection] = useState<ComponentSelection>({ x: 0, y: null });
  const [state, setState] = useState<{ key: string; data?: DimensionalityReductionVisualization; error?: string } | null>(null);
  const [selectedRow, setSelectedRow] = useState<{ key: string; index: number } | null>(null);
  const [rowInput, setRowInput] = useState("");
  const [attempt, setAttempt] = useState(0);
  const key = JSON.stringify([sessionId, runId, selection.x, selection.y, attempt]);
  const data = state?.key === key ? state.data : undefined;
  const names = state?.data?.component_names ?? [];
  const display = projectionDisplayState(key, state);
  useEffect(() => {
    const controller = new AbortController();
    const request = composition
      ? getCompositeVisualization(token, sessionId, runId, selection.x, selection.y, controller.signal)
      : getDimensionalityReductionVisualization(token, sessionId, runId, selection.x, selection.y, controller.signal);
    request
      .then((next) => {
        if (composition && !compositeProjectionMatches(next, composition)) {
          setState({ key, error: "The composite sample does not match the selected stage artifacts." });
          return;
        }
        if (!controller.signal.aborted) setState({ key, data: next });
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        if (reason instanceof ApiError && (reason.status === 401)) onUnauthorized?.();
        setState({ key, error: reason instanceof ApiError ? reason.message : "The fitted projection could not be loaded." });
      });
    return () => controller.abort();
  }, [token, sessionId, runId, selection.x, selection.y, key, onUnauthorized, composition]);

  const points = data?.data ?? [];
  const clusters = composition ? [...new Set(points.flatMap((point) => point.cluster_id === undefined ? [] : [point.cluster_id]))].sort((a, b) => a - b) : [];
  const [minX, maxX] = projectionRange(points.map((point) => point.x));
  const [minY, maxY] = projectionRange(points.map((point) => point.y ?? 0));
  const active = selectedRow?.key === key ? points.find((point) => point.row_index === selectedRow.index) : undefined;
  const renderedPoints = decimatePoints(points, undefined, active?.row_index);
  const options = names.map((name, index) => ({ label: name, value: String(index) }));
  const currentY = data?.y_index ?? selection.y ?? (names.length > 1 ? (selection.x === 0 ? 1 : 0) : null);
  function change(axis: "x" | "y", index: number) {
    setSelection((current) => selectComponent(names.length, current, axis, index));
    setSelectedRow(null);
    setRowInput("");
  }
  function inspectRow(value: string) {
    setRowInput(value);
    const rowNumber = Number(value);
    if (!Number.isInteger(rowNumber) || rowNumber < 1) {
      setSelectedRow(null);
      return;
    }
    const point = points.find((candidate) => candidate.row_index === rowNumber - 1);
    setSelectedRow(point ? { key, index: point.row_index } : null);
  }
  return <Card className="visualization-card" id="dimensionality-reduction-visualization">
    <div className="results-section-heading"><div><span className="section-overline">VISUALIZATION LAB</span><h2>Dimensionality reduction</h2></div></div>
    <p className="results-ranking-note">{composition ? "Fitted coordinates are colored by their aligned cluster assignments." : "Component coordinates represent the fitted projection. Source-feature coloring is unavailable because the original dataset may no longer match the fitted rows. The current chart supports two axes."}</p>
    {names.length > 0 && <div className="visualization-toolbar">
      <SelectField label="X component" value={String(selection.x)} options={options} onChange={(event) => change("x", Number(event.currentTarget.value))} />
      {names.length > 1 && currentY !== null && <SelectField label="Y component" value={String(currentY)} options={options.filter((option) => option.value !== String(selection.x))} onChange={(event) => change("y", Number(event.currentTarget.value))} />}
    </div>}
    {display === "loading" && <p role="status">Loading bounded projection sample…</p>}
    {state?.key === key && state.error && <Alert tone="error" title="Projection unavailable">{state.error} <Button type="button" variant="outline" onClick={() => setAttempt((value) => value + 1)}>Retry</Button></Alert>}
    {data && <>
      <p>{data.estimator_name} · run <code>{data.run_id}</code> · {data.sample_count.toLocaleString(intlLocale(currentLocale()))} of {data.row_count.toLocaleString(intlLocale(currentLocale()))} fitted rows</p>
      {composition && "clustering_estimator_id" in data && <p>Clustering · {String(data.clustering_estimator_id)}</p>}
      {composition && <div aria-label="Cluster legend">{clusters.slice(0, 24).map((id) => <span key={id} style={{ marginInlineEnd: 12 }}><span aria-hidden="true" style={{ color: clusterColor(id) }}>●</span> {id === -1 ? "Noise" : `Cluster ${id}`}</span>)}
        {clusters.length > 24 && <span> +{clusters.length - 24} groups; inspect points for their labels</span>}</div>}
      {display === "empty" ? <Alert tone="info" title="No fitted points">The projection has no available sample points.</Alert> : <>
        {display === "single" && <p className="results-ranking-note">One component is available. The strip plot shows its distribution along the horizontal axis.</p>}
        {/* FE-24: points are clickable, so the SVG cannot be a single
            role="img" (which hides interactive children from AT).
            It is a labelled group; points are a pointer enhancement
            and the row-number input below is the keyboard/AT path to
            the same inspection. */}
        <div className="visualization-chart-scroll"><svg className="visualization-chart" viewBox="0 0 720 340" role="group" aria-label={`Bounded fitted component scatter plot, ${renderedPoints.length} points. Use the fitted row number input below to inspect a point.`}>
          <path d="M 78 20 V 292 H 700" fill="none" stroke="currentColor" opacity=".55" />
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => <g key={fraction}>
            <text x={78 + fraction * 622} y="309" textAnchor="middle" fontSize="10">{format(minX + fraction * (maxX - minX))}</text>
            {data.y_index !== null && <text x="72" y={296 - fraction * 272} textAnchor="end" fontSize="10">{format(minY + fraction * (maxY - minY))}</text>}
          </g>)}
          {renderedPoints.map((point) => <circle key={point.row_index} aria-hidden="true" focusable="false" cx={78 + (point.x - minX) / (maxX - minX) * 622} cy={20 + (1 - ((point.y ?? 0) - minY) / (maxY - minY)) * 272} r={active?.row_index === point.row_index ? 5 : 3.3} fill={composition && point.cluster_id !== undefined ? clusterColor(point.cluster_id) : "var(--chart-1)"} fillOpacity=".7" onClick={() => { setSelectedRow({ key, index: point.row_index }); setRowInput(String(point.row_index + 1)); }}>
            <title>{`Fitted row ${point.row_index + 1} · source ${String(point.source_row_id)} · X ${format(point.x)} · Y ${format(point.y)}${composition ? ` · cluster ${point.cluster_id}` : ""}`}</title>
          </circle>)}
          <text x="389" y="330" textAnchor="middle">{data.component_names[data.x_index]}</text>
          {data.y_index !== null && <text x="16" y="156" textAnchor="middle" transform="rotate(-90 16 156)">{data.component_names[data.y_index]}</text>}
        </svg></div>
        {renderedPoints.length < points.length && <p className="results-ranking-note">Showing {renderedPoints.length.toLocaleString(intlLocale(currentLocale()))} of {points.length.toLocaleString(intlLocale(currentLocale()))} sampled points (decimated for rendering). Row inspection below covers every sampled row.</p>}
        <TextInput label="Inspect fitted row number" type="number" min={1} step={1} value={rowInput}
          hint={`Enter a fitted row number present in the sample (1–${data.row_count.toLocaleString(intlLocale(currentLocale()))}), or click a point.`}
          onChange={(event) => inspectRow(event.currentTarget.value)} />
        {rowInput && !active && <p className="results-ranking-note" role="status">That row is not in the bounded sample.</p>}
        {active && <p>Source row ID {String(active.source_row_id ?? "Unavailable")} · {data.component_names[data.x_index]} {format(active.x)}{data.y_index !== null && ` · ${data.component_names[data.y_index]} ${format(active.y)}`}{composition && ` · cluster ${active.cluster_id}`}</p>}
      </>}
      <Diagnostics data={data} />
    </>}
  </Card>;
}
