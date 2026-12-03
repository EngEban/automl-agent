"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { getVisualization } from "./visualization-api";
import { downloadPng, downloadSvg } from "./export-utils";
import { VisualizationChart } from "./visualization-chart";
import type { VisualizationChartType, VisualizationColumn, VisualizationResponse } from "./visualization-types";

const chartLabels: Record<VisualizationChartType, string> = {
  histogram: "Histogram",
  density: "Density explorer",
  category_frequency: "Category frequency",
  box: "Box plot",
  scatter: "Scatter plot",
  correlation: "Correlation heatmap",
  missingness: "Missingness profile",
  evaluation: "Holdout evaluation",
};

function messageFor(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return "Visualization data could not be loaded.";
}

function selectOptions(columns: VisualizationColumn[], kind?: string): Array<{ label: string; value: string }> {
  return columns.filter((column) => !kind || column.kind === kind).map((column) => ({ label: column.name, value: column.name }));
}

export function ResultsVisualizationWorkspace({ token, sessionId, runId }: { token: string; sessionId: string; runId: string | null }) {
  const [chart, setChart] = useState<VisualizationChartType>("histogram");
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const [group, setGroup] = useState("");
  const [bins, setBins] = useState("24");
  const [response, setResponse] = useState<VisualizationResponse | null>(null);
  const [loadedKey, setLoadedKey] = useState("");
  const [error, setError] = useState("");
  const [refreshNonce, setRefreshNonce] = useState(0);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const numericColumns = useMemo(() => selectOptions(response?.columns ?? [], "numeric"), [response?.columns]);
  const allColumns = useMemo(() => selectOptions(response?.columns ?? []), [response?.columns]);
  const chartOptions = (response?.available_charts ?? Object.keys(chartLabels))
    .filter((item): item is VisualizationChartType => item in chartLabels)
    .map((value) => ({ label: chartLabels[value], value }));
  const requestKey = JSON.stringify([sessionId, runId ?? "", chart, x, y, group, bins, refreshNonce]);
  const loading = loadedKey !== requestKey;

  useEffect(() => {
    if (!token || !sessionId) return;
    const controller = new AbortController();
    getVisualization(token, sessionId, {
      chart,
      x: x || undefined,
      y: y || undefined,
      group: group || undefined,
      bins: Number(bins) || 24,
      runId,
    }, controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return;
        setResponse(next);
        setLoadedKey(requestKey);
        setError("");
        setX((current) => current || next.x || next.columns.find((column) => column.kind === "numeric")?.name || next.columns[0]?.name || "");
        setY((current) => current || next.y || next.columns.find((column) => column.kind === "numeric" && column.name !== next.x)?.name || "");
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        setLoadedKey(requestKey);
        setError(messageFor(reason));
      });
    return () => controller.abort();
  }, [bins, chart, group, refreshNonce, requestKey, runId, sessionId, token, x, y]);

  const canUseX = chart === "histogram" || chart === "density" || chart === "category_frequency" || chart === "box" || chart === "scatter" || chart === "correlation";
  const canUseY = chart === "scatter";
  const canUseGroup = chart === "box" || chart === "scatter";
  const fileStem = `melyron-${chart}`;

  return (
    <Card className="results-section-card visualization-workspace-card">
      <div className="results-section-heading">
        <div><span className="section-overline">INTERACTIVE ANALYSIS</span><h2>Explore the dataset and model</h2></div>
        <span className="results-section-caption">Bounded, session-owned data</span>
      </div>
      <p className="results-ranking-note">Charts are computed from the saved dataset and persisted run outputs. Point-level views are capped for responsiveness; no raw dataset is sent to the browser.</p>
      <div className="visualization-toolbar">
        <SelectField label="Visualization" value={chart} options={chartOptions} onChange={(event) => setChart(event.currentTarget.value as VisualizationChartType)} />
        {canUseX && <SelectField label={chart === "category_frequency" ? "Category column" : "X / value column"} value={x} options={[{ label: "Choose a column", value: "" }, ...(chart === "category_frequency" ? allColumns : numericColumns)]} onChange={(event) => setX(event.currentTarget.value)} />}
        {canUseY && <SelectField label="Y column" value={y} options={[{ label: "Choose a numeric column", value: "" }, ...numericColumns]} onChange={(event) => setY(event.currentTarget.value)} />}
        {canUseGroup && <SelectField label="Group by (optional)" value={group} options={[{ label: "No grouping", value: "" }, ...allColumns]} onChange={(event) => setGroup(event.currentTarget.value)} />}
        {(chart === "histogram" || chart === "density") && <TextInput label="Bins" type="number" min={5} max={80} value={bins} onChange={(event) => setBins(event.currentTarget.value)} />}
      </div>
      {loading && <div className="visualization-loading" role="status">Updating chart…</div>}
      {error && <Alert tone="error" title="Visualization unavailable">{error}</Alert>}
      {!loading && response && (
        <>
          <div className="visualization-chart-header">
            <span>{response.row_count.toLocaleString()} rows · {response.sample_count.toLocaleString()} represented</span>
            <div className="visualization-export-actions">
              <Button type="button" variant="outline" leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => downloadSvg(svgRef.current, `${fileStem}.svg`)}>SVG</Button>
              <Button type="button" variant="outline" leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void downloadPng(svgRef.current, `${fileStem}.png`); }}>PNG</Button>
              <Button type="button" variant="ghost" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} onClick={() => setRefreshNonce((value) => value + 1)}>Refresh</Button>
            </div>
          </div>
          {response.data.length > 0 ? <VisualizationChart ref={svgRef} response={response} /> : <p className="results-unavailable-copy">No chart values were returned for this selection.</p>}
          {response.limitations.map((limitation) => <p className="visualization-limitation" key={limitation}>{limitation}</p>)}
          {chart === "evaluation" && response.data.length === 0 && <p className="results-unavailable-copy">Evaluation charts are shown only when the selected run persisted structured holdout metrics.</p>}
        </>
      )}
    </Card>
  );
}
