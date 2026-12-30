"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useMemo, useRef, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { CheckboxField, SelectField, TextInput } from "@/components/ui/form-controls";
import { Card } from "@/components/ui/surfaces";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { getVisualization } from "./visualization-api";
import { downloadCsv, downloadPng, downloadSvg } from "./export-utils";
import { VisualizationChart } from "./visualization-chart";
import { ClusteringVisualizationPanel } from "./clustering-visualization-panel";
import { AnomalyVisualizationPanel } from "./anomaly-visualization-panel";
import { DimensionalityReductionVisualizationPanel } from "./dimensionality-reduction-visualization-panel";
import {
  defaultCorrelationFeatures,
  parsePositiveBinWidth,
  toggleCorrelationFeature,
  visualizationReadouts,
  chartDataTable,
  chartTextSummary,
} from "./visualization-state";
import type { VisualizationChartType, VisualizationColumn, VisualizationResponse } from "./visualization-types";
import styles from "./visualization-workspace.module.css";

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

function numberFromInput(value: string): number | undefined {
  if (value.trim() === "") return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function metadataCategories(response: VisualizationResponse | null): string[] {
  const values = response?.meta.group_categories;
  return Array.isArray(values) ? values.filter((value): value is string => typeof value === "string") : [];
}

export function ResultsVisualizationWorkspace({ token, sessionId, runId, clusteringRun, anomalyRun, dimensionalityReductionRun, composition, onUnauthorized }: { token: string; sessionId: string; runId: string | null; clusteringRun?: { runId: string; featureSchema: Record<string, string>; summary: Record<string, unknown> } | null; anomalyRun?: { runId: string } | null; dimensionalityReductionRun?: { runId: string } | null; composition?: { drResultId: string | null; clusteringResultId: string | null } | null; onUnauthorized?: () => void }) {
  const [chart, setChart] = useState<VisualizationChartType>("histogram");
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const [group, setGroup] = useState("");
  const [size, setSize] = useState("");
  const [bins, setBins] = useState("24");
  const [binWidth, setBinWidth] = useState("1");
  const [binSizing, setBinSizing] = useState<"count" | "width">("count");
  const [histogramMode, setHistogramMode] = useState<"count" | "density">("count");
  const [fit, setFit] = useState<"none" | "normal">("none");
  const [valueMin, setValueMin] = useState("");
  const [valueMax, setValueMax] = useState("");
  const [xMin, setXMin] = useState("");
  const [xMax, setXMax] = useState("");
  const [yMin, setYMin] = useState("");
  const [yMax, setYMax] = useState("");
  const [groupA, setGroupA] = useState("");
  const [groupB, setGroupB] = useState("");
  const [features, setFeatures] = useState<string[]>([]);
  const [columns, setColumns] = useState<VisualizationColumn[]>([]);
  const [response, setResponse] = useState<VisualizationResponse | null>(null);
  const [loadedKey, setLoadedKey] = useState("");
  const [error, setError] = useState("");
  const [refreshNonce, setRefreshNonce] = useState(0);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const numericColumns = useMemo(() => selectOptions(columns, "numeric"), [columns]);
  const allColumns = useMemo(() => selectOptions(columns), [columns]);
  const chartOptions = Object.entries(chartLabels).map(([value, label]) => ({ label, value }));
  const selectedGroupColumn = columns.find((column) => column.name === group);
  const responseMatchesGroup = response?.chart_type === "scatter" && response.group === group;
  const categories = responseMatchesGroup ? metadataCategories(response) : [];
  const hasCategoricalGroup = chart === "scatter" && selectedGroupColumn?.kind === "categorical";
  const parsedBinWidth = parsePositiveBinWidth(binWidth);
  const binWidthError = chart === "histogram" && binSizing === "width" && parsedBinWidth === undefined
    ? "Enter a positive, finite bin width."
    : undefined;

  const requestKey = JSON.stringify([
    sessionId, runId ?? "", chart, x, y, group, size, bins, binWidth, binSizing, histogramMode, fit,
    valueMin, valueMax, xMin, xMax, yMin, yMax, groupA, groupB, features, refreshNonce,
  ]);
  const loading = !binWidthError && loadedKey !== requestKey;
  const showResponse = !binWidthError && loadedKey === requestKey && response !== null;

  useEffect(() => {
    if (anomalyRun || dimensionalityReductionRun || composition) return;
    if (!token || !sessionId) return;
    if (chart === "histogram" && binSizing === "width" && parsedBinWidth === undefined) return;
    const controller = new AbortController();
    const query = {
      chart,
      x: chart === "correlation" ? undefined : x || undefined,
      y: chart === "scatter" ? y || undefined : undefined,
      group: chart === "box" || chart === "scatter" ? group || undefined : undefined,
      size: chart === "scatter" ? size || undefined : undefined,
      bins: chart === "histogram" && binSizing === "count" ? Number(bins) || 24 : undefined,
      binWidth: chart === "histogram" && binSizing === "width" ? parsedBinWidth : undefined,
      histogramMode: chart === "histogram" ? histogramMode : undefined,
      valueMin: chart === "histogram" || chart === "density" ? numberFromInput(valueMin) : undefined,
      valueMax: chart === "histogram" || chart === "density" ? numberFromInput(valueMax) : undefined,
      xMin: chart === "scatter" ? numberFromInput(xMin) : undefined,
      xMax: chart === "scatter" ? numberFromInput(xMax) : undefined,
      yMin: chart === "scatter" ? numberFromInput(yMin) : undefined,
      yMax: chart === "scatter" ? numberFromInput(yMax) : undefined,
      groupA: chart === "scatter" && groupA && groupB ? groupA : undefined,
      groupB: chart === "scatter" && groupA && groupB ? groupB : undefined,
      fit: chart === "density" ? fit : undefined,
      features: chart === "correlation" ? features : undefined,
      runId,
    };
    getVisualization(token, sessionId, query, controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return;
        setResponse(next);
        setColumns(next.columns);
        setLoadedKey(requestKey);
        setError("");
        const nextNumeric = next.columns.filter((column) => column.kind === "numeric");
        if (chart !== "correlation" && !next.columns.some((column) => column.name === x && (chart === "category_frequency" || column.kind === "numeric"))) {
          setX(next.x || (chart === "category_frequency" ? next.columns[0]?.name : nextNumeric[0]?.name) || "");
        }
        if (chart === "scatter" && !nextNumeric.some((column) => column.name === y)) {
          setY(next.y || nextNumeric.find((column) => column.name !== x)?.name || "");
        }
        if (chart === "correlation" && features.length === 0) {
          setFeatures(defaultCorrelationFeatures(next.columns));
        }
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted || isApiCancelled(reason)) return;
        setResponse(null);
        setLoadedKey(requestKey);
        setError(messageFor(reason));
      });
    return () => controller.abort();
  }, [
    binSizing, binWidth, bins, chart, features, fit, group, groupA, groupB, histogramMode, parsedBinWidth,
    anomalyRun, dimensionalityReductionRun, composition, refreshNonce, requestKey, runId, sessionId, size, token, valueMax, valueMin, x, xMax, xMin, y, yMax, yMin,
  ]);

  const canUseX = ["histogram", "density", "category_frequency", "box", "scatter"].includes(chart);
  const canUseY = chart === "scatter";
  const canUseGroup = chart === "box" || chart === "scatter";
  const readouts = showResponse && response ? visualizationReadouts(response) : [];
  const fileStem = `melyron-${chart}`;

  function resetChartControls() {
    setBins("24");
    setBinWidth("1");
    setBinSizing("count");
    setHistogramMode("count");
    setFit("none");
    setValueMin("");
    setValueMax("");
    setXMin("");
    setXMax("");
    setYMin("");
    setYMax("");
    setGroupA("");
    setGroupB("");
    setGroup("");
    setSize("");
    if (chart === "correlation") setFeatures(defaultCorrelationFeatures(columns));
  }

  function changeChart(nextChart: VisualizationChartType) {
    setChart(nextChart);
    if (["histogram", "density", "box", "scatter"].includes(nextChart) && !numericColumns.some((column) => column.value === x)) {
      setX(numericColumns[0]?.value ?? "");
    }
    if (nextChart === "category_frequency" && !allColumns.some((column) => column.value === x)) {
      setX(allColumns[0]?.value ?? "");
    }
    if (nextChart === "scatter") {
      const nextX = numericColumns.some((column) => column.value === x) ? x : numericColumns[0]?.value ?? "";
      if (!numericColumns.some((column) => column.value === y) || y === nextX) {
        setY(numericColumns.find((column) => column.value !== nextX)?.value ?? "");
      }
    }
    setGroupA("");
    setGroupB("");
  }

  if (composition && runId) return <DimensionalityReductionVisualizationPanel key={runId} token={token} sessionId={sessionId} runId={runId} composition={composition} onUnauthorized={onUnauthorized} />;
  if (dimensionalityReductionRun) return <DimensionalityReductionVisualizationPanel key={dimensionalityReductionRun.runId} token={token} sessionId={sessionId} runId={dimensionalityReductionRun.runId} onUnauthorized={onUnauthorized} />;
  if (anomalyRun) return <AnomalyVisualizationPanel token={token} sessionId={sessionId} runId={anomalyRun.runId} onUnauthorized={onUnauthorized} />;

  return (
    <Card className={`results-section-card visualization-workspace-card ${styles.workspace}`}>
      <div className="results-section-heading">
        <div><span className="section-overline">INTERACTIVE ANALYSIS</span><h2>Visualization Lab</h2></div>
        <span className="results-section-caption">Selected session · read-only analysis</span>
      </div>
      <p className="results-ranking-note">Charts use the selected Dataset Session. Only bounded chart results are sent to this page; visualization settings do not change saved data.</p>

      {clusteringRun && <ClusteringVisualizationPanel
        token={token}
        sessionId={sessionId}
        runId={clusteringRun.runId}
        featureSchema={clusteringRun.featureSchema}
        summary={clusteringRun.summary}
        onUnauthorized={onUnauthorized ?? (() => undefined)}
      />}

      <div className={styles.chartPicker}>
        <div className={styles.chartPickerLabel}>
          <strong>Choose a view</strong>
          <span>Switch between supported dataset and evaluation charts.</span>
        </div>
        <div className={styles.chartOptions} role="group" aria-label="Visualization type">
          {chartOptions.map(({ label, value }) => <Button
            key={value}
            type="button"
            className={styles.chartOption}
            variant={chart === value ? "primary" : "outline"}
            aria-pressed={chart === value}
            onClick={() => changeChart(value as VisualizationChartType)}
          >{label}</Button>)}
        </div>
      </div>

      <div className={styles.labLayout}>
        <section className={styles.plotColumn} aria-label={`${chartLabels[chart]} visualization`}>
          {loading && <div className="visualization-loading" role="status">Updating chart…</div>}
          {error && !binWidthError && <Alert tone="error" title="Visualization unavailable">{error}</Alert>}
          {showResponse && response && (
            <>
              <div className="visualization-chart-header">
                <span>{chart === "evaluation"
                  ? `${response.data.length.toLocaleString(intlLocale(currentLocale()))} holdout metrics`
                  : `${response.row_count.toLocaleString(intlLocale(currentLocale()))} rows · ${response.sample_count.toLocaleString(intlLocale(currentLocale()))} represented${response.sampled ? " · sampled" : ""}`}</span>
                <div className="visualization-export-actions">
                  <Button type="button" variant="outline" leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => downloadSvg(svgRef.current, `${fileStem}.svg`)}>SVG</Button>
                  <Button type="button" variant="outline" leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void downloadPng(svgRef.current, `${fileStem}.png`); }}>PNG</Button>
                  <Button type="button" variant="outline" leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => downloadCsv(response.data, `${fileStem}.csv`)}>Chart CSV</Button>
                  <Button type="button" variant="ghost" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} onClick={() => setRefreshNonce((value) => value + 1)}>Refresh</Button>
                </div>
              </div>
              {readouts.length > 0 && <dl className="visualization-readouts" aria-label="Chart statistics">
                {readouts.map((item) => <div key={`${item.label}:${item.value}`}><dt>{item.label}</dt><dd>{item.value}</dd></div>)}
              </dl>}
              {response.data.length > 0 ? <VisualizationChart ref={svgRef} response={response} /> : <p className="results-unavailable-copy">{typeof response.meta.message === "string" ? response.meta.message : "No chart values were returned for this selection."}</p>}
              {response.data.length > 0 && (() => {
                const table = chartDataTable(response);
                return (
                  <details className="chart-data-details">
                    <summary>Chart data as a table</summary>
                    <p>{chartTextSummary(response)}</p>
                    <div className="chart-data-scroll" role="region" aria-label="Chart data table" tabIndex={0}>
                      <table className="chart-data-table">
                        <thead><tr>{table.columns.map((column) => <th key={column} scope="col">{column}</th>)}</tr></thead>
                        <tbody>{table.rows.map((row, index) => (
                          <tr key={index}>{row.map((cell, cellIndex) => <td key={cellIndex} data-label={table.columns[cellIndex]}>{cell}</td>)}</tr>
                        ))}</tbody>
                      </table>
                    </div>
                    {table.truncated && <p>Showing the first {table.rows.length} rows. Download the Chart CSV for all values.</p>}
                  </details>
                );
              })()}
              {response.limitations.map((limitation) => <p className="visualization-limitation" key={limitation}>{limitation}</p>)}
              {chart === "evaluation" && response.data.length === 0 && <p className="results-unavailable-copy">Evaluation charts are shown only when the selected run persisted structured holdout metrics.</p>}
            </>
          )}
        </section>

        <aside className={styles.optionsPanel} aria-label="Visualization options">
          <div className={styles.optionsHeading}>
            <h3>Chart options</h3>
            <Button type="button" variant="ghost" leadingIcon={<RefreshCw size={13} aria-hidden="true" />} onClick={resetChartControls}>Reset</Button>
          </div>
          <div className="visualization-toolbar">
            {canUseX && <SelectField label={chart === "category_frequency" ? "Category column" : chart === "scatter" ? "X feature" : "Value feature"} value={x} options={[{ label: "Choose a column", value: "" }, ...(chart === "category_frequency" ? allColumns : numericColumns)]} onChange={(event) => setX(event.currentTarget.value)} />}
            {canUseY && <SelectField label="Y feature" value={y} options={[{ label: "Choose a numeric column", value: "" }, ...numericColumns]} onChange={(event) => setY(event.currentTarget.value)} />}
            {canUseGroup && <SelectField label={chart === "scatter" ? "Color feature (optional)" : "Group by (optional)"} value={group} options={[{ label: "No grouping", value: "" }, ...allColumns]} onChange={(event) => { setGroup(event.currentTarget.value); setGroupA(""); setGroupB(""); }} />}
            {chart === "histogram" && <SelectField label="Bin sizing" value={binSizing} options={[{ label: "Bin count", value: "count" }, { label: "Bin width", value: "width" }]} onChange={(event) => setBinSizing(event.currentTarget.value as "count" | "width")} />}
            {chart === "histogram" && binSizing === "count" && <TextInput label="Bins (5–80)" type="number" min={5} max={80} value={bins} onChange={(event) => setBins(event.currentTarget.value)} />}
            {chart === "histogram" && binSizing === "width" && <TextInput label="Bin width" type="number" min="0" step="any" value={binWidth} error={binWidthError} onChange={(event) => setBinWidth(event.currentTarget.value)} />}
            {chart === "histogram" && <SelectField label="Measure" value={histogramMode} options={[{ label: "Count", value: "count" }, { label: "Density (area = 1)", value: "density" }]} onChange={(event) => setHistogramMode(event.currentTarget.value as "count" | "density")} />}
            {chart === "density" && <SelectField label="Fitted curve" value={fit} options={[{ label: "No fit", value: "none" }, { label: "Normal fit", value: "normal" }]} onChange={(event) => setFit(event.currentTarget.value as "none" | "normal")} />}
            {(chart === "histogram" || chart === "density") && <>
              <TextInput label="Value minimum" type="number" step="any" value={valueMin} onChange={(event) => setValueMin(event.currentTarget.value)} />
              <TextInput label="Value maximum" type="number" step="any" value={valueMax} onChange={(event) => setValueMax(event.currentTarget.value)} />
            </>}
            {chart === "scatter" && <>
              <TextInput label="X minimum" type="number" step="any" value={xMin} onChange={(event) => setXMin(event.currentTarget.value)} />
              <TextInput label="X maximum" type="number" step="any" value={xMax} onChange={(event) => setXMax(event.currentTarget.value)} />
              <TextInput label="Y minimum" type="number" step="any" value={yMin} onChange={(event) => setYMin(event.currentTarget.value)} />
              <TextInput label="Y maximum" type="number" step="any" value={yMax} onChange={(event) => setYMax(event.currentTarget.value)} />
              <SelectField label="Point size (optional)" value={size} options={[{ label: "Fixed size", value: "" }, ...numericColumns]} onChange={(event) => setSize(event.currentTarget.value)} />
            </>}
            {hasCategoricalGroup && <>
              <SelectField label="Group A (optional)" value={groupA} options={[{ label: "Choose category A", value: "" }, ...categories.map((value) => ({ label: value, value }))]} onChange={(event) => { const value = event.currentTarget.value; setGroupA(value); if (value === groupB) setGroupB(""); }} />
              <SelectField label="Group B (optional)" value={groupB} options={[{ label: "Choose category B", value: "" }, ...categories.filter((value) => value !== groupA).map((value) => ({ label: value, value }))]} onChange={(event) => setGroupB(event.currentTarget.value)} />
            </>}
          </div>

          {chart === "correlation" && (
            <fieldset className="visualization-feature-fieldset">
              <legend>Numeric features · choose 2–12</legend>
              <div className="visualization-feature-list">
                {numericColumns.map((column) => <CheckboxField
                  key={column.value}
                  label={column.label}
                  checked={features.includes(column.value)}
                  disabled={!features.includes(column.value) && features.length >= 12}
                  onChange={() => setFeatures((current) => toggleCorrelationFeature(current, column.value))}
                />)}
              </div>
            </fieldset>
          )}

          <div className="visualization-actions">
            <p className="visualization-chart-note">
              {chart === "histogram" && (histogramMode === "density" ? "Density bars are normalized so their total area is 1." : "Count bars show observations in each selected value bin.")}
              {chart === "density" && "The curve is a Gaussian KDE (Scott bandwidth). The 95% interval is for the mean, not a density confidence band."}
              {chart === "scatter" && "Filters apply to the plotted X and Y ranges. A/B compares two levels of the selected categorical color feature."}
              {chart === "box" && "Quartiles use linear percentiles; whiskers end at the furthest observation within 1.5×IQR and outliers are marked."}
              {chart === "correlation" && "Pearson r uses pairwise finite values; cells need at least three paired observations and nonconstant features."}
            </p>
          </div>

          <div className={styles.sampleCard} aria-live="polite">
            <span className={styles.sampleCardLabel}>DATA CONTEXT</span>
            {showResponse && response
              ? chart === "evaluation"
                ? <><strong>{response.data.length.toLocaleString(intlLocale(currentLocale()))} returned metrics</strong><p>Evaluation values are available only when the selected run persisted structured holdout metrics.</p></>
                : <><strong>{response.sample_count.toLocaleString(intlLocale(currentLocale()))} of {response.row_count.toLocaleString(intlLocale(currentLocale()))} rows represented</strong><p>{response.sampled ? "A bounded sample was returned by the visualization service." : "The response indicates that no additional sampling was applied."}</p></>
              : <p>Row count, sampling status, and chart limitations appear with the returned visualization.</p>}
          </div>
        </aside>
      </div>
    </Card>
  );
}
