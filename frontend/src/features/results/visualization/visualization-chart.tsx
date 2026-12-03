"use client";

import { forwardRef, type Ref, type SVGProps } from "react";
import type { VisualizationResponse } from "./visualization-types";

const WIDTH = 760;
const HEIGHT = 320;
const PADDING = { top: 18, right: 22, bottom: 42, left: 54 };
const palette = ["#7257d9", "#1aa6b8", "#3678d4", "#d28b24", "#b64f9b", "#438b63"];

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function extent(values: number[], fallback: [number, number] = [0, 1]): [number, number] {
  if (values.length === 0) return fallback;
  const min = Math.min(...values);
  const max = Math.max(...values);
  return min === max ? [min - 1, max + 1] : [min, max];
}

function scale(value: number, domain: [number, number], range: [number, number]): number {
  return range[0] + ((value - domain[0]) / (domain[1] - domain[0])) * (range[1] - range[0]);
}

const ChartSvgBase = forwardRef<SVGSVGElement, SVGProps<SVGSVGElement>>(function ChartSvgBase(props, ref) {
  return <svg ref={ref} className="visualization-chart-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" {...props} />;
});

function ChartFrame({ children, svgRef }: { children: React.ReactNode; svgRef?: Ref<SVGSVGElement> }) {
  return (
    <ChartSvgBase ref={svgRef}>
      <rect x="0" y="0" width={WIDTH} height={HEIGHT} fill="var(--surface)" rx="12" />
      {children}
    </ChartSvgBase>
  );
}

function AxisLabels({ xLabel, yLabel }: { xLabel?: string | null; yLabel?: string | null }) {
  return (
    <>
      <text x={WIDTH / 2} y={HEIGHT - 9} textAnchor="middle" className="visualization-axis-label">{xLabel || "Value"}</text>
      <text x="15" y={HEIGHT / 2} textAnchor="middle" transform={`rotate(-90 15 ${HEIGHT / 2})`} className="visualization-axis-label">{yLabel || "Count"}</text>
    </>
  );
}

function HistogramChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const rows = response.data;
  const max = Math.max(1, ...rows.map((row) => numberValue(row.count) ?? 0));
  const innerWidth = WIDTH - PADDING.left - PADDING.right;
  const innerHeight = HEIGHT - PADDING.top - PADDING.bottom;
  const gap = 3;
  const barWidth = Math.max(2, innerWidth / Math.max(rows.length, 1) - gap);
  return (
    <ChartFrame svgRef={svgRef}>
      <line x1={PADDING.left} y1={PADDING.top + innerHeight} x2={WIDTH - PADDING.right} y2={PADDING.top + innerHeight} className="visualization-grid-line" />
      {rows.map((row, index) => {
        const value = numberValue(row.count) ?? 0;
        const height = (value / max) * innerHeight;
        const x = PADDING.left + index * (innerWidth / Math.max(rows.length, 1));
        return <rect key={index} x={x} y={PADDING.top + innerHeight - height} width={barWidth} height={height} rx="2" className="visualization-bar"><title>{String(row.label ?? index)}: {value}</title></rect>;
      })}
      <AxisLabels xLabel={response.x} />
    </ChartFrame>
  );
}

function CategoryChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const rows = response.data;
  const max = Math.max(1, ...rows.map((row) => numberValue(row.count) ?? 0));
  const labelWidth = 180;
  const chartWidth = WIDTH - PADDING.left - PADDING.right - labelWidth;
  const rowHeight = Math.min(34, (HEIGHT - PADDING.top - PADDING.bottom) / Math.max(rows.length, 1));
  return (
    <ChartFrame svgRef={svgRef}>
      {rows.map((row, index) => {
        const y = PADDING.top + index * rowHeight;
        const count = numberValue(row.count) ?? 0;
        const barWidth = (count / max) * chartWidth;
        return <g key={index}><text x={PADDING.left} y={y + rowHeight * 0.68} className="visualization-category-label">{String(row.category).slice(0, 28)}</text><rect x={PADDING.left + labelWidth} y={y + 5} width={barWidth} height={Math.max(8, rowHeight - 10)} rx="4" className="visualization-bar"><title>{String(row.category)}: {count}</title></rect><text x={PADDING.left + labelWidth + barWidth + 7} y={y + rowHeight * 0.68} className="visualization-value-label">{count}</text></g>;
      })}
      <text x={PADDING.left + labelWidth + chartWidth / 2} y={HEIGHT - 9} textAnchor="middle" className="visualization-axis-label">Rows</text>
    </ChartFrame>
  );
}

function ScatterChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const rows = response.data;
  const points = rows.flatMap((row) => {
    const x = numberValue(row.x);
    const y = numberValue(row.y);
    return x === null || y === null ? [] : [{ x, y, group: String(row.group ?? "All rows") }];
  });
  const xDomain = extent(points.map((point) => point.x));
  const yDomain = extent(points.map((point) => point.y));
  const colors = new Map<string, string>();
  points.forEach((point) => { if (!colors.has(point.group)) colors.set(point.group, palette[colors.size % palette.length]); });
  return (
    <ChartFrame svgRef={svgRef}>
      <line x1={PADDING.left} y1={HEIGHT - PADDING.bottom} x2={WIDTH - PADDING.right} y2={HEIGHT - PADDING.bottom} className="visualization-grid-line" />
      <line x1={PADDING.left} y1={PADDING.top} x2={PADDING.left} y2={HEIGHT - PADDING.bottom} className="visualization-grid-line" />
      {points.map((point, index) => <circle key={index} cx={scale(point.x, xDomain, [PADDING.left, WIDTH - PADDING.right])} cy={scale(point.y, yDomain, [HEIGHT - PADDING.bottom, PADDING.top])} r="4" fill={colors.get(point.group)} fillOpacity="0.76"><title>{`${point.group}: ${point.x}, ${point.y}`}</title></circle>)}
      <AxisLabels xLabel={response.x} yLabel={response.y} />
    </ChartFrame>
  );
}

function CorrelationChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const columns = Array.isArray(response.meta.columns) ? response.meta.columns.filter((value): value is string => typeof value === "string") : [];
  const size = Math.min(20, Math.max(1, columns.length));
  const cell = Math.min(230 / size, 210 / size);
  const lookup = new Map(response.data.map((row) => [`${String(row.row)}:${String(row.column)}`, numberValue(row.value) ?? 0]));
  return (
    <ChartFrame svgRef={svgRef}>
      {columns.slice(0, 20).map((column, columnIndex) => <text key={`x-${column}`} x={PADDING.left + 150 + columnIndex * cell + cell / 2} y={HEIGHT - PADDING.bottom + 18} textAnchor="middle" className="visualization-tiny-label" transform={`rotate(-45 ${PADDING.left + 150 + columnIndex * cell + cell / 2} ${HEIGHT - PADDING.bottom + 18})`}>{column.slice(0, 14)}</text>)}
      {columns.slice(0, 20).map((row, rowIndex) => <g key={row}><text x={PADDING.left + 138} y={PADDING.top + 20 + rowIndex * cell} textAnchor="end" className="visualization-tiny-label">{row.slice(0, 14)}</text>{columns.slice(0, 20).map((column, columnIndex) => { const value = lookup.get(`${row}:${column}`) ?? 0; const opacity = Math.min(1, Math.abs(value)); return <rect key={column} x={PADDING.left + 150 + columnIndex * cell} y={PADDING.top + 5 + rowIndex * cell} width={cell - 2} height={cell - 2} rx="2" fill={value >= 0 ? "#7257d9" : "#1aa6b8"} fillOpacity={0.15 + opacity * 0.8}><title>{`${row} × ${column}: ${value.toFixed(3)}`}</title></rect>; })}</g>)}
      <text x={WIDTH - 70} y={HEIGHT - 16} className="visualization-axis-label">-1 ← 0 → +1</text>
    </ChartFrame>
  );
}

function HorizontalMetricChart({ response, labelKey, valueKey, svgRef }: { response: VisualizationResponse; labelKey: string; valueKey: string; svgRef?: Ref<SVGSVGElement> }) {
  const rows = response.data;
  const values = rows.map((row) => numberValue(row[valueKey]) ?? 0);
  const max = Math.max(1, ...values.map((value) => Math.abs(value)));
  const rowHeight = Math.min(36, (HEIGHT - PADDING.top - PADDING.bottom) / Math.max(rows.length, 1));
  return <ChartFrame svgRef={svgRef}>{rows.map((row, index) => { const value = numberValue(row[valueKey]) ?? 0; const y = PADDING.top + index * rowHeight; const width = Math.abs(value) / max * (WIDTH - 240); return <g key={index}><text x={PADDING.left} y={y + rowHeight * 0.68} className="visualization-category-label">{String(row[labelKey]).slice(0, 24)}</text><rect x={PADDING.left + 190} y={y + 6} width={width} height={Math.max(8, rowHeight - 12)} rx="4" className="visualization-bar" /><text x={PADDING.left + 198 + width} y={y + rowHeight * 0.68} className="visualization-value-label">{value.toPrecision(4)}</text></g>; })}</ChartFrame>;
}

export const VisualizationChart = forwardRef<SVGSVGElement, { response: VisualizationResponse }>(function VisualizationChart({ response }, ref) {
  const chart = response.chart_type;
  const chartElement = chart === "category_frequency" ? <CategoryChart response={response} svgRef={ref} />
    : chart === "scatter" ? <ScatterChart response={response} svgRef={ref} />
      : chart === "correlation" ? <CorrelationChart response={response} svgRef={ref} />
        : chart === "missingness" ? <HorizontalMetricChart response={response} labelKey="column" valueKey="missing_percent" svgRef={ref} />
          : chart === "evaluation" ? <HorizontalMetricChart response={response} labelKey="metric" valueKey="value" svgRef={ref} />
            : <HistogramChart response={response} svgRef={ref} />;
  return <div className="visualization-chart-host">{chartElement}</div>;
});
