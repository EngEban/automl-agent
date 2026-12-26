"use client";

import { forwardRef, type Ref, type SVGProps } from "react";
import type { VisualizationResponse } from "./visualization-types";
import { chartTextSummary } from "./visualization-state";

const WIDTH = 760;
const HEIGHT = 350;
const PADDING = { top: 26, right: 28, bottom: 48, left: 64 };
const palette = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
  "color-mix(in srgb, var(--chart-1) 55%, var(--chart-2))",
  "color-mix(in srgb, var(--chart-3) 55%, var(--chart-5))",
  "color-mix(in srgb, var(--chart-4) 55%, var(--chart-2))",
];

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

function ChartFrame({ children, svgRef, height = HEIGHT, label }: { children: React.ReactNode; svgRef?: Ref<SVGSVGElement>; height?: number; label?: string }) {
  return (
    <ChartSvgBase ref={svgRef} viewBox={`0 0 ${WIDTH} ${height}`} aria-label={label}>
      {label && <title>{label}</title>}
      <rect x="0" y="0" width={WIDTH} height={height} fill="var(--surface)" rx="12" />
      {children}
    </ChartSvgBase>
  );
}

function AxisLabels({ xLabel, yLabel }: { xLabel?: string | null; yLabel?: string | null }) {
  return (
    <>
      <text x={WIDTH / 2} y={HEIGHT - 8} textAnchor="middle" className="visualization-axis-label">{xLabel || "Value"}</text>
      <text x="15" y={HEIGHT / 2} textAnchor="middle" transform={`rotate(-90 15 ${HEIGHT / 2})`} className="visualization-axis-label">{yLabel || "Count"}</text>
    </>
  );
}

function HistogramChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const rows = response.data;
  const mode = response.meta.histogram_mode === "density" ? "density" : "count";
  const values = rows.map((row) => numberValue(row[mode]) ?? 0);
  const max = Math.max(1e-12, ...values);
  const xDomain = extent(rows.flatMap((row) => [numberValue(row.bin_start) ?? 0, numberValue(row.bin_end) ?? 0]));
  const innerHeight = HEIGHT - PADDING.top - PADDING.bottom;
  return (
    <ChartFrame svgRef={svgRef} label={chartTextSummary(response)}>
      <line x1={PADDING.left} y1={HEIGHT - PADDING.bottom} x2={WIDTH - PADDING.right} y2={HEIGHT - PADDING.bottom} className="visualization-grid-line" />
      {rows.map((row, index) => {
        const start = numberValue(row.bin_start) ?? 0;
        const end = numberValue(row.bin_end) ?? start;
        const value = numberValue(row[mode]) ?? 0;
        const x1 = scale(start, xDomain, [PADDING.left, WIDTH - PADDING.right]);
        const x2 = scale(end, xDomain, [PADDING.left, WIDTH - PADDING.right]);
        const barHeight = (value / max) * innerHeight;
        return <rect key={index} x={x1 + 1} y={PADDING.top + innerHeight - barHeight} width={Math.max(0, x2 - x1 - 2)} height={barHeight} rx="2" className="visualization-bar"><title>{`${String(row.label ?? index)}: ${value.toPrecision(4)} ${mode}`}</title></rect>;
      })}
      <AxisLabels xLabel={response.x} yLabel={mode === "density" ? "Density" : "Count"} />
    </ChartFrame>
  );
}

function linePath(rows: Array<{ x: number; y: number }>, xDomain: [number, number], yDomain: [number, number]): string {
  return rows.map((point, index) => {
    const x = scale(point.x, xDomain, [PADDING.left, WIDTH - PADDING.right]);
    const y = scale(point.y, yDomain, [HEIGHT - PADDING.bottom, PADDING.top]);
    return `${index === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`;
  }).join(" ");
}

function DensityChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const estimated = response.data.flatMap((row) => {
    const x = numberValue(row.x);
    const y = numberValue(row.density);
    return x === null || y === null ? [] : [{ x, y }];
  });
  const fitted = response.data.flatMap((row) => {
    const x = numberValue(row.x);
    const y = numberValue(row.normal_density);
    return x === null || y === null ? [] : [{ x, y }];
  });
  const xDomain = extent(estimated.map((point) => point.x));
  const yDomain = extent([...estimated, ...fitted].map((point) => point.y), [0, 1]);
  return (
    <ChartFrame svgRef={svgRef} label={chartTextSummary(response)}>
      <line x1={PADDING.left} y1={HEIGHT - PADDING.bottom} x2={WIDTH - PADDING.right} y2={HEIGHT - PADDING.bottom} className="visualization-grid-line" />
      <line x1={PADDING.left} y1={PADDING.top} x2={PADDING.left} y2={HEIGHT - PADDING.bottom} className="visualization-grid-line" />
      <path d={linePath(estimated, xDomain, yDomain)} fill="none" stroke="var(--chart-1)" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
      {fitted.length > 1 && <path d={linePath(fitted, xDomain, yDomain)} fill="none" stroke="var(--chart-2)" strokeWidth="2" strokeDasharray="6 5" />}
      <text x={WIDTH - PADDING.right - 8} y={PADDING.top + 2} textAnchor="end" className="visualization-axis-label">Estimated KDE</text>
      {fitted.length > 1 && <text x={WIDTH - PADDING.right - 8} y={PADDING.top + 18} textAnchor="end" className="visualization-axis-label">Normal fit</text>}
      <AxisLabels xLabel={response.x} yLabel="Estimated density" />
    </ChartFrame>
  );
}

function colorForCategorical(value: string, colors: Map<string, string>): string {
  if (!colors.has(value)) colors.set(value, palette[colors.size % palette.length]);
  return colors.get(value) ?? palette[0];
}

function colorForNumeric(value: number, domain: [number, number]): string {
  const magnitude = Math.max(Math.abs(domain[0]), Math.abs(domain[1])) || 1;
  const scaledMinimum = domain[0] / magnitude;
  const scaledMaximum = domain[1] / magnitude;
  const scaledValue = value / magnitude;
  const fraction = domain[0] === domain[1]
    ? 0.5
    : Math.max(0, Math.min(1, (scaledValue - scaledMinimum) / (scaledMaximum - scaledMinimum)));
  return `color-mix(in srgb, var(--chart-1) ${Math.round((1 - fraction) * 100)}%, var(--chart-2))`;
}

function ScatterChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const points = response.data.flatMap((row) => {
    const x = numberValue(row.x);
    const y = numberValue(row.y);
    return x === null || y === null ? [] : [{ x, y, group: String(row.group ?? "All rows"), color: row.color, size: numberValue(row.size) }];
  });
  const xDomain = extent(points.map((point) => point.x));
  const yDomain = extent(points.map((point) => point.y));
  const numericColor = response.meta.color_kind === "numeric";
  const colorValues = points.map((point) => numberValue(point.color)).filter((value): value is number => value !== null);
  const colorDomain: [number, number] = colorValues.length > 0
    ? [Math.min(...colorValues), Math.max(...colorValues)]
    : [0, 1];
  const sizeValues = points.map((point) => point.size).filter((value): value is number => value !== null);
  const sizeDomain = extent(sizeValues);
  const colors = new Map<string, string>();
  const groups = [...new Set(points.map((point) => point.group))];
  return (
    <ChartFrame svgRef={svgRef} label={chartTextSummary(response)}>
      <line x1={PADDING.left} y1={HEIGHT - PADDING.bottom} x2={WIDTH - PADDING.right} y2={HEIGHT - PADDING.bottom} className="visualization-grid-line" />
      <line x1={PADDING.left} y1={PADDING.top} x2={PADDING.left} y2={HEIGHT - PADDING.bottom} className="visualization-grid-line" />
      {numericColor && colorValues.length > 0 && <>
        <defs>
          <linearGradient id="scatter-numeric-color-gradient" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor="var(--chart-1)" />
            <stop offset="100%" stopColor="var(--chart-2)" />
          </linearGradient>
        </defs>
        <rect x={PADDING.left} y="8" width="76" height="7" rx="3" fill="url(#scatter-numeric-color-gradient)" />
        {colorDomain[0] === colorDomain[1]
          ? <text x={PADDING.left + 38} y="23" textAnchor="middle" className="visualization-tiny-label">{colorDomain[0].toPrecision(4)} · no variation</text>
          : <>
            <text x={PADDING.left} y="23" className="visualization-tiny-label">{colorDomain[0].toPrecision(4)}</text>
            <text x={PADDING.left + 76} y="23" textAnchor="end" className="visualization-tiny-label">{colorDomain[1].toPrecision(4)}</text>
          </>}
        <text x={PADDING.left + 84} y="15" className="visualization-tiny-label">{response.group}</text>
      </>}
      {points.map((point, index) => {
        const colorNumber = numberValue(point.color);
        const fill = numericColor && colorNumber !== null
          ? colorForNumeric(colorNumber, colorDomain)
          : numericColor ? "var(--chart-5)" : colorForCategorical(point.group, colors);
        const radius = point.size === null || sizeValues.length === 0
          ? 4
          : sizeValues.length === 1 || sizeDomain[0] === sizeDomain[1]
            ? 5
            : 3 + ((point.size - sizeDomain[0]) / (sizeDomain[1] - sizeDomain[0])) * 5;
        const colorDescription = numericColor && response.group ? ` · ${response.group}: ${point.color ?? "missing"}` : "";
        return <circle key={index} cx={scale(point.x, xDomain, [PADDING.left, WIDTH - PADDING.right])} cy={scale(point.y, yDomain, [HEIGHT - PADDING.bottom, PADDING.top])} r={radius} fill={fill} fillOpacity="0.76"><title>{`${point.group}: ${point.x}, ${point.y}${colorDescription}${point.size === null ? "" : ` · size ${point.size}`}`}</title></circle>;
      })}
      {!numericColor && groups.slice(0, 6).map((group, index) => <g key={group} transform={`translate(${PADDING.left + index * 105}, ${PADDING.top - 12})`}><circle r="4" fill={colorForCategorical(group, colors)} /><text x="8" y="3" className="visualization-tiny-label">{group.slice(0, 14)}</text></g>)}
      {!numericColor && groups.length > 6 && <text x={WIDTH - PADDING.right} y={PADDING.top - 8} textAnchor="end" className="visualization-tiny-label">+{groups.length - 6} groups</text>}
      <AxisLabels xLabel={response.x} yLabel={response.y} />
    </ChartFrame>
  );
}

function BoxChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const rows = response.data;
  const values = rows.flatMap((row) => [
    numberValue(row.lower_whisker),
    numberValue(row.upper_whisker),
    numberValue(row.q1),
    numberValue(row.q3),
    ...(Array.isArray(row.outliers) ? row.outliers.map(numberValue) : []),
  ]).filter((value): value is number => value !== null);
  const xDomain = extent(values);
  const dynamicHeight = Math.max(HEIGHT, PADDING.top + PADDING.bottom + rows.length * 20);
  const plotTop = PADDING.top;
  const plotBottom = dynamicHeight - PADDING.bottom;
  const rowHeight = (plotBottom - plotTop) / Math.max(rows.length, 1);
  return (
    <ChartFrame svgRef={svgRef} height={dynamicHeight} label={chartTextSummary(response)}>
      <line x1={PADDING.left} y1={plotBottom} x2={WIDTH - PADDING.right} y2={plotBottom} className="visualization-grid-line" />
      {rows.map((row, index) => {
        const y = plotTop + (index + 0.5) * rowHeight;
        const lower = numberValue(row.lower_whisker);
        const upper = numberValue(row.upper_whisker);
        const q1 = numberValue(row.q1);
        const median = numberValue(row.median);
        const q3 = numberValue(row.q3);
        if (lower === null || upper === null || q1 === null || median === null || q3 === null) return null;
        const lowerX = scale(lower, xDomain, [PADDING.left, WIDTH - PADDING.right]);
        const upperX = scale(upper, xDomain, [PADDING.left, WIDTH - PADDING.right]);
        const q1X = scale(q1, xDomain, [PADDING.left, WIDTH - PADDING.right]);
        const q3X = scale(q3, xDomain, [PADDING.left, WIDTH - PADDING.right]);
        const medianX = scale(median, xDomain, [PADDING.left, WIDTH - PADDING.right]);
        const outliers = Array.isArray(row.outliers) ? row.outliers.map(numberValue).filter((value): value is number => value !== null) : [];
        return (
          <g key={String(row.group ?? index)}>
            <text x={PADDING.left - 8} y={y + 3} textAnchor="end" className="visualization-category-label">{String(row.group ?? "All rows").slice(0, 16)}</text>
            <line x1={lowerX} y1={y} x2={upperX} y2={y} stroke="var(--text-muted)" strokeWidth="2" />
            <line x1={lowerX} y1={y - 5} x2={lowerX} y2={y + 5} stroke="var(--text-muted)" strokeWidth="2" />
            <line x1={upperX} y1={y - 5} x2={upperX} y2={y + 5} stroke="var(--text-muted)" strokeWidth="2" />
            <rect x={Math.min(q1X, q3X)} y={y - 7} width={Math.max(1, q3X - q1X)} height="14" rx="3" fill="var(--accent-text)" fillOpacity="0.32" stroke="var(--accent-text)" />
            <line x1={medianX} y1={y - 8} x2={medianX} y2={y + 8} stroke="var(--accent-text)" strokeWidth="2.5" />
            {outliers.map((value, outlierIndex) => <circle key={outlierIndex} cx={scale(value, xDomain, [PADDING.left, WIDTH - PADDING.right])} cy={y} r="3" fill="var(--data-cyan)"><title>{`Outlier: ${value}`}</title></circle>)}
            <text x={WIDTH - PADDING.right} y={y + 3} textAnchor="end" className="visualization-tiny-label">n={String(row.count ?? "?")}, outliers={String(row.outlier_count ?? 0)}</text>
          </g>
        );
      })}
      <text x={WIDTH / 2} y={dynamicHeight - 8} textAnchor="middle" className="visualization-axis-label">{response.x || "Value"}</text>
    </ChartFrame>
  );
}

function CorrelationChart({ response, svgRef }: { response: VisualizationResponse; svgRef?: Ref<SVGSVGElement> }) {
  const columns = Array.isArray(response.meta.columns) ? response.meta.columns.filter((value): value is string => typeof value === "string") : [];
  const size = Math.min(12, Math.max(1, columns.length));
  const cell = Math.min(230 / size, 210 / size);
  const lookup = new Map(response.data.map((row) => [`${String(row.row)}:${String(row.column)}`, row]));
  return (
    <ChartFrame svgRef={svgRef} label={chartTextSummary(response)}>
      {columns.slice(0, 12).map((column, columnIndex) => <text key={`x-${column}`} x={PADDING.left + 150 + columnIndex * cell + cell / 2} y={HEIGHT - PADDING.bottom + 18} textAnchor="middle" className="visualization-tiny-label" transform={`rotate(-45 ${PADDING.left + 150 + columnIndex * cell + cell / 2} ${HEIGHT - PADDING.bottom + 18})`}>{column.slice(0, 14)}</text>)}
      {columns.slice(0, 12).map((row, rowIndex) => <g key={row}><text x={PADDING.left + 138} y={PADDING.top + 20 + rowIndex * cell} textAnchor="end" className="visualization-tiny-label">{row.slice(0, 14)}</text>{columns.slice(0, 12).map((column, columnIndex) => {
        const item = lookup.get(`${row}:${column}`);
        const value = numberValue(item?.value);
        const x = PADDING.left + 150 + columnIndex * cell;
        const y = PADDING.top + 5 + rowIndex * cell;
        if (value === null) return <g key={column}><rect x={x} y={y} width={cell - 2} height={cell - 2} rx="2" fill="var(--surface-muted)" stroke="var(--border)" strokeDasharray="3 2"><title>{`${row} × ${column}: unavailable (${String(item?.reason ?? "insufficient data")}; n=${String(item?.valid_count ?? 0)})`}</title></rect><text x={x + cell / 2 - 1} y={y + cell / 2 + 3} textAnchor="middle" className="visualization-tiny-label">×</text></g>;
        return <g key={column}><rect x={x} y={y} width={cell - 2} height={cell - 2} rx="2" fill={value >= 0 ? "var(--chart-1)" : "var(--chart-2)"} fillOpacity={0.15 + Math.min(1, Math.abs(value)) * 0.8}><title>{`${row} × ${column}: r=${value.toFixed(3)}, n=${String(item?.valid_count ?? 0)}`}</title></rect>{cell >= 24 && <text x={x + cell / 2 - 1} y={y + cell / 2 + 3} textAnchor="middle" className="visualization-tiny-label">{value.toFixed(2)}</text>}</g>;
      })}</g>)}
      <text x={WIDTH - 70} y={HEIGHT - 16} className="visualization-axis-label">-1 ← 0 → +1</text>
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
    <ChartFrame svgRef={svgRef} label={chartTextSummary(response)}>
      {rows.map((row, index) => {
        const y = PADDING.top + index * rowHeight;
        const count = numberValue(row.count) ?? 0;
        const barWidth = (count / max) * chartWidth;
        return <g key={index}><text x={PADDING.left} y={y + rowHeight * 0.68} className="visualization-category-label">{String(row.category).slice(0, 28)}</text><rect x={PADDING.left + labelWidth} y={y + 5} width={barWidth} height={Math.max(8, rowHeight - 10)} rx="4" className="visualization-bar"><title>{String(row.category)}: {count}</title></rect><text x={PADDING.left + labelWidth + barWidth + 7} y={y + rowHeight * 0.68} className="visualization-value-label">{count}</text></g>;
      })}
    </ChartFrame>
  );
}

function HorizontalMetricChart({ response, labelKey, valueKey, svgRef }: { response: VisualizationResponse; labelKey: string; valueKey: string; svgRef?: Ref<SVGSVGElement> }) {
  const rows = response.data;
  const values = rows.map((row) => numberValue(row[valueKey]) ?? 0);
  const max = Math.max(1, ...values.map((value) => Math.abs(value)));
  const rowHeight = Math.min(36, (HEIGHT - PADDING.top - PADDING.bottom) / Math.max(rows.length, 1));
  const chartWidth = WIDTH - 240;
  return <ChartFrame svgRef={svgRef} label={chartTextSummary(response)}>{rows.map((row, index) => { const value = numberValue(row[valueKey]) ?? 0; const y = PADDING.top + index * rowHeight; const barWidth = Math.abs(value) / max * chartWidth; return <g key={index}><text x={PADDING.left} y={y + rowHeight * 0.68} className="visualization-category-label">{String(row[labelKey]).slice(0, 24)}</text><rect x={PADDING.left + 190} y={y + 6} width={barWidth} height={Math.max(8, rowHeight - 12)} rx="4" className="visualization-bar" /><text x={PADDING.left + 198 + barWidth} y={y + rowHeight * 0.68} className="visualization-value-label">{value.toPrecision(4)}</text></g>; })}</ChartFrame>;
}

export const VisualizationChart = forwardRef<SVGSVGElement, { response: VisualizationResponse }>(function VisualizationChart({ response }, ref) {
  const chart = response.chart_type;
  const chartElement = chart === "histogram" ? <HistogramChart response={response} svgRef={ref} />
    : chart === "density" ? <DensityChart response={response} svgRef={ref} />
      : chart === "category_frequency" ? <CategoryChart response={response} svgRef={ref} />
        : chart === "scatter" ? <ScatterChart response={response} svgRef={ref} />
          : chart === "box" ? <BoxChart response={response} svgRef={ref} />
            : chart === "correlation" ? <CorrelationChart response={response} svgRef={ref} />
              : chart === "missingness" ? <HorizontalMetricChart response={response} labelKey="column" valueKey="missing_percent" svgRef={ref} />
                : <HorizontalMetricChart response={response} labelKey="metric" valueKey="value" svgRef={ref} />;
  return <div className="visualization-chart-host">{chartElement}</div>;
});
