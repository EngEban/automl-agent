import assert from "node:assert/strict";
import test from "node:test";

import { resolveSvgCssVariables, visualizationCsv } from "../src/features/results/visualization/export-utils.ts";

test("SVG export resolves semantic theme tokens including aliases", () => {
  const source = '<svg><rect fill="var(--brand-violet)"/><path stroke="var(--chart-2)"/></svg>';
  assert.equal(resolveSvgCssVariables(source, {
    "--brand-violet": "var(--accent-text)",
    "--accent-text": "#B84800",
    "--chart-2": "#17756F",
  }), '<svg><rect fill="#B84800"/><path stroke="#17756F"/></svg>');
});

test("CSV export uses first-seen column order and escapes commas, quotes, and newlines", () => {
  const csv = visualizationCsv([
    { x: 1, label: "a,b" },
    { extra: "line\n\"two\"", x: 2, label: "plain" },
  ]);

  assert.equal(csv, 'x,label,extra\r\n1,"a,b",\r\n2,plain,"line\n""two"""');
});

test("CSV export leaves nulls empty and serializes structured outlier values", () => {
  const csv = visualizationCsv([
    { group: "A", median: null, outliers: [100, 101] },
  ]);

  assert.equal(csv, 'group,median,outliers\r\nA,,"[100,101]"');
});

test("CSV export prefixes formula-leading text values so spreadsheet apps treat them as text", () => {
  const csv = visualizationCsv([
    { equals: "=1+1", plus: "+cmd", minus: "-2+3", at: "@SUM(A1:A2)", whitespace: "  =1+1" },
  ]);

  assert.equal(csv, "equals,plus,minus,at,whitespace\r\n'=1+1,'+cmd,'-2+3,'@SUM(A1:A2),'  =1+1");
});

test("CSV export returns an empty string for an empty response", () => {
  assert.equal(visualizationCsv([]), "");
});

test("CSV export serializes only rows supplied from the bounded visualization response", () => {
  const visibleChartRows = [{ x: 1, y: 2 }, { x: 3, y: 4 }];

  assert.equal(visualizationCsv(visibleChartRows), "x,y\r\n1,2\r\n3,4");
});
