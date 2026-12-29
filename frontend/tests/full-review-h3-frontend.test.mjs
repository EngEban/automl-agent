import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { registerHooks } from "node:module";
import { resolve } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

// Same @/ alias hook as repair-phase6-core.test.mjs.
const sourceDirectory = fileURLToPath(new URL("../src/", import.meta.url));
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith("./") || specifier.startsWith("../")) {
      if (!/\.(ts|tsx|mjs|js|json)$/.test(specifier)) {
        return nextResolve(`${specifier}.ts`, context);
      }
      return nextResolve(specifier, context);
    }
    if (!specifier.startsWith("@/")) return nextResolve(specifier, context);
    return {
      url: pathToFileURL(resolve(sourceDirectory, `${specifier.slice(2)}.ts`)).href,
      shortCircuit: true,
    };
  },
});

const { csvCell } = await import("../src/lib/csv.ts");
const { buildBatchPredictionCsv } = await import("../src/features/models/batch-prediction-state.ts");
const { visualizationCsv } = await import("../src/features/results/visualization/export-utils.ts");
const { dictionaries, formatDate, formatNumber, translate } = await import("../src/features/i18n/locale.ts");
const { columnWindow, MAX_VISIBLE_COLUMNS } = await import("../src/features/agent-workspace/column-picker-state.ts");
const { decimatePoints, MAX_RENDERED_POINTS } = await import(
  "../src/features/results/visualization/dimensionality-reduction-visualization-state.ts"
);
const { assertArray, assertFields, assertPage } = await import("../src/lib/api/response-validation.ts");
const { ApiResponseError } = await import("../src/lib/api/errors.ts");

// FE-3: CSV formula injection.
test("csvCell neutralizes formula payloads including whitespace/tab prefixes", () => {
  for (const payload of ["=2+2", "+2+2", "-2+2", "@SUM(A1:A9)", "  =cmd", "\t=cmd", "\r\n@cmd", " =HYPERLINK(\"x\")"]) {
    const cell = csvCell(payload);
    assert.ok(cell.startsWith("'") || cell.startsWith("\"'"), `${JSON.stringify(payload)} -> ${cell}`);
  }
  assert.equal(csvCell("plain"), "plain");
  assert.equal(csvCell("a,b"), '"a,b"');
  assert.equal(csvCell(-5), "-5"); // numeric values cannot smuggle formulas
  assert.equal(csvCell(null), "");
  assert.equal(csvCell(undefined), "");
});

test("batch prediction CSV export sanitizes user cells and headers", () => {
  const csv = buildBatchPredictionCsv(
    ["=evil", "note"],
    [["@SUM(1+1)", "ok"], ["\t=cmd", "fine"]],
    [
      { prediction: "=1+1", classProbabilities: "", status: "success", error: "" },
      { prediction: "x", classProbabilities: "", status: "success", error: "" },
    ],
  );
  assert.match(csv, /'=evil/);
  assert.match(csv, /'@SUM\(1\+1\)/);
  assert.match(csv, /'\t=cmd/);
  assert.match(csv, /'=1\+1/);
  assert.equal(visualizationCsv([{ a: "=2+2" }]), "a\r\n'=2+2");
});

// FE-1: RTL physical-property gate for globals.css.
test("globals.css bans physical inline properties outside the allowlist", async () => {
  const css = await readFile(new URL("../src/app/globals.css", import.meta.url), "utf8");
  const banned = /(?:^|[;{]\s*)(?:left|right)\s*:|(?:margin|padding|border)-(?:left|right)(?:-[a-z]+)?\s*:|text-align\s*:\s*(?:left|right)\b/g;
  const offenders = [];
  for (const line of css.split("\n")) {
    // Allowlist: tooltip centering pairs left:50% with translate(-50%),
    // which is correct in both directions.
    if (line.includes(".tooltip-content")) continue;
    if (banned.test(line)) offenders.push(line.trim().slice(0, 120));
    banned.lastIndex = 0;
  }
  assert.deepEqual(offenders, []);
  // RTL foundations: joined Arabic letters, mirrored switch/drawer/icons.
  assert.match(css, /\[dir="rtl"\] body, \[dir="rtl"\] body \* \{ letter-spacing: 0 !important; \}/);
  assert.match(css, /\[dir="rtl"\] \.switch-on \.switch-thumb \{ transform: translateX\(-15px\); \}/);
  assert.match(css, /\[dir="rtl"\] \.app-sidebar \{ transform: translateX\(103%\)/);
  assert.match(css, /\[dir="rtl"\] \.lucide-chevron-right/);
  assert.match(css, /\[dir="rtl"\] \{ --line-height-body: 24px;/);
});

// FE-2: i18n dictionary + formatters.
test("dictionaries stay in sync, typo fixed, auth copy localized", () => {
  assert.deepEqual(Object.keys(dictionaries.ar).sort(), Object.keys(dictionaries.en).sort());
  const arText = Object.values(dictionaries.ar).join(" ");
  assert.doesNotMatch(arText, /جدولة/);
  assert.match(arText, /جدولية/);
  assert.equal(translate("en", "auth.login.title"), "Welcome back");
  assert.notEqual(translate("ar", "auth.login.title"), translate("en", "auth.login.title"));
  assert.notEqual(translate("ar", "auth.register.title"), translate("en", "auth.register.title"));
});

test("formatNumber/formatDate follow the selected locale with Latin digits", () => {
  assert.equal(formatNumber("en", 1234567), "1,234,567");
  const arNumber = formatNumber("ar", 1234567);
  assert.match(arNumber, /[0-9]/); // nu-latn: no Arabic-Indic digits
  assert.doesNotMatch(arNumber, /[٠-٩]/);
  const date = new Date(2026, 0, 15);
  assert.match(formatDate("en", date, { dateStyle: "medium" }), /Jan/);
  assert.doesNotMatch(formatDate("ar", date, { dateStyle: "medium" }), /Jan/);
});

// FE-5: DOM budgets for large lists.
test("columnWindow caps rendering and filters by search", () => {
  const columns = Array.from({ length: 2000 }, (_, index) => `col_${index}`);
  const all = columnWindow(columns, "");
  assert.equal(all.visible.length, MAX_VISIBLE_COLUMNS);
  assert.equal(all.matching, 2000);
  assert.equal(all.total, 2000);
  const filtered = columnWindow(columns, "col_199");
  assert.equal(filtered.matching, 11); // col_199, col_1990..col_1999
  assert.ok(filtered.visible.every((column) => column.includes("col_199")));
  assert.equal(columnWindow(columns, "missing").matching, 0);
});

test("decimatePoints caps SVG points and keeps the inspected row", () => {
  const points = Array.from({ length: 2000 }, (_, index) => ({ row_index: index }));
  const decimated = decimatePoints(points, MAX_RENDERED_POINTS, 1999);
  assert.equal(decimated.length, MAX_RENDERED_POINTS);
  assert.ok(decimated.some((point) => point.row_index === 1999));
  assert.equal(decimatePoints(points.slice(0, 10)).length, 10);
});

// FE-6: malformed payloads surface as ApiResponseError, not white screens.
test("response validators reject malformed list/detail payloads", () => {
  assert.throws(() => assertArray({ items: [] }), ApiResponseError);
  assert.throws(() => assertArray(null), ApiResponseError);
  assert.deepEqual(assertArray([1, 2]), [1, 2]);
  assert.throws(() => assertPage({ items: [] }), ApiResponseError); // missing total
  assert.throws(() => assertPage({ items: "x", total: 1 }), ApiResponseError);
  assert.throws(() => assertPage(null), ApiResponseError);
  assert.equal(assertPage({ items: [], total: 0 }).total, 0);
  const fields = { id: "string", version: "number", models: "array" };
  assert.throws(() => assertFields({ id: "x", version: "1", models: [] }, fields), ApiResponseError);
  assert.throws(() => assertFields({ id: "x", version: 1 }, fields), ApiResponseError);
  assert.throws(() => assertFields([1, 2], fields), ApiResponseError);
  assert.throws(() => assertFields(null, fields), ApiResponseError);
  assert.equal(assertFields({ id: "x", version: 1, models: [] }, fields).id, "x");
});
