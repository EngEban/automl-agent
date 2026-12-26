import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  dictionaries,
  directionForLocale,
  isLocale,
  readLocale,
  translate,
} from "../src/features/i18n/locale.ts";
import {
  buildSampleTabularCsv,
  onboardingProgress,
} from "../src/features/onboarding/sample-data.ts";
import {
  chartDataTable,
  chartTextSummary,
} from "../src/features/results/visualization/visualization-state.ts";
import { ApiError, supportReference } from "../src/lib/api/errors.ts";
import { estimatedRemainingMilliseconds, shortId } from "../src/lib/shared.ts";
import { APP_VERSION } from "../src/lib/app-version.ts";

const srcRoot = fileURLToPath(new URL("../src/", import.meta.url));

function readSrc(relative) {
  return readFileSync(join(srcRoot, relative), "utf8");
}

function allSourceFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return allSourceFiles(path);
    return /\.(ts|tsx|css)$/.test(entry.name) ? [path] : [];
  });
}

test("PUX-06: locale foundation covers en/ar with RTL for Arabic", () => {
  assert.equal(isLocale("ar"), true);
  assert.equal(isLocale("fr"), false);
  assert.equal(directionForLocale("ar"), "rtl");
  assert.equal(directionForLocale("en"), "ltr");
  assert.equal(readLocale({ getItem: () => "ar" }), "ar");
  assert.equal(readLocale({ getItem: () => "junk" }), "en");
  assert.deepEqual(Object.keys(dictionaries.ar).sort(), Object.keys(dictionaries.en).sort());
  assert.notEqual(translate("ar", "nav.datasets"), translate("en", "nav.datasets"));
  const layout = readSrc("app/layout.tsx");
  assert.match(layout, /IBM_Plex_Sans_Arabic/);
  assert.doesNotMatch(layout, /fonts\.googleapis\.com/);
});

test("PUX-05/25: sample CSV is deterministic with a target; onboarding derives from counts", () => {
  const csv = buildSampleTabularCsv(50);
  assert.equal(csv, buildSampleTabularCsv(50));
  const lines = csv.trim().split("\n");
  assert.equal(lines.length, 51);
  assert.match(lines[0], /churned$/);
  assert.ok(lines.slice(1).every((line) => /,yes$|,no$/.test(line)));
  assert.equal(onboardingProgress(null).isFirstRun, false);
  assert.equal(onboardingProgress({ datasets_total: 0, runs_total: 0, models_total: 0 }).isFirstRun, true);
  const mid = onboardingProgress({ datasets_total: 1, runs_total: 1, models_total: 0 });
  assert.equal(mid.completedSteps, 2);
  assert.equal(mid.isComplete, false);
  assert.equal(onboardingProgress({ datasets_total: 1, runs_total: 1, models_total: 1 }).isComplete, true);
});

test("PUX-10: chart summary and data table expose values as text", () => {
  const response = {
    chart_type: "category_frequency", x: "plan", y: null, row_count: 240,
    sample_count: 240, sampled: false,
    data: [{ category: "basic", count: 90 }, { category: "plus", count: 150 }],
  };
  const summary = chartTextSummary(response);
  assert.match(summary, /Category frequency chart of plan/);
  assert.match(summary, /2 data points/);
  const table = chartDataTable(response);
  assert.deepEqual(table.columns, ["category", "count"]);
  assert.deepEqual(table.rows[0], ["basic", "90.000"]);
  assert.equal(table.truncated, false);
});

test("PUX-20: support reference is short and leaks no body", () => {
  const error = new ApiError("raw secret detail", 500, { detail: "secret" }, "internal_error", {
    requestId: "req-123",
  });
  const reference = supportReference(error, new Date("2026-12-26T10:00:00Z"));
  assert.equal(reference, "HTTP 500 · internal_error · request req-123 · 2026-12-26T10:00:00Z");
  assert.doesNotMatch(reference, /secret/);
});

test("PUX-16: ETA only when progress can support an estimate", () => {
  assert.equal(estimatedRemainingMilliseconds(60_000, 50), 60_000);
  assert.equal(estimatedRemainingMilliseconds(60_000, 2), null);
  assert.equal(estimatedRemainingMilliseconds(60_000, 100), null);
  assert.equal(estimatedRemainingMilliseconds(null, 50), null);
});

test("PUX-15: shortId truncates UUIDs for display", () => {
  assert.equal(shortId("123e4567-e89b-12d3-a456-426614174000"), "123e4567…");
  assert.equal(shortId("short"), "short");
});

test("PUX-08: visible version matches package.json", () => {
  const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
  assert.equal(APP_VERSION, pkg.version);
});

test("PUX-09: legacy palette and alias names are gone; eyebrow uses accent token", () => {
  const offenders = [];
  for (const file of allSourceFiles(srcRoot)) {
    const text = readFileSync(file, "utf8");
    for (const needle of ["#64748b", "#2563eb", "#8b5cf6", "#5b4da3", "brand-violet", "brand-blue", "brand-purple"]) {
      if (text.includes(needle)) offenders.push(`${file}: ${needle}`);
    }
  }
  assert.deepEqual(offenders, []);
  assert.match(readSrc("app/globals.css"), /\.page-eyebrow, \.section-overline \{[^}]*color: var\(--accent-text\)/);
});

test("PUX-09: accent text meets 4.5:1 on both canvases", () => {
  const luminance = (hex) => {
    const channels = [1, 3, 5].map((index) => parseInt(hex.slice(index, index + 2), 16) / 255)
      .map((value) => (value <= 0.03928 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4));
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
  };
  const ratio = (a, b) => {
    const [la, lb] = [luminance(a), luminance(b)];
    return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
  };
  assert.ok(ratio("#B84800", "#F3F1EA") >= 4.5, "light accent contrast");
  assert.ok(ratio("#FF9A4D", "#0A0A09") >= 4.5, "dark accent contrast");
});

test("PUX-19/21/22/23/24: no window.confirm, fake status, or internal labels remain", () => {
  const offenders = [];
  for (const file of allSourceFiles(srcRoot)) {
    if (file.endsWith("confirm-dialog.tsx")) continue;
    const text = readFileSync(file, "utf8");
    for (const needle of ["window.confirm(", "Preview environment", "Image parity", "the AI workspace", "Start background import\" : \"Add image dataset"]) {
      if (text.includes(needle)) offenders.push(`${file}: ${needle}`);
    }
  }
  assert.deepEqual(offenders, []);
});

test("PUX-03/04: dashboard hero offers equal import paths and the free path first", () => {
  const hero = readSrc("features/dashboard/dashboard-sections.tsx");
  assert.match(hero, /hero\.trainFree/);
  assert.match(hero, /\/workspace\/datasets\?add=image/);
  assert.match(hero, /hero\.askAgent/);
});
