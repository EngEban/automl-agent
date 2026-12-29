import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import test from "node:test";
import ts from "typescript";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const require = createRequire(import.meta.url);
const modules = new Map();
const sourceRoot = new URL("../src/", import.meta.url);

function loadSource(url) {
  const path = fileURLToPath(url);
  if (modules.has(path)) return modules.get(path).exports;
  const loaded = { exports: {} };
  modules.set(path, loaded);
  const source = readFileSync(url, "utf8");
  const compiled = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      jsx: ts.JsxEmit.ReactJSX,
      esModuleInterop: true,
    },
  }).outputText;
  const localRequire = (name) => {
    if (name === "@/lib/utils") return loadSource(new URL("lib/utils.ts", sourceRoot));
    // FRESH-F4: Modal localizes its close label via useLocale.
    if (name === "@/features/i18n/locale-provider") {
      return { useLocale: () => ({ t: (key) => (key === "common.closeDialog" ? "Close dialog" : key) }) };
    }
    return require(name);
  };
  new Function("require", "module", "exports", compiled)(localRequire, loaded, loaded.exports);
  return loaded.exports;
}

const { DataTable } = loadSource(new URL("components/ui/data-table.tsx", sourceRoot));
const { Modal } = loadSource(new URL("components/ui/modal.tsx", sourceRoot));
const { Tabs } = loadSource(new URL("components/ui/tabs.tsx", sourceRoot));
const render = (component, props) => renderToStaticMarkup(createElement(component, props));

test("DataTable keeps its semantic table and custom wrapper and table classes", () => {
  const markup = render(DataTable, {
    "aria-label": "Recent runs",
    className: "runs-table",
    wrapperClassName: "recent-runs-scroll",
    children: createElement(
      "tbody",
      null,
      createElement("tr", null, createElement("th", { scope: "row" }, "Run 1"), createElement("td", null, "Complete")),
    ),
  });
  assert.match(markup, /<div class="data-table-scroll recent-runs-scroll"><table class="data-table runs-table" aria-label="Recent runs">/);
  assert.match(markup, /<th scope="row">Run 1<\/th><td>Complete<\/td>/);
});

test("Modal remains a native dialog with title, optional description, and an accessible close control", () => {
  const described = render(Modal, {
    open: true,
    onClose: () => {},
    title: "Delete dataset?",
    description: "Review associated records before confirming.",
    children: createElement("p", null, "This action requires confirmation."),
  });
  const titleId = described.match(/aria-labelledby="([^"]+)"/)?.[1];
  const descriptionId = described.match(/aria-describedby="([^"]+)"/)?.[1];
  assert.ok(titleId);
  assert.ok(descriptionId);
  assert.ok(described.includes(`<dialog class="modal" aria-labelledby="${titleId}" aria-describedby="${descriptionId}">`));
  assert.ok(described.includes(`<h2 id="${titleId}">Delete dataset?</h2>`));
  assert.ok(described.includes(`<p class="modal-description" id="${descriptionId}">Review associated records before confirming.</p>`));
  assert.match(described, /aria-label="Close dialog"/);
  assert.match(described, /This action requires confirmation\./);

  const legacy = render(Modal, { open: false, onClose: () => {}, title: "Import a dataset" });
  assert.match(legacy, /<dialog class="modal" aria-labelledby="[^"]+">/);
  assert.doesNotMatch(legacy, /aria-describedby=/);
});

test("Tabs keep their ARIA relationships, initial active item, disabled state, and active-only panel", () => {
  const markup = render(Tabs, {
    label: "Run details",
    items: [
      { id: "summary", label: "Summary", content: createElement("p", null, "Summary content") },
      { id: "artifacts", label: "Artifacts", disabled: true, content: createElement("p", null, "Hidden artifacts") },
      { id: "events", label: "Events", content: createElement("p", null, "Events content") },
    ],
  });
  assert.match(markup, /role="tablist" aria-label="Run details"/);
  assert.match(markup, /role="tab"[^>]*aria-selected="true"[^>]*aria-controls="[^"]+"[^>]*tabindex="0"/);
  assert.match(markup, /role="tab"[^>]*disabled=""[^>]*aria-disabled="true"/);
  assert.match(markup, /role="tabpanel" aria-labelledby="[^"]+" tabindex="0"><p>Summary content<\/p>/);
  assert.doesNotMatch(markup, /Hidden artifacts|Events content/);
});

test("shared tables, dialogs, and tabs use Carbon & Citrus tokens and responsive states", () => {
  const css = readFileSync(new URL("../src/app/globals.css", import.meta.url), "utf8");
  assert.match(css, /\.data-table-scroll\s*\{[^}]*overflow-x:\s*auto[^}]*background:\s*var\(--surface\)/s);
  assert.match(css, /\.data-table thead th\s*\{[^}]*font-family:\s*var\(--font-family-mono\)[^}]*text-transform:\s*uppercase/s);
  assert.match(css, /\.data-table tbody tr\[aria-selected="true"\]\s*\{[^}]*var\(--brand-lemon\)/s);
  assert.match(css, /\.data-table tbody tr:hover td:first-child[^\{]*\{[^}]*var\(--brand-lemon\)/s);
  assert.match(css, /\.modal::backdrop\s*\{[^}]*background:\s*var\(--scrim\)[^}]*blur\(6px\)/s);
  assert.match(css, /\.modal\s*\{[^}]*backdrop-filter:\s*blur\(8px\) saturate\(1\.2\)/s);
  assert.match(css, /\.modal-content > \.modal-description\s*\{/);
  assert.match(css, /\.tab-list\s*\{[^}]*overflow-x:\s*auto/s);
  assert.match(css, /\.tab\[aria-selected="true"\]::after\s*\{[^}]*background:\s*var\(--brand-lemon\)/s);
  assert.match(css, /\.tab:focus-visible\s*\{/);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)/);
});
