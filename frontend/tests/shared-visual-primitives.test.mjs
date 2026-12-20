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
const ui = new URL("../src/components/ui/", import.meta.url);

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
    if (name === "@/lib/utils") return loadSource(new URL("../src/lib/utils.ts", import.meta.url));
    if (name.startsWith("./")) return loadSource(new URL(name + ".tsx", ui));
    return require(name);
  };
  new Function("require", "module", "exports", compiled)(localRequire, loaded, loaded.exports);
  return loaded.exports;
}

const { Button } = loadSource(new URL("button.tsx", ui));
const { Badge, StatusIndicator, Card } = loadSource(new URL("surfaces.tsx", ui));
const { Alert, EmptyState, Skeleton } = loadSource(new URL("feedback.tsx", ui));
const render = (component, props, ...children) => renderToStaticMarkup(createElement(component, props, ...children));

test("buttons retain their labels and disable interaction while loading", () => {
  const loading = render(Button, { loading: true, variant: "primary" }, "Save");
  assert.match(loading, /disabled=""/);
  assert.match(loading, /aria-busy="true"/);
  assert.match(loading, /aria-hidden="true"/);
  assert.match(loading, /Save/);
  assert.doesNotMatch(loading, /role="status"/);
  assert.match(render(Button, { disabled: true, variant: "destructive" }, "Remove"), /button-destructive/);
});

test("status markers supplement readable labels and generic badges remain unchanged", () => {
  assert.match(render(StatusIndicator, { label: "Running", tone: "running", marker: "running" }), /data-marker="running"[^>]*aria-hidden="true"/);
  assert.match(render(Badge, { tone: "partial", marker: "partial" }, "Partial"), /badge-partial/);
  assert.doesNotMatch(render(Badge, { tone: "neutral" }, "Version 1"), /status-dot/);
  assert.doesNotMatch(render(Card, {}, "Content"), /card-interactive|card-hover/);
});

test("the shared status primitive represents every documented run state by marker and label", () => {
  const statuses = [
    ["success", "dot", "Completed"],
    ["running", "running", "Running"],
    ["awaiting", "awaiting-input", "Awaiting input"],
    ["awaiting", "awaiting-approval", "Awaiting approval"],
    ["neutral", "queued", "Queued"],
    ["neutral", "cancelling", "Cancelling"],
    ["neutral", "cancelled", "Cancelled"],
    ["partial", "partial", "Partially completed"],
    ["error", "dot", "Failed"],
    ["neutral", "dot", "Status unavailable"],
  ];
  for (const [tone, marker, label] of statuses) {
    const markup = render(StatusIndicator, { label, tone, marker });
    assert.match(markup, new RegExp(`status-${tone}`));
    assert.match(markup, new RegExp(`data-marker="${marker}"`));
    assert.match(markup, new RegExp(label));
  }
});

test("feedback retains semantic announcements and decorative loading placeholders", () => {
  assert.match(render(Alert, { tone: "error", title: "Failed" }, "Try again"), /role="alert"/);
  assert.match(render(Alert, { tone: "success", title: "Saved" }, "Complete"), /role="status"/);
  assert.match(render(EmptyState, { title: "No results", description: "Try another filter", variant: "search" }), /No results/);
  assert.match(render(Skeleton, {}), /aria-hidden="true"/);
});
