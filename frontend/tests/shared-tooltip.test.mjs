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
const uiRoot = new URL("components/ui/", sourceRoot);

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
    if (name.startsWith("./")) return loadSource(new URL(`${name.slice(2)}.tsx`, uiRoot));
    return require(name);
  };
  new Function("require", "module", "exports", compiled)(localRequire, loaded, loaded.exports);
  return loaded.exports;
}

const { Divider, Tooltip } = loadSource(new URL("components/ui/surfaces.tsx", sourceRoot));
const render = (component, props) => renderToStaticMarkup(createElement(component, props));

test("Tooltip retains its trigger and associates readable tooltip content for keyboard and assistive technology", () => {
  const markup = render(Tooltip, {
    label: "Explains a field or action in context.",
    children: createElement("span", { className: "tooltip-help" }, "?"),
  });
  const tooltipId = markup.match(/aria-describedby="([^"]+)"/)?.[1];
  assert.ok(tooltipId);
  assert.ok(markup.includes(`<span class="tooltip" role="note" tabindex="0" aria-describedby="${tooltipId}">`));
  assert.ok(markup.includes(`<span class="tooltip-content" id="${tooltipId}" role="tooltip">Explains a field or action in context.</span>`));
  assert.match(markup, /aria-hidden="true"/);
});

test("Tooltip and labelled Divider use shared theme tokens and motion-aware styles", () => {
  const css = readFileSync(new URL("../src/app/globals.css", import.meta.url), "utf8");
  const divider = render(Divider, { label: "Section divider" });
  assert.match(divider, /class="divider-with-label"/);
  assert.match(css, /\.divider-with-label\s*\{[^}]*color:\s*var\(--text-muted\)[^}]*font-size:\s*var\(--font-size-helper\)/s);
  assert.match(css, /\.tooltip-content\s*\{[^}]*max-width:\s*min\(230px, calc\(100vw - 24px\)\)/s);
  assert.match(css, /\.tooltip-content\s*\{[^}]*background:\s*var\(--tooltip-surface\)[^}]*color:\s*var\(--tooltip-text\)/s);
  assert.match(css, /\.tooltip:hover \.tooltip-content, \.tooltip:focus-visible \.tooltip-content/);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)/);
});
