// T-04: real component render tests without a new test dependency.
//
// The suite historically tested pure *-state.ts logic and read TSX
// source as text. These tests transpile the actual components with
// the project's own TypeScript compiler and server-render them with
// react-dom/server, asserting on the produced HTML (roles, labels,
// disabled/loading states) instead of source text. Interactive DOM
// behaviour remains covered by the Playwright e2e/axe specs; this
// layer catches render/ARIA regressions in CI on every run.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import ts from "typescript";

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcRoot = path.join(frontendRoot, "src");
const workDir = mkdtempSync(path.join(tmpdir(), "melyron-component-tests-"));
const emitted = new Map();

function resolveSource(specifier, fromFile) {
  let base;
  if (specifier.startsWith("@/")) {
    base = path.join(srcRoot, specifier.slice(2));
  } else if (specifier.startsWith(".")) {
    base = path.resolve(path.dirname(fromFile), specifier);
  } else {
    return null; // bare package import: leave for Node resolution
  }
  for (const candidate of [`${base}.tsx`, `${base}.ts`, path.join(base, "index.tsx"), path.join(base, "index.ts")]) {
    try {
      readFileSync(candidate);
      return candidate;
    } catch {
      // try next candidate
    }
  }
  throw new Error(`Cannot resolve ${specifier} from ${fromFile}`);
}

function emit(sourceFile) {
  if (emitted.has(sourceFile)) return emitted.get(sourceFile);
  const relative = path.relative(srcRoot, sourceFile).replace(/\.(tsx|ts)$/, ".mjs");
  const outputFile = path.join(workDir, relative);
  emitted.set(sourceFile, outputFile);
  const source = readFileSync(sourceFile, "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      jsx: ts.JsxEmit.ReactJSX,
      module: ts.ModuleKind.ESNext,
      target: ts.ScriptTarget.ES2022,
    },
    fileName: sourceFile,
  });
  const rewritten = outputText.replace(
    /(from\s+|import\s*\(\s*)(["'])([^"']+)\2/g,
    (match, prefix, quote, specifier) => {
      if (specifier === "next/image") {
        const stub = path.join(workDir, "next-image-stub.mjs");
        writeFileSync(
          stub,
          `import React from '${import.meta.resolve("react")}';\n` +
            "export default function Image(props) { const { src, alt, width, height } = props; " +
            "return React.createElement('img', { src, alt, width, height }); }\n",
        );
        return `${prefix}${quote}${pathToFileURL(stub).href}${quote}`;
      }
      const resolved = resolveSource(specifier, sourceFile);
      if (!resolved) {
        // Resolve bare imports from this test file's location so
        // temp files outside the tree still find React etc.
        return `${prefix}${quote}${import.meta.resolve(specifier)}${quote}`;
      }
      return `${prefix}${quote}${pathToFileURL(emit(resolved)).href}${quote}`;
    },
  );
  mkdirSync(path.dirname(outputFile), { recursive: true });
  writeFileSync(outputFile, rewritten);
  return outputFile;
}

async function loadComponent(relativePath) {
  const entry = emit(path.join(srcRoot, relativePath));
  return import(pathToFileURL(entry).href);
}

const React = (await import("react")).default;
const { renderToString } = await import("react-dom/server");
const h = React.createElement;

test.after(() => rmSync(workDir, { recursive: true, force: true }));

test("EmptyState renders title, description and action", async () => {
  const { EmptyState } = await loadComponent("components/ui/feedback.tsx");
  const html = renderToString(
    h(EmptyState, {
      title: "No datasets yet",
      description: "Import a table or an image ZIP to begin.",
      variant: "search",
      action: h("button", { type: "button" }, "Import dataset"),
    }),
  );
  assert.match(html, /No datasets yet/);
  assert.match(html, /Import a table or an image ZIP/);
  assert.match(html, /<button[^>]*>Import dataset<\/button>/);
  assert.match(html, /empty-state-search/);
});

test("Alert exposes role=alert for errors and role=status otherwise", async () => {
  const { Alert } = await loadComponent("components/ui/feedback.tsx");
  const errorHtml = renderToString(
    h(Alert, { tone: "error", title: "Upload failed" }, "The file was too large."),
  );
  assert.match(errorHtml, /role="alert"/);
  assert.match(errorHtml, /Upload failed/);
  const okHtml = renderToString(
    h(Alert, { tone: "success", title: "Saved" }, "Done."),
  );
  assert.match(okHtml, /role="status"/);
});

test("Button loading state disables interaction and announces busy", async () => {
  const { Button } = await loadComponent("components/ui/button.tsx");
  const html = renderToString(h(Button, { loading: true }, "Train model"));
  assert.match(html, /disabled=""/);
  assert.match(html, /aria-busy="true"/);
  assert.match(html, /Train model/);
  const idle = renderToString(h(Button, { variant: "outline" }, "Cancel"));
  assert.doesNotMatch(idle, /disabled=""/);
});

test("Tabs render tablist semantics with the first enabled tab selected", async () => {
  const { Tabs } = await loadComponent("components/ui/tabs.tsx");
  const html = renderToString(
    h(Tabs, {
      label: "Results sections",
      items: [
        { id: "overview", label: "Overview", content: h("p", null, "Overview body") },
        { id: "reports", label: "Reports", content: h("p", null, "Reports body") },
        { id: "off", label: "Disabled", content: h("p", null, "Hidden"), disabled: true },
      ],
    }),
  );
  assert.match(html, /role="tablist"/);
  assert.match(html, /aria-label="Results sections"/);
  assert.match(html, /aria-selected="true"[^>]*>Overview|Overview/);
  assert.match(html, /Overview body/);
  assert.doesNotMatch(html, /Reports body/);
});

test("Spinner is a status region unless decorative", async () => {
  const { Spinner } = await loadComponent("components/ui/spinner.tsx");
  assert.match(renderToString(h(Spinner, { label: "Training" })), /role="status"/);
  assert.match(renderToString(h(Spinner, { label: "Training" })), /aria-label="Training"/);
  assert.doesNotMatch(
    renderToString(h(Spinner, { decorative: true })),
    /role="status"/,
  );
});
