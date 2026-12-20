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
    return require(name);
  };
  new Function("require", "module", "exports", compiled)(localRequire, loaded, loaded.exports);
  return loaded.exports;
}

const { CheckboxField, PasswordInput, SelectField, TextInput } = loadSource(
  new URL("components/ui/form-controls.tsx", sourceRoot),
);
const render = (component, props) => renderToStaticMarkup(createElement(component, props));

test("text fields retain native semantics and connect required, hint, and error states", () => {
  const required = render(TextInput, {
    label: "Email address",
    id: "email",
    type: "email",
    required: true,
    hint: "Use your work email.",
    "aria-describedby": "email-help",
  });
  assert.match(required, /<label[^>]*for="email"[^>]*>Email address<span class="field-required" aria-hidden="true"> \*<\/span><\/label>/);
  assert.match(required, /type="email"[^>]*id="email"[^>]*required=""/);
  assert.match(required, /aria-describedby="email-help email-hint"/);
  assert.match(required, /id="email-hint"/);

  const readOnly = render(TextInput, {
    label: "Locked value",
    readOnly: true,
    disabled: true,
    "aria-busy": "true",
  });
  assert.match(readOnly, /readonly=""/i);
  assert.match(readOnly, /disabled=""/);
  assert.match(readOnly, /aria-busy="true"/);

  const invalid = render(TextInput, {
    label: "Email address",
    id: "email",
    error: "Enter a valid email address.",
    "aria-describedby": "email-help",
  });
  assert.match(invalid, /class="input input-error"/);
  assert.match(invalid, /aria-invalid="true"/);
  assert.match(invalid, /aria-describedby="email-help email-error"/);
  assert.match(invalid, /id="email-error" role="alert"/);
});

test("password visibility control and autocomplete remain available", () => {
  const markup = render(PasswordInput, {
    label: "Password",
    autoComplete: "current-password",
    required: true,
  });
  assert.match(markup, /type="password"/);
  assert.match(markup, /autocomplete="current-password"/i);
  assert.match(markup, /aria-label="Show password"/);
  assert.match(markup, /aria-pressed="false"/);
  assert.match(markup, /type="button"/);
});

test("native selects preserve validation and support disabled options", () => {
  const markup = render(SelectField, {
    label: "Estimator",
    id: "estimator",
    required: true,
    defaultValue: "supported",
    error: "Choose an available estimator.",
    options: [
      { label: "Choose an estimator", value: "", disabled: true },
      { label: "Supported", value: "supported" },
    ],
  });
  assert.match(markup, /<select[^>]*id="estimator"[^>]*required=""[^>]*aria-invalid="true"/);
  assert.match(markup, /<option value="" disabled="">Choose an estimator<\/option>/);
  assert.match(markup, /<option value="supported" selected="">Supported<\/option>/);
  assert.match(markup, /id="estimator-error" role="alert"/);
});

test("checkbox required and invalid states remain associated with their text", () => {
  const markup = render(CheckboxField, {
    label: "Accept terms",
    id: "terms",
    required: true,
    error: "Acceptance is required.",
  });
  assert.match(markup, /<label class="checkbox-field" for="terms">/);
  assert.match(markup, /type="checkbox"[^>]*required=""[^>]*aria-invalid="true"/);
  assert.match(markup, /Accept terms<span class="field-required" aria-hidden="true"> \*<\/span>/);
  assert.match(markup, /aria-describedby="terms-error"/);
});

test("shared form styles use Carbon & Citrus states and keep multiline controls usable", () => {
  const css = readFileSync(new URL("../src/app/globals.css", import.meta.url), "utf8");
  assert.match(css, /\.field-label\s*\{[^}]*font-family:\s*var\(--font-family-mono\)[^}]*text-transform:\s*uppercase/s);
  assert.match(css, /\.input\s*\{[^}]*height:\s*42px[^}]*background:\s*var\(--surface-muted\)[^}]*font-size:\s*var\(--font-size-body\)/s);
  assert.match(css, /\.input:focus\s*\{[^}]*border-color:\s*var\(--brand-lemon\)[^}]*0 0 0 4px[^}]*var\(--brand-lemon\)/s);
  assert.match(css, /\.input:hover[^\{]*\{[^}]*border-color:\s*var\(--brand-orange\)/s);
  assert.match(css, /textarea\.input\s*\{[^}]*height:\s*auto[^}]*resize:\s*vertical/s);
  assert.match(css, /\.input:read-only:not\(:disabled\)/);
  assert.match(css, /\.select-input option:checked\s*\{[^}]*var\(--brand-lemon\)/s);
  assert.match(css, /:focus-visible\s*\{[^}]*outline:\s*3px/s);
});
