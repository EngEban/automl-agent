import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

// Batch 06 (UI/UX & Windows desktop behaviour): source contracts
// for the scroll/layout traps found by audit. The installed-window
// proof lives in desktop/e2e/windows-ui-e2e.mjs (displayTour /
// scrollAudit); these tests keep the CSS fixes from regressing
// silently between Windows CI runs.
const root = new URL("../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, root), "utf8");
const globals = read("src/app/globals.css");
const e2e = read("../desktop/e2e/windows-ui-e2e.mjs");

test("sidebar navigation can shrink and scroll in a short window", () => {
  // Without flex + min-height: 0 the nav refuses to shrink below
  // its content, overflow-y never engages, and the last items are
  // clipped by the sidebar's overflow: hidden with no scroll path.
  const rule = globals.match(/\.sidebar-navigation \{[^}]*\}/)?.[0] ?? "";
  assert.match(rule, /flex: 1 1 auto/);
  assert.match(rule, /min-height: 0/);
  assert.match(rule, /overflow-y: auto/);
});

test("desktop sidebar stays in flow at the 900px minimum window", () => {
  // min_inner_size is 900x600; the web mobile breakpoint is
  // max-width: 900px, so at the smallest allowed window the
  // sidebar used to become a hidden off-canvas drawer.
  assert.match(
    globals,
    /@media \(min-width: 700px\) and \(max-width: 900px\) \{[\s\S]*?html\[data-melyron-desktop\] \.app-sidebar/,
  );
  assert.match(globals, /html\[data-melyron-desktop\] \.mobile-menu-button/);
});

test("agent conversation fits short windows instead of exceeding them", () => {
  assert.match(
    globals,
    /@media \(max-height: 720px\) \{[\s\S]*?\.agent-conversation \{[^}]*min-height: 0/,
  );
});

test("page heading actions wrap instead of clipping at narrow widths", () => {
  assert.match(globals, /\.page-heading \{[^}]*flex-wrap: wrap/);
  assert.match(globals, /\.page-actions \{[^}]*flex-wrap: wrap/);
});

test("modal and table scroll contracts remain in place", () => {
  assert.match(globals, /\.modal \{[^}]*max-height: calc\(100dvh - 24px\)[^}]*overflow-y: auto/);
  assert.match(globals, /\.data-table-scroll \{[^}]*overflow-x: auto/);
  // Desktop backdrop blur stays fully off, CSS modules included.
  assert.match(
    globals,
    /html\[data-melyron-desktop\] \*,[\s\S]*?backdrop-filter: none !important/,
  );
});

test("E2E navigation never direct-navigates as a substitute for a link", () => {
  // Batch 06 honesty rule: missing nav element = FAIL. The only
  // location.assign mention allowed is the explanatory comment.
  const code = e2e
    .split("\n")
    .filter((line) => !line.trim().startsWith("//"))
    .join("\n");
  assert.equal(code.includes("location.assign"), false);
  assert.match(e2e, /missing nav element is a failure/);
  assert.match(e2e, /aria-current/);
});

test("E2E display tour covers min/default/large sizes and zoom equivalence", () => {
  assert.match(e2e, /resizeWindow\(900, 600\)/);
  assert.match(e2e, /resizeWindow\(1280, 720\)/);
  assert.match(e2e, /resizeWindow\(1920, 1080, \{ hard: false \}\)/);
  assert.match(e2e, /window\/maximize/);
  assert.match(e2e, /window\/minimize/);
  assert.match(e2e, /DPI equivalence/);
  assert.match(e2e, /\/back/);
  assert.match(e2e, /\/refresh/);
});
