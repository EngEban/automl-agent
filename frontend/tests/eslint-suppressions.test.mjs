import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

// Gate 3 (frontend code quality): ESLint must stay clean without hiding
// problems behind suppressions. Every remaining eslint-disable in src is
// an individually justified, rule-specific, next-line exception listed
// here; adding a new one requires a deliberate allowlist entry with its
// justification, and callback-identity exhaustive-deps cases must use
// the latest-callback ref pattern instead of a suppression.

const SRC = fileURLToPath(new URL("../src/", import.meta.url));

// file (relative to src) -> allowed suppressed rules, one entry per use.
const ALLOWED = new Map([
  // Mount/session sync of the initial approval state; adding the read
  // values as deps would re-notify the parent on every local change.
  ["features/agent-workspace/feature-selection-recommendation-panel.tsx",
    ["react-hooks/exhaustive-deps"]],
  // Authenticated blob preview and base64 Grad-CAM overlay; next/image
  // cannot carry the token or optimize data/blob URLs.
  ["features/image/image-panels.tsx",
    ["@next/next/no-img-element", "@next/next/no-img-element"]],
]);

function sourceFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return sourceFiles(path);
    return /\.(ts|tsx)$/.test(entry.name) ? [path] : [];
  });
}

function suppressions() {
  const found = [];
  for (const file of sourceFiles(SRC)) {
    const lines = readFileSync(file, "utf8").split("\n");
    lines.forEach((line, index) => {
      const match = line.match(/eslint-disable(-next-line)?\s*([^\s*}]+)?/);
      if (!match) return;
      found.push({
        file: relative(SRC, file),
        line: index + 1,
        nextLineOnly: match[1] === "-next-line",
        rule: match[2] ?? "",
        // A justification comment must sit directly above the directive
        // (skipping a JSX comment opener line is not needed: the reason
        // is written on the line above in every allowed case).
        justified: /\/\/|\{\/\*/.test(lines[index - 1] ?? "")
          && !/eslint-disable/.test(lines[index - 1] ?? ""),
      });
    });
  }
  return found;
}

test("eslint suppressions are only the justified allowlist", () => {
  const found = suppressions();
  for (const item of found) {
    assert.equal(item.nextLineOnly, true,
      `${item.file}:${item.line} must be eslint-disable-next-line, not a block disable`);
    assert.notEqual(item.rule, "",
      `${item.file}:${item.line} must name the suppressed rule`);
    assert.equal(item.justified, true,
      `${item.file}:${item.line} needs a justification comment directly above`);
  }
  const actual = new Map();
  for (const item of found) {
    actual.set(item.file, [...(actual.get(item.file) ?? []), item.rule].sort());
  }
  const expected = new Map(
    [...ALLOWED].map(([file, rules]) => [file, [...rules].sort()]),
  );
  assert.deepEqual(actual, expected);
});

test("callback-identity effects use latest-callback refs, not suppressions", () => {
  const importJob = readFileSync(
    join(SRC, "features/datasets/import-job-status.tsx"), "utf8");
  assert.match(importJob, /onJobChangeRef\.current\?\.\(next\)/);
  assert.match(importJob, /onJobChangeRef\.current\?\.\(current\)/);
  assert.doesNotMatch(importJob, /eslint-disable/);

  const imagePanels = readFileSync(
    join(SRC, "features/image/image-panels.tsx"), "utf8");
  assert.match(imagePanels, /onSummaryRef\.current\?\.\(summary\)/);
  assert.doesNotMatch(imagePanels, /exhaustive-deps/);
});
