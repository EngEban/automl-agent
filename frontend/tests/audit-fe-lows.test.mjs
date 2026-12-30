import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const root = new URL("../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, root), "utf8");
const { createPollLoop } = await import("../src/lib/polling.ts");
const flush = () => new Promise((resolve) => setImmediate(resolve));

function fakeVisibility() {
  const listeners = new Set();
  return {
    isVisible: () => true,
    subscribeVisibility: (onChange) => {
      listeners.add(onChange);
      return () => listeners.delete(onChange);
    },
    listenerCount: () => listeners.size,
  };
}

function fakeClock() {
  let nextId = 0;
  const timers = new Map();
  return {
    setTimeoutFn: (callback) => {
      nextId += 1;
      timers.set(nextId, callback);
      return nextId;
    },
    clearTimeoutFn: (handle) => timers.delete(handle),
    fireNext: () => {
      const [id, callback] = timers.entries().next().value;
      timers.delete(id);
      callback();
    },
    pending: () => timers.size,
  };
}

// FE-L1: terminal exit and give-up release the visibility listener,
// not only stop(); restarting must not stack listeners.
test("FE-L1: poll loop releases visibility listener on terminal and give-up", async () => {
  const clock = fakeClock();
  const visibility = fakeVisibility();
  const terminal = createPollLoop({
    intervalMs: 1000,
    run: async () => false,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    isVisible: visibility.isVisible,
    subscribeVisibility: visibility.subscribeVisibility,
  });
  terminal.start();
  assert.equal(visibility.listenerCount(), 1);
  clock.fireNext();
  await flush();
  assert.equal(terminal.running, false);
  assert.equal(visibility.listenerCount(), 0);

  // Restart after terminal: exactly one listener again.
  terminal.start();
  assert.equal(visibility.listenerCount(), 1);
  terminal.stop();
  assert.equal(visibility.listenerCount(), 0);

  const failing = createPollLoop({
    intervalMs: 1000,
    maxConsecutiveErrors: 1,
    run: async () => { throw new Error("down"); },
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    isVisible: visibility.isVisible,
    subscribeVisibility: visibility.subscribeVisibility,
  });
  failing.start();
  clock.fireNext();
  await flush();
  assert.equal(failing.running, false);
  assert.equal(visibility.listenerCount(), 0);
});

// FE-L2: global search drops the previous account's query/hits and
// only renders hits owned by the current account.
test("FE-L2: global search clears on account switch and tags hit owner", () => {
  const source = read("src/features/search/global-search.tsx");
  assert.match(source, /previousOwnerRef/);
  assert.match(source, /setHitsOwnerId\(ownerId\)/);
  assert.match(source, /const visibleHits = hitsOwnerId === ownerId \? hits : \[\]/);
  assert.doesNotMatch(source, /\{hits\.map/);
});

// FE-L3: every radiogroup has the arrow-key model (roving tabindex).
test("FE-L3: all radiogroups use nextRadioIndex with roving tabindex", () => {
  const groups = [
    "src/components/layout/app-shell.tsx",
    "src/features/i18n/locale-provider.tsx",
    "src/features/agent-workspace/analysis-studio-settings.tsx",
  ];
  for (const rel of groups) {
    const source = read(rel);
    assert.match(source, /role="radiogroup"/, rel);
    assert.match(source, /nextRadioIndex\(/, rel);
    assert.match(source, /tabIndex=\{[^}]*\? 0 : -1\}/, rel);
  }
});

// FE-L5: no bare or hard-coded-locale formatters remain in src.
test("FE-L5: formatters use the UI locale, never browser/hard-coded", () => {
  const srcDir = fileURLToPath(new URL("src/", root));
  const offenders = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (/\.(ts|tsx)$/.test(entry.name)) {
        const source = readFileSync(path, "utf8");
        if (/\.toLocale(?:String|DateString|TimeString)\(\s*(?:\)|undefined|"en-US")/.test(source)) {
          offenders.push(path);
        }
      }
    }
  };
  walk(srcDir);
  assert.deepEqual(offenders, []);
});

// FE-L6: every table cell carries a mobile data-label, and the card
// CSS covers all non-matrix table classes.
test("FE-L6: all table cells labeled; card CSS covers table classes", () => {
  const srcDir = fileURLToPath(new URL("src/", root));
  const unlabeled = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (entry.name.endsWith(".tsx")) {
        const source = readFileSync(path, "utf8");
        if (!source.includes("<table")) continue;
        const cells = source.match(/<td(?=[\s>])/g)?.length ?? 0;
        const labeled = source.match(/<td[^>]*data-label/g)?.length ?? 0;
        if (cells !== labeled) unlabeled.push(`${path}: ${labeled}/${cells}`);
      }
    }
  };
  walk(srcDir);
  assert.deepEqual(unlabeled, []);

  const css = read("src/app/globals.css");
  for (const cls of [
    ".results-table", ".data-table", ".playground-batch-table",
    ".playground-comparison-table",
  ]) {
    assert.match(css, new RegExp(`\\${cls} td\\[data-label\\]::before`), cls);
  }
  const imageCss = read("src/features/image/image-panels.module.css");
  assert.match(imageCss, /\.table:not\(\.confusion\) td\[data-label\]::before/);
});

// FE-L4: coarse-pointer touch floor for the remaining sub-40px
// targets, without touching desktop density.
test("FE-L4: coarse-pointer 40px floor for dense controls", () => {
  const css = read("src/app/globals.css");
  const coarse = css.slice(css.indexOf("FE-L4"));
  assert.match(coarse, /@media \(pointer: coarse\)/);
  assert.match(coarse, /\.analysis-studio-fields \.input/);
  assert.match(coarse, /details > summary:not\(\.user-menu-trigger\)/);
  assert.match(coarse, /\.checkbox-field, \.provider-checkbox/);
  assert.match(coarse, /\.switch::after/);
  assert.match(coarse, /min-height: 40px/);
});
