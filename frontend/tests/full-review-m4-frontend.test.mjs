import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const srcDir = fileURLToPath(new URL("../src/", import.meta.url));
const rootDir = fileURLToPath(new URL("../", import.meta.url));
const read = (path) => readFileSync(join(rootDir, path), "utf8");

const { createPollLoop } = await import("../src/lib/polling.ts");
const { nextRadioIndex } = await import("../src/components/ui/radio-group.ts");

// --- FE-9: polling pauses in hidden tabs, refreshes on return ---

function fakeClock() {
  let nextId = 1;
  const timers = new Map();
  return {
    setTimeoutFn: (callback, ms) => {
      const id = nextId++;
      timers.set(id, { callback, ms });
      return id;
    },
    clearTimeoutFn: (id) => timers.delete(id),
    pending: () => timers.size,
    fireNext: () => {
      const [id, timer] = timers.entries().next().value;
      timers.delete(id);
      timer.callback();
    },
  };
}

function fakeVisibility(initial = true) {
  let visible = initial;
  const listeners = new Set();
  return {
    isVisible: () => visible,
    subscribeVisibility: (onChange) => {
      listeners.add(onChange);
      return () => listeners.delete(onChange);
    },
    set(next) {
      visible = next;
      for (const listener of listeners) listener(next);
    },
    listenerCount: () => listeners.size,
  };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

test("FE-9: poll loop does not run while hidden and refreshes on return", async () => {
  const clock = fakeClock();
  const visibility = fakeVisibility(true);
  let runs = 0;
  const loop = createPollLoop({
    intervalMs: 1000,
    run: async () => { runs += 1; return true; },
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    isVisible: visibility.isVisible,
    subscribeVisibility: visibility.subscribeVisibility,
  });
  loop.start();
  assert.equal(clock.pending(), 1);
  clock.fireNext();
  await flush();
  assert.equal(runs, 1);
  assert.equal(clock.pending(), 1);

  // Hide: pending timer is dropped, nothing fires.
  visibility.set(false);
  assert.equal(clock.pending(), 0);
  await flush();
  assert.equal(runs, 1);

  // Return: immediate refresh, then normal scheduling resumes.
  visibility.set(true);
  await flush();
  assert.equal(runs, 2);
  assert.equal(clock.pending(), 1);

  loop.stop();
  assert.equal(clock.pending(), 0);
  assert.equal(visibility.listenerCount(), 0);
});

test("FE-9: loop started in a hidden tab waits, then runs on first show", async () => {
  const clock = fakeClock();
  const visibility = fakeVisibility(false);
  let runs = 0;
  const loop = createPollLoop({
    intervalMs: 1000,
    run: async () => { runs += 1; return true; },
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    isVisible: visibility.isVisible,
    subscribeVisibility: visibility.subscribeVisibility,
  });
  loop.start();
  assert.equal(clock.pending(), 0);
  await flush();
  assert.equal(runs, 0);
  visibility.set(true);
  await flush();
  assert.equal(runs, 1);
  loop.stop();
});

test("FE-9: attempt settling while hidden defers the next run", async () => {
  const clock = fakeClock();
  const visibility = fakeVisibility(true);
  let runs = 0;
  let release;
  const loop = createPollLoop({
    intervalMs: 1000,
    run: () => { runs += 1; return new Promise((resolve) => { release = () => resolve(true); }); },
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    isVisible: visibility.isVisible,
    subscribeVisibility: visibility.subscribeVisibility,
  });
  loop.start();
  clock.fireNext();
  assert.equal(runs, 1);
  visibility.set(false);
  release();
  await flush();
  // Settled while hidden: no timer, no further runs until visible.
  assert.equal(clock.pending(), 0);
  visibility.set(true);
  await flush();
  assert.equal(runs, 2);
  loop.stop();
});

// --- FE-13: radio/tablist keyboard model ---

test("FE-13: nextRadioIndex wraps, jumps, and inverts horizontal arrows in RTL", () => {
  assert.equal(nextRadioIndex("ArrowRight", 0, 3, "ltr"), 1);
  assert.equal(nextRadioIndex("ArrowRight", 2, 3, "ltr"), 0);
  assert.equal(nextRadioIndex("ArrowLeft", 0, 3, "ltr"), 2);
  assert.equal(nextRadioIndex("ArrowRight", 0, 3, "rtl"), 2);
  assert.equal(nextRadioIndex("ArrowLeft", 0, 3, "rtl"), 1);
  assert.equal(nextRadioIndex("ArrowDown", 0, 3, "rtl"), 1);
  assert.equal(nextRadioIndex("ArrowUp", 0, 3, "rtl"), 2);
  assert.equal(nextRadioIndex("Home", 2, 3), 0);
  assert.equal(nextRadioIndex("End", 0, 3), 2);
  assert.equal(nextRadioIndex("Tab", 0, 3), -1);
  assert.equal(nextRadioIndex("ArrowRight", 0, 0), -1);
});

// --- Source gates ---

test("FE-7/FE-M2: reset token captured client-side and stripped on mount", () => {
  const form = read("src/features/auth/login-form.tsx");
  // FE-M2 supersedes FE-7: no server prop (RSC payload), fragment/query
  // read in the browser, stripped via replaceState preserving `next`.
  assert.match(form, /extractResetTokenFromUrl\(\s*window\.location\.search/);
  assert.match(form, /history\.replaceState/);
  assert.doesNotMatch(form, /token: resetToken/);
  assert.doesNotMatch(form, /router\.replace\("\/login"\)/);
});

test("FE-8: global search aborts superseded requests and surfaces partial failure", () => {
  const search = read("src/features/search/global-search.tsx");
  // Controller lives in effect scope and cleanup aborts it.
  assert.match(search, /const controller = new AbortController\(\);\n    const timer/);
  assert.match(search, /return \(\) => \{\n      window\.clearTimeout\(timer\);\n      controller\.abort\(\);/);
  assert.match(search, /"partial"/);
  assert.match(search, /isContentEditable/);
  assert.match(search, /⌘ K/);
});

test("FE-10: card tables carry data-labels and the CSS renders them", () => {
  const counts = {
    "src/features/dashboard/dashboard-sections.tsx": 7,
    "src/features/datasets/datasets-page.tsx": 6,
    "src/features/models/model-registry-page.tsx": 11,
    "src/features/runs/runs-history-page.tsx": 10,
  };
  for (const [path, expected] of Object.entries(counts)) {
    const found = read(path).match(/data-label=/g)?.length ?? 0;
    assert.equal(found, expected, `${path}: ${found} data-labels`);
  }
  assert.match(read("src/app/globals.css"), /td\[data-label\]::before/);
  assert.match(read("src/app/globals.css"), /content: attr\(data-label\)/);
});

test("FE-11: exactly one skip link, localized, route-aware", () => {
  const files = [
    "src/app/layout.tsx",
    "src/components/layout/app-shell.tsx",
    "src/features/i18n/locale-provider.tsx",
  ];
  const total = files.reduce(
    (sum, path) => sum + (read(path).match(/className="skip-link"/g)?.length ?? 0),
    0,
  );
  assert.equal(total, 1);
  const provider = read("src/features/i18n/locale-provider.tsx");
  assert.match(provider, /#workspace-content/);
  assert.match(provider, /t\("shell\.skip"\)/);
});

test("FE-11: workspace and public routes export per-route titles", () => {
  const routes = [
    "src/app/privacy/page.tsx",
    "src/app/terms/page.tsx",
    "src/app/support/page.tsx",
    "src/app/design-preview/page.tsx",
    "src/app/workspace/page.tsx",
    "src/app/workspace/datasets/page.tsx",
    "src/app/workspace/agent/page.tsx",
    "src/app/workspace/models/page.tsx",
    "src/app/workspace/models/[modelVersionId]/page.tsx",
    "src/app/workspace/runs/page.tsx",
    "src/app/workspace/results/page.tsx",
    "src/app/workspace/playground/page.tsx",
    "src/app/workspace/settings/account/page.tsx",
    "src/app/workspace/settings/ai-providers/page.tsx",
  ];
  for (const path of routes) {
    assert.match(read(path), /export const metadata: Metadata = \{\s*title: "/, path);
    assert.doesNotMatch(read(path), /"use client"/, path);
  }
  assert.ok(existsSync(join(srcDir, "app/manifest.ts")));
  assert.ok(existsSync(join(srcDir, "app/robots.ts")));
  assert.match(read("src/app/layout.tsx"), /openGraph:/);
});

test("FE-12: register validates atomically, focuses first invalid, names invite field", () => {
  const form = read("src/features/auth/register-form.tsx");
  assert.match(form, /nextErrors\.terms =/);
  assert.match(form, /nextErrors\.invite =/);
  assert.match(form, /focusFirstInvalidField\(form\)/);
  assert.match(form, /name="invite-code"/);
  assert.match(form, /autoComplete="off"/);
  // No early return between computing field errors and setting them.
  assert.doesNotMatch(form, /setRequestError\(t\("auth\.register\.(acceptTerms|inviteRequired)Error"\)\)/);
});

test("FE-13: radio groups use roving tabindex; tabs are RTL-aware", () => {
  assert.match(read("src/features/i18n/locale-provider.tsx"), /tabIndex=\{locale === value \? 0 : -1\}/);
  assert.match(read("src/components/layout/app-shell.tsx"), /tabIndex=\{preference === value \? 0 : -1\}/);
  assert.match(read("src/components/ui/tabs.tsx"), /document\.documentElement\.dir === "rtl"/);
});

test("FE-14: details menus dismiss on Escape/outside and name their owner", () => {
  assert.match(read("src/components/layout/app-shell.tsx"), /useDismissibleDetails\(menuRef\)/);
  assert.match(read("src/components/layout/app-shell.tsx"), /shell\.openMenu"\)\} \(\$?\{accountLabel\}\)/);
  assert.match(read("src/features/datasets/datasets-page.tsx"), /useDismissibleDetailsByClass\("datasets-row-more"\)/);
  assert.match(read("src/features/datasets/datasets-page.tsx"), /aria-label=\{`More actions for \$\{session\.name\}`\}/);
});

test("FE-15: contextual button minimums are at least 40px", () => {
  const offenders = [];
  const check = (path, text) => {
    for (const line of text.split("\n")) {
      if (/auth-preview|\.preview |\.badge|metric-detail/.test(line)) continue;
      if (!/\.button|theme-option|lifecycle-switch button|import-tabs button|row-more summary|inline-retry|dataset-open-workspace|results-return-link|chartOption|optionsHeading button|agent-suggestions button|account-settings-nav a/.test(line)) continue;
      const match = line.match(/min-height: (\d+)px/);
      if (match && Number(match[1]) < 40) offenders.push(`${path}: ${line.trim()}`);
    }
  };
  check("src/app/globals.css", read("src/app/globals.css"));
  const walk = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    return entry.isDirectory() ? walk(path) : entry.name.endsWith(".module.css") ? [path] : [];
  });
  for (const path of walk(srcDir)) check(path, readFileSync(path, "utf8"));
  assert.deepEqual(offenders, []);
  // Label token bumped; collapsed toggle and switch hit area raised.
  assert.match(read("src/app/globals.css"), /--font-size-label: 12px/);
  assert.match(read("src/app/globals.css"), /\.is-collapsed \.sidebar-collapse \{[^}]*width: 40px; height: 40px/);
  assert.match(read("src/app/globals.css"), /\.switch::after \{ position: absolute; inset: -8px 0;/);
});

test("FE-16: heavy panels are dynamic; animated robot replaces stock illustrations; no C2PA metadata", () => {
  assert.match(read("src/features/datasets/datasets-page.tsx"), /dynamic\(\s*\n?\s*\(\) => import\("@\/features\/image\/image-panels"\)/);
  assert.match(read("src/features/models/model-playground-page.tsx"), /model-comparison-panel/);
  assert.doesNotMatch(read("src/features/models/model-playground-page.tsx"), /import \{ ModelComparisonPanel \}/);
  assert.doesNotMatch(read("src/features/models/model-registry-page.tsx"), /image-panels/);
  // Generic blue/purple stock illustrations and the inline SVG robot
  // replaced by the Carbon & Citrus identity robot loop + poster.
  for (const name of ["01-hero-ai-agent", "03-ai-workspace"]) {
    assert.ok(!existsSync(join(rootDir, `public/images/automl-agent-illustrations/${name}.webp`)), name);
    assert.ok(!existsSync(join(rootDir, `public/images/automl-agent-illustrations/${name}.png`)), name);
  }
  assert.ok(!existsSync(join(rootDir, "public/images/automl-agent-illustrations/06-authentication.png")));
  assert.match(read("src/features/onboarding/landing-page.tsx"), /MelyronRobotVideo variant="hero"/);
  assert.match(read("src/features/agent-workspace/agent-workspace-page.tsx"), /MelyronRobotVideo variant="workspace"/);
  assert.ok(!existsSync(join(srcDir, "components/shared/melyron-robot.tsx")));
  const robotCss = read("src/components/shared/melyron-robot-video.module.css");
  const robotTsx = read("src/components/shared/melyron-robot-video.tsx");
  assert.match(robotTsx, /melyron-robot-idle-loop\.mp4/);
  assert.match(robotTsx, /melyron-robot-poster\.webp/);
  assert.match(robotTsx, /autoPlay/);
  assert.match(robotTsx, /playsInline/);
  assert.match(robotTsx, /prefers-reduced-motion: reduce/);
  assert.match(robotCss, /prefers-reduced-motion/);
  assert.deepEqual(robotCss.match(/#[0-9a-fA-F]{3,8}\b/g) ?? [], []);
  assert.ok(existsSync(join(rootDir, "public/images/og-melyron.svg")));
  for (const path of ["public/assets/brand/brand-mark.svg", "src/app/icon.svg"]) {
    assert.doesNotMatch(read(path), /c2pa/i, path);
  }
});

test("FE-17: dead CSS removed and no raw hex outside token blocks", () => {
  assert.ok(!existsSync(join(srcDir, "app/dashboard-visuals.css")));
  const globals = read("src/app/globals.css");
  const tail = globals.slice(globals.indexOf("* { box-sizing: border-box; }"));
  assert.deepEqual(tail.match(/#[0-9a-fA-F]{3,8}\b/g) ?? [], []);
  const dup = ".data-table tbody tr:last-child th, .data-table tbody tr:last-child td { border-bottom: 0; }";
  assert.equal(globals.split(dup).length - 1, 1);
  // Cluster legend: colored dot, text in the inherited text token.
  const legend = read("src/features/results/visualization/dimensionality-reduction-visualization-panel.tsx");
  assert.match(legend, /aria-hidden="true" style=\{\{ color: clusterColor\(id\) \}\}>●/);
});

test("FE-18: CSP drops unused Google origins", () => {
  const config = read("next.config.mjs");
  assert.doesNotMatch(config, /fonts\.googleapis\.com|fonts\.gstatic\.com|googleusercontent\.com/);
});

test("FE-1 remainder: no physical direction properties in module CSS", () => {
  const walk = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    return entry.isDirectory() ? walk(path) : entry.name.endsWith(".module.css") ? [path] : [];
  });
  const offenders = [];
  for (const path of walk(srcDir)) {
    const text = readFileSync(path, "utf8");
    for (const match of text.matchAll(/(margin|padding|border)-(left|right)\s*:|text-align:\s*(left|right)\b/g)) {
      offenders.push(`${path}: ${match[0]}`);
    }
  }
  assert.deepEqual(offenders, []);
});
