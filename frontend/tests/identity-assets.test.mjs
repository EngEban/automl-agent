import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, root), "utf8");

// Identity illustrations: optimized transparent WebP under
// public/images/identity, replacing the old automl-agent-illustrations
// webp files and the assets/illustrations SVGs.
const ILLUSTRATIONS = [
  "datasets.webp",
  "results-analytics.webp",
  "reports.webp",
  "ai-network.webp",
  "workflow.webp",
  "dataset-empty.webp",
];

test("identity illustrations exist, are WebP, and stay web-sized", () => {
  for (const name of ILLUSTRATIONS) {
    const url = new URL(`public/images/identity/${name}`, root);
    assert.equal(existsSync(url), true, name);
    const bytes = readFileSync(url);
    assert.equal(bytes.subarray(0, 4).toString("ascii"), "RIFF", name);
    assert.equal(bytes.subarray(8, 12).toString("ascii"), "WEBP", name);
    assert.ok(statSync(url).size < 200_000, `${name} too large`);
  }
});

test("identity illustrations are referenced; old assets are gone", () => {
  assert.match(read("src/features/datasets/datasets-page.tsx"), /\/images\/identity\/datasets\.webp/);
  assert.match(read("src/features/results/results-page.tsx"), /\/images\/identity\/results-analytics\.webp/);
  assert.match(read("src/features/reports/reports-page.tsx"), /\/images\/identity\/reports\.webp/);
  assert.match(read("src/components/ui/feedback.tsx"), /\/images\/identity\/dataset-empty\.webp/);
  const preview = read("src/components/shared/design-system-preview.tsx");
  assert.match(preview, /\/images\/identity\/ai-network\.webp/);
  assert.match(preview, /\/images\/identity\/workflow\.webp/);

  for (const rel of [
    "public/images/automl-agent-illustrations/02-datasets.webp",
    "public/images/automl-agent-illustrations/04-results-analytics.webp",
    "public/images/automl-agent-illustrations/05-reports.webp",
    "public/assets/illustrations/ai-network.svg",
    "public/assets/illustrations/workflow.svg",
    "public/assets/illustrations/dataset-empty.svg",
  ]) {
    assert.equal(existsSync(new URL(rel, root)), false, rel);
  }
  for (const rel of [
    "src/features/datasets/datasets-page.tsx",
    "src/features/results/results-page.tsx",
    "src/features/reports/reports-page.tsx",
    "src/components/ui/feedback.tsx",
    "src/components/shared/design-system-preview.tsx",
  ]) {
    assert.doesNotMatch(read(rel), /automl-agent-illustrations|assets\/illustrations/, rel);
  }
});

test("robot loop + poster exist and component is reduced-motion safe", () => {
  const video = new URL("public/images/identity/melyron-robot-idle-loop.mp4", root);
  const poster = new URL("public/images/identity/melyron-robot-poster.webp", root);
  assert.equal(existsSync(video), true);
  assert.ok(statSync(video).size < 700_000, "robot video too large");
  assert.equal(readFileSync(video).subarray(4, 8).toString("ascii"), "ftyp");
  assert.equal(existsSync(poster), true);
  assert.equal(readFileSync(poster).subarray(8, 12).toString("ascii"), "WEBP");

  const component = read("src/components/shared/melyron-robot-video.tsx");
  for (const pattern of [
    /autoPlay/,
    /\bmuted\b/,
    /\bloop\b/,
    /playsInline/,
    /poster=\{POSTER_SRC\}/,
    /matchMedia\("\(prefers-reduced-motion: reduce\)"\)/,
    /addEventListener\("change"/,
  ]) {
    assert.match(component, pattern);
  }
  // Poster is the default render; the video only mounts when motion is OK.
  assert.match(component, /useState\(false\)/);
  assert.match(read("src/features/onboarding/landing-page.tsx"), /MelyronRobotVideo variant="hero"/);
  assert.match(read("src/features/agent-workspace/agent-workspace-page.tsx"), /MelyronRobotVideo variant="workspace"/);
  assert.equal(existsSync(new URL("src/components/shared/melyron-robot.tsx", root)), false);
  assert.equal(existsSync(new URL("src/components/shared/melyron-robot.module.css", root)), false);
});
