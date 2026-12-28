import assert from "node:assert/strict";
import test from "node:test";

import {
  isNavigationItemActive,
  navigationGroups,
} from "../src/components/layout/navigation.ts";

test("PUX-12: navigation follows the journey with Settings last", () => {
  assert.deepEqual(navigationGroups[0].items.map(({ label }) => label), [
    "Overview",
    "Datasets",
    "Agent Workspace",
    "Results & reports",
    "Models",
    "Playground",
    "Runs",
  ]);
  assert.equal(navigationGroups[1].label, "Settings");
  assert.deepEqual(navigationGroups[1].items.map(({ label }) => label), [
    "Account & Security",
    "AI Providers",
  ]);
  assert.equal(navigationGroups.some((group) => group.label === "More"), false);
});

test("all existing workspace destinations remain in the shared navigation definition", () => {
  const destinations = navigationGroups.flatMap((group) => group.items.map(({ href }) => href));

  assert.deepEqual(destinations, [
    "/workspace",
    "/workspace/datasets",
    "/workspace/agent",
    "/workspace/results",
    "/workspace/models",
    "/workspace/playground",
    "/workspace/runs",
    "/workspace/settings/account",
    "/workspace/settings/ai-providers",
  ]);
});

test("active navigation state is assigned only to the matching item", () => {
  assert.equal(isNavigationItemActive("Overview", "Overview"), true);
  assert.equal(isNavigationItemActive("Datasets", "Overview"), false);
});
