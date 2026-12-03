import assert from "node:assert/strict";
import test from "node:test";

import {
  isNavigationItemActive,
  navigationGroups,
} from "../src/components/layout/navigation.ts";

test("primary product navigation puts Overview first and preserves the requested section order", () => {
  const firstProductItems = navigationGroups
    .slice(0, 2)
    .flatMap((group) => group.items.map(({ label }) => label));

  assert.deepEqual(firstProductItems, [
    "Overview",
    "Datasets",
    "Agent Workspace",
    "Results & Reports",
    "Models",
  ]);
  assert.equal(navigationGroups[2].label, "Settings");
  assert.deepEqual(navigationGroups[2].items.map(({ label }) => label), [
    "Account & Security",
    "AI Providers",
  ]);
});

test("all existing workspace destinations remain in the shared navigation definition", () => {
  const destinations = navigationGroups.flatMap((group) => group.items.map(({ href }) => href));

  assert.deepEqual(destinations, [
    "/workspace",
    "/workspace/datasets",
    "/workspace/agent",
    "/workspace/results",
    "/workspace/models",
    "/workspace/settings/account",
    "/workspace/settings/ai-providers",
    "/workspace/runs",
    "/workspace/playground",
  ]);
});

test("active navigation state is assigned only to the matching item", () => {
  assert.equal(isNavigationItemActive("Overview", "Overview"), true);
  assert.equal(isNavigationItemActive("Datasets", "Overview"), false);
});
