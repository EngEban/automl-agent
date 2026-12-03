import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const settingsPage = await readFile(
  new URL("../src/features/settings/ai-providers/ai-provider-settings-page.tsx", import.meta.url),
  "utf8",
);
const providerApi = await readFile(
  new URL("../src/features/settings/ai-providers/api.ts", import.meta.url),
  "utf8",
);

test("AI provider settings has no Agent-purpose selector or assignment controls", () => {
  for (const label of [
    "Pipeline Agent",
    "Report Agent",
    "Agent assignments",
    "Assign provider",
    "Assigned provider",
    "Clear assignment",
  ]) {
    assert.equal(settingsPage.includes(label), false, `unexpected role UI label: ${label}`);
  }
  assert.equal(providerApi.includes("assignProvider("), false);
  assert.equal(providerApi.includes("clearProviderAssignment("), false);
});
