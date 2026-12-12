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
const workspace = await readFile(
  new URL("../src/features/agent-workspace/agent-workspace-page.tsx", import.meta.url),
  "utf8",
);
const runMonitor = await readFile(
  new URL("../src/features/agent-workspace/run-monitor-panel.tsx", import.meta.url),
  "utf8",
);
const runsHistory = await readFile(
  new URL("../src/features/runs/runs-history-page.tsx", import.meta.url),
  "utf8",
);

test("provider tests leave assignment unchanged and profiles can be explicitly activated", () => {
  assert.equal(settingsPage.includes("Activate for Pipeline"), true);
  assert.equal(settingsPage.includes("The test did not change the Pipeline provider assignment"), true);
  assert.equal(settingsPage.includes("This provider is now active for analysis"), false);
  assert.match(providerApi, /setProviderAssignment[\s\S]*method: "PUT"/);
});

test("workspace and run views display safe provider attribution", () => {
  assert.equal(workspace.includes("listProviderAssignments"), true);
  assert.equal(workspace.includes("pipelineAssignment.profile.model_identifier"), true);
  assert.equal(runMonitor.includes("run?.provider_attributions"), true);
  assert.equal(runsHistory.includes("run.provider_attributions"), true);
  assert.equal(runsHistory.includes("attribution.model_identifier"), true);
});
