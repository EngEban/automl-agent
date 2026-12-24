import assert from "node:assert/strict";
import test from "node:test";

import {
  clearWorkspaceState,
  initialWorkspaceSessionId,
  readWorkspaceState,
  saveWorkspaceState,
  shouldRestoreWorkspaceState,
} from "../src/features/agent-workspace/workspace-state.ts";

class MemoryStorage {
  values = new Map();

  getItem(key) {
    return this.values.get(key) ?? null;
  }

  setItem(key, value) {
    this.values.set(key, String(value));
  }

  removeItem(key) {
    this.values.delete(key);
  }
}

const workspace = {
  sessionId: "session-owned-by-this-tab",
  draft: "unsent analysis question",
  targetColumn: "label",
  taskType: "classification",
  featureSelectionEnabled: false,
  featureSelectionMethod: "mutual_information",
  featureSelectionDirection: "forward",
  featureSelectionTopK: "20",
  featureSelectionMinimum: "1",
  featureSelectionThreshold: "0.95",
  featureSelectionTrees: "50",
  featureSelectionAlpha: "0.05",
  featureSelectionCValue: "",
  featureSelectionMaxIter: "900",
  featureSelectionStep: "0.2",
  modelSelection: [],
  cvFolds: "",
  cvScoring: "",
  tuningEnabled: null,
  tuningTrials: "10",
  preprocessing: {
    numericImputation: "automatic",
    numericFillValue: "0",
    numericMissingIndicator: false,
    categoricalImputation: "automatic",
    categoricalFillValue: "__MISSING__",
    categoricalMissingIndicator: false,
    scaling: "automatic",
    categoricalUnknownHandling: "automatic",
    rareThreshold: "",
    maxCategories: "",
  },
};

test("workspace draft survives a refresh in this tab and is scoped to its owner", () => {
  const storage = new MemoryStorage();

  assert.equal(saveWorkspaceState(storage, "owner-a", workspace), true);
  assert.deepEqual(readWorkspaceState(storage, "owner-a"), workspace);
  assert.equal(readWorkspaceState(storage, "owner-b"), null);
});

test("new workspace clears only the active owner's tab-scoped draft", () => {
  const storage = new MemoryStorage();
  saveWorkspaceState(storage, "owner-a", workspace);
  saveWorkspaceState(storage, "owner-b", { ...workspace, sessionId: "other-session" });

  assert.equal(clearWorkspaceState(storage, "owner-a"), true);
  assert.equal(readWorkspaceState(storage, "owner-a"), null);
  assert.equal(readWorkspaceState(storage, "owner-b")?.sessionId, "other-session");
});

test("malformed or unsupported workspace state is ignored", () => {
  const storage = new MemoryStorage();
  storage.setItem("automl-agent:workspace-state:v1:owner-a", JSON.stringify({
    version: 1,
    state: { ...workspace, taskType: "unsupported" },
  }));

  assert.equal(readWorkspaceState(storage, "owner-a"), null);
});

test("pre-L1 snapshots restore with automatic defaults and bad L1 fields are rejected", () => {
  const storage = new MemoryStorage();
  const legacy = { ...workspace };
  delete legacy.featureSelectionAlpha;
  delete legacy.featureSelectionCValue;
  delete legacy.featureSelectionMaxIter;
  delete legacy.featureSelectionStep;
  delete legacy.featureSelectionDirection;
  storage.setItem("automl-agent:workspace-state:v1:owner-a", JSON.stringify({ version: 1, state: legacy }));
  const restored = readWorkspaceState(storage, "owner-a");
  assert.equal(restored?.featureSelectionAlpha, "");
  assert.equal(restored?.featureSelectionCValue, "");
  assert.equal(restored?.featureSelectionMaxIter, "");
  assert.equal(restored?.featureSelectionStep, "");
  assert.equal(restored?.featureSelectionDirection, "forward");

  storage.setItem("automl-agent:workspace-state:v1:owner-a", JSON.stringify({
    version: 1,
    state: { ...workspace, featureSelectionAlpha: 0.5 },
  }));
  assert.equal(readWorkspaceState(storage, "owner-a"), null);

  storage.setItem("automl-agent:workspace-state:v1:owner-a", JSON.stringify({
    version: 1,
    state: { ...workspace, featureSelectionStep: 0.5 },
  }));
  assert.equal(readWorkspaceState(storage, "owner-a"), null);
});

test("SFS direction survives session storage and malformed directions are rejected", () => {
  const storage = new MemoryStorage();
  const sfs = {
    ...workspace,
    featureSelectionMethod: "sfs",
    featureSelectionDirection: "backward",
  };
  assert.equal(saveWorkspaceState(storage, "owner-a", sfs), true);
  assert.deepEqual(readWorkspaceState(storage, "owner-a"), sfs);

  storage.setItem("automl-agent:workspace-state:v1:owner-a", JSON.stringify({
    version: 1,
    state: { ...sfs, featureSelectionDirection: "sideways" },
  }));
  assert.equal(readWorkspaceState(storage, "owner-a"), null);
});

test("workspace honors an explicit session, restores a saved session, and never auto-selects", () => {
  assert.equal(initialWorkspaceSessionId(null, null, null), "");
  assert.equal(initialWorkspaceSessionId(null, null, "saved-session"), "saved-session");
  assert.equal(
    initialWorkspaceSessionId("linked-session", null, "saved-session"),
    "linked-session",
  );
  assert.equal(initialWorkspaceSessionId(null, "linked-run", "saved-session"), "");

  assert.equal(shouldRestoreWorkspaceState("saved-session", "saved-session", null), true);
  assert.equal(
    shouldRestoreWorkspaceState("saved-session", "linked-session", "linked-session"),
    false,
  );
});
