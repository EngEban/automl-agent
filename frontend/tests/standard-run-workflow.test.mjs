import assert from "node:assert/strict";
import test from "node:test";

import {
  STANDARD_RUN_ENDPOINT,
  standardRunErrorMessage,
  submitStandardAutoML,
} from "../src/features/agent-workspace/standard-run-workflow.ts";

test("Standard AutoML submits the selected session and options, then tracks the accepted run", async () => {
  assert.equal(STANDARD_RUN_ENDPOINT, "/runs/standard");
  const requests = [];
  const trackedRuns = [];
  const accepted = { run_id: "run-123", status: "queued", status_url: "/api/runs/run-123" };
  const options = {
    target_column: "label",
    task_type: "classification",
    model_selection: ["DecisionTree"],
    cv_folds: 2,
    tuning_enabled: false,
  };

  const result = await submitStandardAutoML(
    "session-123",
    options,
    async (request) => {
      requests.push(request);
      return accepted;
    },
    (runId, sessionId) => trackedRuns.push({ runId, sessionId }),
  );

  assert.equal(result, accepted);
  assert.deepEqual(requests, [{ session_id: "session-123", options }]);
  assert.deepEqual(trackedRuns, [{ runId: "run-123", sessionId: "session-123" }]);
});

test("Standard AutoML surfaces target and schema validation details", () => {
  assert.equal(
    standardRunErrorMessage("Choose a target column before training."),
    "Choose a target column before training.",
  );
  assert.equal(
    standardRunErrorMessage([{ msg: "Input should be greater than or equal to 2" }]),
    "Review the execution settings: Input should be greater than or equal to 2",
  );
});
