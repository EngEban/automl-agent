import assert from "node:assert/strict";
import test from "node:test";

import {
  EXECUTION_PLAN_ENDPOINT,
  approveAIExecutionPlan,
  requestAIExecutionPlan,
} from "../src/features/agent-workspace/execution-planning-workflow.ts";

const configuration = {
  session_id: "session-123",
  target_column: "label",
  task_type: "classification",
  task_type_source: "explicit",
  model_selection: ["DecisionTree"],
  effective_training: {
    model_candidates: ["DecisionTree"],
    cv_folds: 2,
    cv_scoring: "Accuracy",
    tuning_enabled: false,
    tuning_trials: null,
    test_size: 0.2,
    random_state: 42,
  },
  report_mode: "standard",
};
const plan = {
  validated_configuration: configuration,
  approval_token: "signed-approval-token",
  plan_id: "plan-123",
  planning_provider: {
    agent_role: "pipeline_agent",
    provider_id: "provider-123",
    provider_name: "Test Provider",
    profile_id: null,
    profile_name: null,
    model_identifier: "test-model",
    resolved_at: "2026-12-12T00:00:00Z",
  },
};

test("AI planning requests a plan only and does not submit or track a run", async () => {
  assert.equal(EXECUTION_PLAN_ENDPOINT, "/runs/standard/plan");
  const calls = [];
  const response = plan;
  const result = await requestAIExecutionPlan(
    "session-123",
    "Predict the label.",
    async (request) => {
      calls.push(request);
      return response;
    },
  );
  assert.equal(result, response);
  assert.deepEqual(calls, [{ session_id: "session-123", request: "Predict the label." }]);
});

test("explicit approval submits the validated config through Standard AutoML then tracks it", async () => {
  const submissions = [];
  const trackedRuns = [];
  const accepted = { run_id: "run-123", status: "queued", status_url: "/api/runs/run-123" };

  const result = await approveAIExecutionPlan(
    "session-123",
    plan,
    async (request) => {
      submissions.push(request);
      return accepted;
    },
    (runId, sessionId) => trackedRuns.push({ runId, sessionId }),
  );

  assert.equal(result, accepted);
  assert.deepEqual(submissions, [{
    session_id: "session-123",
    execution_configuration: configuration,
    planning_approval_token: "signed-approval-token",
  }]);
  assert.deepEqual(trackedRuns, [{ runId: "run-123", sessionId: "session-123" }]);
});
