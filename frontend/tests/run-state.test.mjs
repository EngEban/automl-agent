import assert from "node:assert/strict";
import test from "node:test";

import {
  ACTIVE_RUN_STATUSES,
  TERMINAL_RUN_STATUSES,
  applyRunEventToSnapshot,
  isTerminalRunStatus,
  mergeRunEvents,
  observedRunStages,
  runStatusPresentation,
  shouldAcceptRunSnapshot,
  statusFromRunEvent,
} from "../src/features/agent-workspace/run-state.ts";

const runId = "run-1";

function event(sequence, eventType, overrides = {}) {
  return {
    id: `event-${sequence}`,
    run_id: runId,
    sequence,
    event_type: eventType,
    step: "processing",
    progress_percent: sequence * 10,
    message: `Event ${sequence}`,
    payload: {},
    created_at: `2026-01-01T00:00:0${sequence}Z`,
    ...overrides,
  };
}

function snapshot(status, eventSequence) {
  return {
    id: runId,
    session_id: "session-1",
    status,
    current_step: "processing",
    progress_percent: eventSequence * 10,
    message: `Event ${eventSequence}`,
    error_message: null,
    error_code: null,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    started_at: null,
    finished_at: null,
    event_sequence: eventSequence,
  };
}

test("all lifecycle states have distinct status presentation and active semantics", () => {
  const states = [
    "queued", "running", "cancelling", "awaiting_input", "awaiting_approval",
    "succeeded", "partially_completed", "failed", "cancelled",
  ];
  const presentations = states.map((status) => runStatusPresentation(status));
  assert.ok(presentations.every((item) => item.label.length > 0));
  assert.equal(new Set(presentations.map((item) => item.label)).size, states.length);
  for (const status of ["queued", "running", "cancelling", "awaiting_input", "awaiting_approval"]) {
    assert.equal(ACTIVE_RUN_STATUSES.has(status), true);
    assert.equal(isTerminalRunStatus(status), false);
  }
  for (const status of ["succeeded", "partially_completed", "failed", "cancelled"]) {
    assert.equal(TERMINAL_RUN_STATUSES.has(status), true);
    assert.equal(isTerminalRunStatus(status), true);
  }
  assert.equal(runStatusPresentation("failed").tone, "error");
  assert.equal(runStatusPresentation("cancelled").tone, "neutral");
  assert.equal(statusFromRunEvent("run.failed"), "failed");
  assert.equal(statusFromRunEvent("run.cancelled"), "cancelled");
});

test("event history merges duplicates and out-of-order delivery by sequence", () => {
  const first = event(1, "run.started");
  const second = event(2, "step.progress");
  const third = event(3, "run.succeeded");
  const conflictingSequence = event(2, "run.failed", { id: "event-conflict" });

  const merged = mergeRunEvents(
    [first, third],
    [third, second, first, event(4, "run.failed", { run_id: "another-run" }), conflictingSequence],
    runId,
  );

  assert.deepEqual(merged.map((item) => item.sequence), [1, 2, 3]);
  assert.deepEqual(merged.map((item) => item.id), [first.id, second.id, third.id]);
});

test("stale snapshots and older SSE events cannot regress a newer run state", () => {
  const current = snapshot("succeeded", 8);
  const stale = snapshot("running", 7);
  const staleEvent = event(7, "run.started");
  const newerEvent = event(9, "run.partially_completed");

  assert.equal(shouldAcceptRunSnapshot(current, stale, 8), false);
  assert.equal(shouldAcceptRunSnapshot(current, snapshot("failed", 9), 8), true);
  assert.equal(applyRunEventToSnapshot(current, staleEvent), current);
  const updated = applyRunEventToSnapshot(current, newerEvent);
  assert.equal(updated.status, "partially_completed");
  assert.equal(updated.event_sequence, 9);
  assert.equal(updated.progress_percent, 90);
});

test("observed stages use only event steps and preserve pending, active, and terminal states", () => {
  const currentRun = snapshot("running", 4);
  currentRun.current_step = "training";
  const stages = observedRunStages(currentRun, [
    event(1, "run.started", { step: "prepare" }),
    event(2, "step.completed", { step: "prepare", progress_percent: 35 }),
    event(3, "step.started", { step: "training", progress_percent: 40 }),
    event(4, "step.queued", { step: "queued-later", progress_percent: 0 }),
  ]);

  assert.deepEqual(stages.map((stage) => [stage.key, stage.state]), [
    ["prepare", "completed"],
    ["training", "active"],
    ["queued-later", "pending"],
  ]);
});
