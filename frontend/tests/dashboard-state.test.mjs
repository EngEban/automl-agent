import assert from "node:assert/strict";
import test from "node:test";

import {
  dashboardGreeting,
  dashboardContentState,
  dashboardFailureState,
  dashboardMetricValues,
  dashboardProgress,
  dashboardRunStatus,
  dashboardStatusDistribution,
  dashboardWeeklyActivity,
  isCurrentDashboardRequest,
} from "../src/features/dashboard/dashboard-state.ts";
import {
  ApiCancelledError,
  ApiNetworkError,
  ApiTimeoutError,
  isApiCancelled,
} from "../src/lib/api/errors.ts";

test("dashboard metrics use account aggregates and settle loading and error states", () => {
  const summary = {
    datasets_total: 17,
    runs_total: 9,
    runs_completed: 4,
    runs_failed: 2,
    runs_active: 3,
    models_total: 6,
  };
  assert.deepEqual(dashboardMetricValues(null, "loading"), {
    datasets: "—", runs: "—", completed: "—", failed: "—", active: "—", models: "—",
  });
  assert.deepEqual(dashboardMetricValues(summary, "ready"), {
    datasets: new Intl.NumberFormat().format(17),
    runs: new Intl.NumberFormat().format(9),
    completed: new Intl.NumberFormat().format(4),
    failed: new Intl.NumberFormat().format(2),
    active: new Intl.NumberFormat().format(3),
    models: new Intl.NumberFormat().format(6),
  });
  assert.deepEqual(dashboardMetricValues(summary, "error"), {
    datasets: "Unavailable", runs: "Unavailable", completed: "Unavailable", failed: "Unavailable", active: "Unavailable", models: "Unavailable",
  });
});

test("status distribution preserves unknown statuses and handles empty counts", () => {
  const distribution = dashboardStatusDistribution({ succeeded: 3, running: 1, custom_state: 0, invalid: -1 });
  assert.equal(distribution.total, 4);
  assert.deepEqual(distribution.entries.map(({ percent }) => percent), [75, 25, 0, 0]);
  assert.deepEqual(distribution.entries.map(({ offset }) => offset), [0, 75, 100, 100]);
  assert.equal(distribution.entries[2].label, "custom state");
  assert.equal(distribution.entries[3].count, null);
  assert.deepEqual(dashboardStatusDistribution(null), { total: 0, entries: [] });
  assert.equal(dashboardStatusDistribution({ queued: 0 }).entries[0].percent, 0);
  assert.equal(dashboardRunStatus("awaiting_approval").tone, "awaiting");
  assert.equal(dashboardRunStatus("").label, "Status unavailable");
});

test("progress is bounded and missing values remain unavailable", () => {
  assert.equal(dashboardProgress(null), null);
  assert.equal(dashboardProgress(Number.NaN), null);
  assert.equal(dashboardProgress(-5), 0);
  assert.equal(dashboardProgress(110), 100);
  assert.equal(dashboardProgress(32.5), 32.5);
});

test("dashboard activity and run sections distinguish loading, empty, error, and content", () => {
  assert.equal(dashboardContentState("loading", false), "loading");
  assert.equal(dashboardContentState("error", true), "error");
  assert.equal(dashboardContentState("ready", false), "empty");
  assert.equal(dashboardContentState("ready", true), "ready");
});

test("dashboard cancellation settles without failure copy while network and timeout errors remain visible", () => {
  const formatError = (error) => error instanceof ApiTimeoutError
    ? "The request took too long. Check your connection and try again."
    : error instanceof ApiNetworkError
      ? error.message
      : "Dashboard data could not be loaded. Please try again.";

  assert.deepEqual(
    dashboardFailureState(new ApiCancelledError(), isApiCancelled, formatError),
    { state: "ready", message: "" },
  );
  assert.deepEqual(
    dashboardFailureState(new ApiNetworkError(), isApiCancelled, formatError),
    { state: "error", message: "The service could not be reached. Check your connection and try again." },
  );
  assert.deepEqual(
    dashboardFailureState(new ApiTimeoutError(12_000), isApiCancelled, formatError),
    { state: "error", message: "The request took too long. Check your connection and try again." },
  );
});

test("a stale dashboard response cannot replace a newer request", () => {
  assert.equal(isCurrentDashboardRequest(true, 4, 4), true);
  assert.equal(isCurrentDashboardRequest(true, 3, 4), false);
  assert.equal(isCurrentDashboardRequest(false, 4, 4), false);
});

test("dashboard greeting uses local-hour boundaries", () => {
  assert.equal(dashboardGreeting(4), "Good evening");
  assert.equal(dashboardGreeting(5), "Good morning");
  assert.equal(dashboardGreeting(11), "Good morning");
  assert.equal(dashboardGreeting(12), "Good afternoon");
  assert.equal(dashboardGreeting(17), "Good afternoon");
  assert.equal(dashboardGreeting(18), "Good evening");
  assert.equal(dashboardGreeting(23), "Good evening");
});

test("weekly activity always returns seven aligned weekday buckets and preserves zero days", () => {
  const referenceDate = new Date(2026, 4, 7, 12, 0, 0);
  const buckets = dashboardWeeklyActivity([
    { created_at: "2026-05-01T09:00:00" },
    { created_at: "2026-05-01T10:00:00" },
    { created_at: "2026-05-07T08:00:00" },
    { created_at: "not-a-date" },
  ], referenceDate);

  assert.equal(buckets.length, 7);
  assert.deepEqual(buckets.map(({ value }) => value), [2, 0, 0, 0, 0, 0, 1]);
  assert.ok(buckets.every(({ label, key }) => label.length > 0 && key.length === 10));
});
