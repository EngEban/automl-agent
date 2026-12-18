import assert from "node:assert/strict";
import test from "node:test";

import {
  buildRunsHistoryQuery,
  isCurrentRunsHistoryRequest,
  reconcileRunsHistoryPage,
  runHistoryNavigation,
  runHistoryResultLinks,
  runHistoryRowPresentation,
  runsHistoryContentState,
  runsHistoryFailureState,
  shortRunId,
} from "../src/features/runs/runs-history-state.ts";
import {
  ACTIVE_RUN_STATUSES,
  runStatusPresentation,
} from "../src/features/agent-workspace/run-state.ts";
import {
  ApiCancelledError,
  ApiNetworkError,
  ApiTimeoutError,
  isApiCancelled,
} from "../src/lib/api/errors.ts";

test("history request carries backend filters, date range, sort, page, and encoded search", () => {
  const query = new URLSearchParams(buildRunsHistoryQuery({
    page: 3,
    pageSize: 25,
    status: "partially_completed",
    dateFrom: "2026-02-01",
    dateTo: "2026-02-28",
    search: "Climate & crop",
    sortBy: "updated_at",
    sortOrder: "asc",
  }));

  assert.equal(query.get("page"), "3");
  assert.equal(query.get("page_size"), "25");
  assert.equal(query.get("status"), "partially_completed");
  assert.equal(query.get("date_from"), "2026-02-01");
  assert.equal(query.get("date_to"), "2026-02-28");
  assert.equal(query.get("search"), "Climate & crop");
  assert.equal(query.get("sort_by"), "updated_at");
  assert.equal(query.get("sort_order"), "asc");
});

test("history query omits empty filters and page reconciliation stays within server pages", () => {
  const query = new URLSearchParams(buildRunsHistoryQuery({
    page: 1,
    pageSize: 25,
    status: "",
    dateFrom: "",
    dateTo: "",
    search: "  ",
    sortBy: "created_at",
    sortOrder: "desc",
  }));
  assert.equal(query.has("status"), false);
  assert.equal(query.has("date_from"), false);
  assert.equal(query.has("search"), false);
  assert.equal(reconcileRunsHistoryPage(8, 3), 3);
  assert.equal(reconcileRunsHistoryPage(0, 0), 1);
  assert.equal(reconcileRunsHistoryPage(2, 5), 2);
});

test("run history sections distinguish loading, error, empty, and populated records", () => {
  assert.equal(runsHistoryContentState("loading", false), "loading");
  assert.equal(runsHistoryContentState("error", true), "error");
  assert.equal(runsHistoryContentState("ready", false), "empty");
  assert.equal(runsHistoryContentState("ready", true), "ready");
});

test("run status labels cover the persisted lifecycle vocabulary and progress applies only to active statuses", () => {
  const statuses = [
    "queued", "running", "cancelling", "awaiting_input", "awaiting_approval",
    "succeeded", "partially_completed", "failed", "cancelled",
  ];
  assert.ok(statuses.every((status) => runStatusPresentation(status).label.length > 0));
  assert.ok(statuses.slice(0, 5).every((status) => ACTIVE_RUN_STATUSES.has(status)));
  assert.ok(statuses.slice(5).every((status) => !ACTIVE_RUN_STATUSES.has(status)));
  assert.equal(runStatusPresentation("partially_completed").label, "Partial success");
});

test("history row presentation uses persisted dataset metadata and only shows active progress", () => {
  const run = {
    id: "b1234567-1234-1234-1234-123456789abc",
    session_id: "a1234567-1234-1234-1234-123456789abc",
    dataset_name: "Climate records",
    status: "running",
    progress_percent: 37,
    task_type: "regression",
    target_column: "temperature",
    created_at: "2026-02-10T12:00:00Z",
    updated_at: "2026-02-10T12:05:00Z",
  };
  assert.deepEqual(runHistoryRowPresentation(run, runStatusPresentation, ACTIVE_RUN_STATUSES), {
    runIdLabel: "b1234567",
    statusLabel: "Running",
    statusTone: "blue",
    progress: 37,
    taskType: "regression",
    targetColumn: "temperature",
    currentStep: null,
    errorSummary: null,
    canRerun: false,
  });
  assert.equal(runHistoryRowPresentation({ ...run, status: "succeeded" }, runStatusPresentation, ACTIVE_RUN_STATUSES).progress, null);
  assert.equal(runHistoryRowPresentation({ ...run, task_type: null, target_column: null }, runStatusPresentation, ACTIVE_RUN_STATUSES).taskType, null);
});

test("history exposes only backend-eligible reruns and same-origin result links", () => {
  const run = {
    id: "b1234567-1234-1234-1234-123456789abc",
    session_id: "a1234567-1234-1234-1234-123456789abc",
    dataset_name: "Climate records",
    status: "failed",
    progress_percent: 0,
    task_type: null,
    target_column: null,
    created_at: "2026-02-10T12:00:00Z",
    updated_at: "2026-02-10T12:05:00Z",
    current_step: "working",
    error_summary: "The provider could not complete the request.",
    can_rerun: true,
    user_response: {
      outcome: "partial",
      summary: "Some work completed.",
      achievements: [],
      limitations: [],
      next_action: null,
      results: [
        { label: "View results", href: "/workspace/results?run_id=run-1" },
        { label: "Unsafe", href: "https://example.test" },
        { label: "Protocol-relative", href: "//example.test/path" },
      ],
    },
  };
  const row = runHistoryRowPresentation(run, runStatusPresentation, ACTIVE_RUN_STATUSES);
  assert.equal(row.currentStep, "working");
  assert.equal(row.errorSummary, "The provider could not complete the request.");
  assert.equal(row.canRerun, true);
  assert.deepEqual(runHistoryResultLinks(run), [
    { label: "View results", href: "/workspace/results?run_id=run-1" },
  ]);
});

test("stale history requests are ignored and cancellations do not become generic errors", () => {
  assert.equal(isCurrentRunsHistoryRequest(true, 9, 9), true);
  assert.equal(isCurrentRunsHistoryRequest(true, 8, 9), false);
  assert.equal(isCurrentRunsHistoryRequest(false, 9, 9), false);

  const formatError = (error) => error instanceof ApiTimeoutError
    ? "The request took too long. Check your connection and try again."
    : error instanceof ApiNetworkError
      ? error.message
      : "Run history could not be loaded. Please try again.";
  assert.deepEqual(
    runsHistoryFailureState(new ApiCancelledError(), isApiCancelled, formatError),
    { state: "ready", message: "" },
  );
  assert.equal(runsHistoryFailureState(new ApiNetworkError(), isApiCancelled, formatError).state, "error");
  assert.equal(runsHistoryFailureState(new ApiTimeoutError(12_000), isApiCancelled, formatError).state, "error");
});

test("history links navigate with the real run and session identifiers", () => {
  const id = "b1234567-1234-1234-1234-123456789abc";
  const sessionId = "a1234567-1234-1234-1234-123456789abc";
  assert.equal(shortRunId(id), "b1234567");
  assert.deepEqual(runHistoryNavigation({ id, session_id: sessionId }), {
    resultsHref: `/workspace/results?session_id=${sessionId}&run_id=${id}`,
    monitorHref: `/workspace/agent?session_id=${sessionId}&run_id=${id}`,
  });
});

test("targetless run history provides a clustering results link without changing supervised links", () => {
  const clusteringLinks = runHistoryResultLinks({
    id: "run-123",
    session_id: "session-456",
    operation_kind: "targetless",
    user_response: { results: [] },
  });
  assert.deepEqual(clusteringLinks, [{
    label: "Clustering results",
    href: "/workspace/results?session_id=session-456&run_id=run-123",
  }]);

  const supervisedLinks = runHistoryResultLinks({
    id: "run-789",
    session_id: "session-456",
    operation_kind: "standard_automl",
    user_response: { results: [{ label: "Analysis results", href: "/workspace/results?session_id=session-456&run_id=run-789" }] },
  });
  assert.equal(supervisedLinks.length, 1);
  assert.equal(supervisedLinks[0].label, "Analysis results");
});

test("anomaly run history labels target type and result link explicitly", () => {
  const anomalyRun = {
    id: "run-anomaly",
    session_id: "session-456",
    operation_kind: "targetless",
    task_type: "anomaly_detection",
    user_response: { results: [] },
  };
  assert.deepEqual(runHistoryResultLinks(anomalyRun), [{
    label: "Anomaly detection results",
    href: "/workspace/results?session_id=session-456&run_id=run-anomaly",
  }]);
});
