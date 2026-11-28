import assert from "node:assert/strict";
import test from "node:test";

import {
  ApiCancelledError,
  ApiNetworkError,
  ApiTimeoutError,
  isApiCancelled,
} from "../src/lib/api/errors.ts";
import {
  isDatasetDetailLoading,
  messageHistoryFailure,
  selectionAfterCancelledDetailRequest,
} from "../src/lib/api/cancellation-state.ts";

test("agent history cancellation restores ready state without generic failure copy", () => {
  const outcome = messageHistoryFailure(
    new ApiCancelledError(),
    isApiCancelled,
    () => "Retry loading the saved messages before continuing this session.",
  );

  assert.deepEqual(outcome, { state: "ready", message: "" });
});

test("agent history keeps genuine network and timeout feedback", () => {
  const format = (error) => {
    if (error instanceof ApiNetworkError) return error.message;
    if (error instanceof ApiTimeoutError) return "The request took too long. Check your connection and try again.";
    return "Conversation history could not be loaded.";
  };

  const networkOutcome = messageHistoryFailure(new ApiNetworkError(), isApiCancelled, format);
  const timeoutOutcome = messageHistoryFailure(new ApiTimeoutError(12_000), isApiCancelled, format);

  assert.equal(networkOutcome.state, "error");
  assert.equal(networkOutcome.message, "The service could not be reached. Check your connection and try again.");
  assert.equal(timeoutOutcome.state, "error");
  assert.equal(timeoutOutcome.message, "The request took too long. Check your connection and try again.");
});

test("cancelled dataset detail settles its selection and preserves a newer selection", () => {
  const closedSelection = selectionAfterCancelledDetailRequest("session-old", "session-old");
  assert.equal(closedSelection, null);
  assert.equal(isDatasetDetailLoading(closedSelection, null), false);

  const newerSelection = selectionAfterCancelledDetailRequest("session-new", "session-old");
  assert.equal(newerSelection, "session-new");
  assert.equal(isDatasetDetailLoading(newerSelection, null), true);
});
