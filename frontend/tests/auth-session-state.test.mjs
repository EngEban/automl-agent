import assert from "node:assert/strict";
import test from "node:test";

import {
  AUTH_BROADCAST_CHANNEL,
  AUTH_SESSION_INVALIDATED_MESSAGE,
  broadcastAuthSessionInvalidation,
  clearConfirmedInvalidSession,
  handleConfirmedInvalidSessionStatus,
  isAuthSessionInvalidationMessage,
} from "../src/features/auth/auth-session-state.ts";

function sessionActions() {
  const calls = [];
  return {
    calls,
    actions: {
      clearRefreshState: () => calls.push("clear-refresh"),
      setAccessToken: (value) => calls.push(["access", value]),
      setUser: (value) => calls.push(["user", value]),
      setStatus: (value) => calls.push(["status", value]),
      notifyOtherTabs: () => calls.push("broadcast"),
    },
  };
}

test("a confirmed invalid refresh clears stale local auth state and notifies other tabs", () => {
  const { calls, actions } = sessionActions();
  clearConfirmedInvalidSession(actions);

  assert.deepEqual(calls, [
    "clear-refresh",
    ["access", null],
    ["user", null],
    ["status", "unauthenticated"],
    "broadcast",
  ]);
});

test("an invalid-session notification uses the shared channel and is recognized by another tab", () => {
  const sent = [];
  const result = broadcastAuthSessionInvalidation((name) => {
    assert.equal(name, AUTH_BROADCAST_CHANNEL);
    return {
      postMessage: (message) => sent.push(message),
      close: () => sent.push("closed"),
    };
  });

  assert.equal(result, true);
  assert.deepEqual(sent, [{ type: AUTH_SESSION_INVALIDATED_MESSAGE }, "closed"]);
  assert.equal(isAuthSessionInvalidationMessage(sent[0]), true);
  assert.equal(isAuthSessionInvalidationMessage({ type: "logged-out" }), false);
});

test("logout 401 clears stale local state and notifies other tabs", () => {
  const { calls, actions } = sessionActions();
  const handled = handleConfirmedInvalidSessionStatus(401, () => clearConfirmedInvalidSession(actions));

  assert.equal(handled, true);
  assert.deepEqual(calls, [
    "clear-refresh",
    ["access", null],
    ["user", null],
    ["status", "unauthenticated"],
    "broadcast",
  ]);
});

test("logout 403 preserves authentication state and the pending key", () => {
  const { calls, actions } = sessionActions();
  const handled = handleConfirmedInvalidSessionStatus(403, () => clearConfirmedInvalidSession(actions));

  assert.equal(handled, false);
  assert.deepEqual(calls, []);
});

test("refresh 403 preserves authentication state and the pending key", () => {
  const { calls, actions } = sessionActions();
  const handled = handleConfirmedInvalidSessionStatus(403, () => clearConfirmedInvalidSession(actions));

  assert.equal(handled, false);
  assert.deepEqual(calls, []);
});

test("network failure preserves authentication state and the pending key", () => {
  const { calls, actions } = sessionActions();
  const handled = handleConfirmedInvalidSessionStatus(undefined, () => clearConfirmedInvalidSession(actions));

  assert.equal(handled, false);
  assert.deepEqual(calls, []);
});
