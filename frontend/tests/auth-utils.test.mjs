import assert from "node:assert/strict";
import test from "node:test";

import {
  authLoginHref,
  DEFAULT_AUTH_DESTINATION,
  safeAuthDestination,
} from "../src/features/auth/auth-destination.ts";

test("the authenticated landing destination defaults to Overview", () => {
  assert.equal(DEFAULT_AUTH_DESTINATION, "/workspace");
  assert.equal(safeAuthDestination(null), "/workspace");
  assert.equal(safeAuthDestination("//example.com"), "/workspace");
});

test("login redirects preserve explicit protected destinations and session query parameters", () => {
  assert.equal(
    authLoginHref("/workspace/results", "?session_id=session-123"),
    "/login?next=%2Fworkspace%2Fresults%3Fsession_id%3Dsession-123",
  );
  assert.equal(
    safeAuthDestination("/workspace/reports?session_id=session-123#summary"),
    "/workspace/reports?session_id=session-123#summary",
  );
});
