import assert from "node:assert/strict";
import test from "node:test";

import { buildGoogleLoginStartUrl, googleAuthErrorMessage } from "../src/features/auth/google-auth.ts";

test("Google start URL stays on the configured API and carries the requested return path", () => {
  const result = new URL(buildGoogleLoginStartUrl("https://api.example.test/api", "/workspace/runs"));
  assert.equal(result.origin, "https://api.example.test");
  assert.equal(result.pathname, "/api/auth/google/start");
  assert.equal(result.searchParams.get("next"), "/workspace/runs");
});

test("Google initiation respects an API base with or without a trailing slash", () => {
  for (const apiBase of ["http://localhost:8100/api", "http://localhost:8100/api/"]) {
    const result = new URL(buildGoogleLoginStartUrl(apiBase, "/workspace"));
    assert.equal(result.href, "http://localhost:8100/api/auth/google/start?next=%2Fworkspace");
  }
});

test("Google callback errors map to controlled messages without exposing raw provider details", () => {
  assert.match(googleAuthErrorMessage("cancelled"), /cancelled/);
  assert.match(googleAuthErrorMessage("account_conflict"), /automatic linking is disabled/);
  assert.match(googleAuthErrorMessage("provider_unavailable"), /temporarily unavailable/);
  assert.doesNotMatch(googleAuthErrorMessage("client_secret=private-value"), /private-value/);
  assert.doesNotMatch(googleAuthErrorMessage("invalid_response"), /token|secret|private-value/i);
  assert.doesNotMatch(googleAuthErrorMessage("invalid_state"), /state-cookie|verifier/i);
});
