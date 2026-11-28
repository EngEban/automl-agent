import assert from "node:assert/strict";
import test from "node:test";

import { accountErrorMessage, validatePasswordChange } from "../src/features/account/account-form-state.ts";

test("password form requires a valid, confirmed replacement password", () => {
  assert.match(validatePasswordChange("old-pass", "short", "short"), /at least 8/);
  assert.match(validatePasswordChange("old-pass", "new-password", "different-password"), /do not match/);
  assert.match(validatePasswordChange("same-password", "same-password", "same-password"), /different/);
  assert.equal(validatePasswordChange("old-password", "new-password", "new-password"), null);
});

test("account error feedback is clear and does not expose raw backend detail", () => {
  assert.equal(accountErrorMessage({ status: 401, detail: "token=secret" }), "Your sign-in has expired. Sign in again to continue.");
  assert.match(accountErrorMessage({ name: "ApiNetworkError" }), /network error/);
  assert.match(accountErrorMessage({ name: "ApiTimeoutError" }), /timed out/);
  assert.doesNotMatch(accountErrorMessage({ status: 500, detail: "C:\\private\\stacktrace" }), /private|stacktrace/);
});
