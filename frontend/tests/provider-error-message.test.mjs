import assert from "node:assert/strict";
import test from "node:test";

import { ApiError, ApiNetworkError, ApiTimeoutError } from "../src/lib/api/errors.ts";
import { providerErrorMessage } from "../src/features/settings/ai-providers/provider-error-message.ts";

test("provider conflict errors use a safe actionable message", () => {
  const error = new ApiError("Generic conflict", 409, {
    detail: {
      code: "provider_profile_assigned",
      message: "token=untrusted provider output",
    },
  });

  assert.equal(
    providerErrorMessage(error),
    "Clear the Agent assignments before removing this provider profile.",
  );
  assert.equal(providerErrorMessage(error).includes("untrusted"), false);
});

test("provider timeout and network failures remain visible", () => {
  assert.equal(
    providerErrorMessage(new ApiTimeoutError(15_000)),
    "The request timed out. Check the service connection and try again.",
  );
  assert.equal(
    providerErrorMessage(new ApiNetworkError()),
    "The service could not be reached. Check your connection and try again.",
  );
});

test("unknown provider details remain status-normalized and secret redacted", () => {
  const error = new ApiError("Some request details are invalid.", 422, {
    detail: { code: "unknown_provider_error", message: "credential=raw-secret" },
  });

  assert.equal(providerErrorMessage(error, "raw-secret"), "Some request details are invalid.");
});
