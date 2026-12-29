import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const {
  PASSWORD_RESET_COMPLETE_PATH,
  PASSWORD_RESET_REQUEST_PATH,
  RESEND_VERIFICATION_PATH,
  validateNewPassword,
} = await import("../src/features/auth/auth-recovery.ts");

test("PUX-01: recovery endpoints match the backend contract", () => {
  assert.equal(PASSWORD_RESET_REQUEST_PATH, "/auth/password-reset/request");
  assert.equal(PASSWORD_RESET_COMPLETE_PATH, "/auth/password-reset/complete");
  assert.equal(RESEND_VERIFICATION_PATH, "/auth/resend-verification");
});

test("PUX-01: new-password validation mirrors backend limits", () => {
  assert.match(validateNewPassword("short", "short"), /8 characters/);
  assert.match(validateNewPassword("long-enough", "different"), /do not match/);
  assert.match(validateNewPassword("x".repeat(73), "x".repeat(73)), /72 bytes/);
  assert.equal(validateNewPassword("long-enough", "long-enough"), null);
});

test("PUX-01: login page wires reset_token and email_changed into the form", () => {
  const page = readFileSync(new URL("../src/app/login/page.tsx", import.meta.url), "utf8");
  assert.match(page, /params\.reset_token/);
  assert.match(page, /params\.email_changed/);
  const form = readFileSync(
    new URL("../src/features/auth/login-form.tsx", import.meta.url),
    "utf8",
  );
  // FE-2: copy lives in the i18n dictionary.
  assert.match(form, /auth\.login\.forgotPassword/);
  assert.match(form, /auth\.login\.resendVerification/);
  assert.match(form, /PASSWORD_RESET_COMPLETE_PATH/);
});
