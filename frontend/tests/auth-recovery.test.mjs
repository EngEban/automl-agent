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

test("PUX-01/FE-M2: reset token is client-only, email_changed still wired", () => {
  const page = readFileSync(new URL("../src/app/login/page.tsx", import.meta.url), "utf8");
  const client = readFileSync(
    new URL("../src/app/login/login-route-client.tsx", import.meta.url),
    "utf8",
  );
  // FE-M2: neither the Server Component nor the route client may
  // read/pass reset_token; LoginForm owns it client-side.
  assert.doesNotMatch(page, /reset_token/);
  assert.doesNotMatch(client, /get\("reset_token"\)/);
  assert.match(client, /get\("email_changed"\)/);
  const form = readFileSync(
    new URL("../src/features/auth/login-form.tsx", import.meta.url),
    "utf8",
  );
  // FE-2: copy lives in the i18n dictionary.
  assert.match(form, /auth\.login\.forgotPassword/);
  assert.match(form, /auth\.login\.resendVerification/);
  assert.match(form, /PASSWORD_RESET_COMPLETE_PATH/);
});
