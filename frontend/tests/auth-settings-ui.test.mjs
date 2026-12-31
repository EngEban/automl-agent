import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = (path) => readFile(new URL(path, import.meta.url), "utf8");

const [loginForm, registerForm, authLayout, authStyles, accountPage, providerPage, providerStyles] = await Promise.all([
  source("../src/features/auth/login-form.tsx"),
  source("../src/features/auth/register-form.tsx"),
  source("../src/features/auth/auth-layout.tsx"),
  source("../src/features/auth/auth-layout.module.css"),
  source("../src/features/account/account-settings-page.tsx"),
  source("../src/features/settings/ai-providers/ai-provider-settings-page.tsx"),
  source("../src/features/settings/ai-providers/ai-provider-settings-page.module.css"),
]);

test("login retains the existing email, Google redirect, session restore, and return-destination flows", () => {
  assert.match(loginForm, /await login\(\{ email: normalizedEmail, password \}\)/);
  assert.match(loginForm, /buildGoogleLoginStartUrl\(getApiBaseUrl\(\), destination\)/);
  assert.match(loginForm, /verifySession\(\)/);
  assert.match(loginForm, /register\?next=\$\{encodeURIComponent\(destination\)\}/);
});

test("PUX-08: registration keeps email/password rules and adds Beta consent", () => {
  assert.match(registerForm, /validatePassword\(password\)/);
  assert.match(registerForm, /confirmation !== password/);
  assert.match(registerForm, /terms_accepted: termsAccepted/);
  assert.match(registerForm, /auth\.register\.termsLink/); // FE-2: copy lives in the i18n dictionary
  assert.match(registerForm, /login\?registered=1&next=/);
  assert.doesNotMatch(registerForm, /label="(?:Full )?Name"/i);
});

test("authentication layout uses the existing brand and Carbon & Citrus tokens with reduced-motion support", () => {
  assert.match(authLayout, /<BrandMark\s*\/>/);
  assert.match(authLayout, /melyron-auth-curve/);
  assert.match(authStyles, /var\(--brand-lemon\)/);
  assert.match(authStyles, /var\(--brand-orange\)/);
  assert.match(authStyles, /var\(--canvas\)/);
  assert.match(authStyles, /prefers-reduced-motion:\s*reduce/);
  assert.doesNotMatch(authLayout, /automl-agent-illustrations/);
});

test("account settings exposes loading and retry feedback while retaining the current account operations", () => {
  for (const operation of ["updateAccountProfile", "changeAccountPassword", "listAccountSessions", "downloadAccountExport", "deactivateAccount"]) {
    assert.match(accountPage, new RegExp(operation));
  }
  assert.match(accountPage, /Loading account profile/);
  assert.match(accountPage, /Retry loading account settings/);
});

test("provider connection feedback follows the returned result and saved credentials remain masked", () => {
  assert.match(providerPage, /testResult\.status === "connected" \? styles\.testSuccess : styles\.testFailure/);
  assert.match(providerStyles, /\.testSuccess/);
  assert.match(providerStyles, /\.testFailure/);
  assert.match(providerPage, /type="password"/);
  assert.match(providerPage, /The saved value is never displayed/);
  assert.match(providerPage, /Activate for Pipeline/);
});

test("provider profile validation keeps catalog-defined endpoint, credential, and parameter constraints", () => {
  assert.match(providerPage, /provider\.endpoint_requirement === "required" && !endpointUrl\.trim\(\)/);
  assert.match(providerPage, /provider\.api_key_requirement === "required" && !credential/);
  assert.match(providerPage, /supported_configuration/);
  assert.match(providerPage, /Temperature must be between 0 and 2/);
  assert.match(providerPage, /Top P must be greater than 0 and at most 1/);
  assert.match(providerPage, /Maximum tokens must be an integer from 1 to 131072/);
  assert.match(providerPage, /\.\.\.\(credential \? \{ credential \} : \{\}\)/);
});
