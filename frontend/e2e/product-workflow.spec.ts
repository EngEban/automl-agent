import { expect, test } from "@playwright/test";

// Real product journey against the isolated e2e stack. Registration
// always requires email verification before login, so a freshly
// registered account can never complete this journey; the stack seeds
// a verified account (backend/scripts/e2e_seed_user.py, the e2e-seed
// compose service) and passes it via E2E_SEEDED_EMAIL /
// E2E_SEEDED_PASSWORD.
//
// INF-1: locally this stays opt-in (E2E_PRODUCT_WORKFLOW=1), but in CI
// it must run -- a missing flag or missing seeded credentials is a
// hard failure, never a skip-as-pass.
const enabled = process.env.E2E_PRODUCT_WORKFLOW === "1";
const seededEmail = process.env.E2E_SEEDED_EMAIL;
const seededPassword = process.env.E2E_SEEDED_PASSWORD;
const API = "http://127.0.0.1:18100";

if (process.env.CI && !enabled) {
  throw new Error(
    "E2E_PRODUCT_WORKFLOW=1 must be set in CI so the product journey " +
      "actually runs instead of skipping as a pass (INF-1).",
  );
}
if (enabled && (!seededEmail || !seededPassword)) {
  throw new Error(
    "E2E_PRODUCT_WORKFLOW=1 requires E2E_SEEDED_EMAIL and " +
      "E2E_SEEDED_PASSWORD for the seeded verified e2e account.",
  );
}

test.skip(!enabled, "set E2E_PRODUCT_WORKFLOW=1 with the seeded e2e account");

test("seeded login, upload a dataset, and see the session", async ({ request }) => {
  const login = await request.post(`${API}/api/auth/login`, {
    data: { email: seededEmail, password: seededPassword },
  });
  // The seeded account is verified, so login must succeed outright;
  // a verification gate here means the seed did not run.
  expect(login.status()).toBe(200);

  // Mutating cookie-authenticated requests need the CSRF double-submit
  // header and an allowed Origin, exactly as the web client sends them.
  const setCookie = login.headers()["set-cookie"] ?? "";
  const csrf = /automl_csrf=([^;]+)/.exec(setCookie)?.[1] ?? "";
  expect(csrf).toBeTruthy();

  const csv = "age,income,label\n" +
    Array.from({ length: 40 }, (_, i) => `${20 + i},${1000 + i * 10},${i % 2}`).join("\n");
  const upload = await request.post(`${API}/api/sessions/upload`, {
    headers: {
      "X-CSRF-Token": csrf,
      Origin: "http://127.0.0.1:13000",
      "Idempotency-Key": crypto.randomUUID(),
    },
    multipart: {
      name: "e2e product workflow",
      file: { name: "e2e.csv", mimeType: "text/csv", buffer: Buffer.from(csv) },
    },
  });
  expect(upload.status()).toBe(201);
  const session = await upload.json();
  expect(session.id).toBeTruthy();

  const list = await request.get(`${API}/api/sessions`);
  expect(list.status()).toBe(200);
  const body = await list.json();
  const items = Array.isArray(body) ? body : body.items ?? [];
  expect(items.some((s: { id: string }) => s.id === session.id)).toBe(true);
});
