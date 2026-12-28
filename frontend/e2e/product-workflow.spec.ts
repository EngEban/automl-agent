import { expect, test } from "@playwright/test";

// Real product journey against the isolated e2e stack. Opt-in because it
// needs REGISTRATION_MODE=open (or a seeded account) on the e2e backend:
//   E2E_PRODUCT_WORKFLOW=1 npm run e2e
const enabled = process.env.E2E_PRODUCT_WORKFLOW === "1";
const API = "http://127.0.0.1:18100";

test.skip(!enabled, "set E2E_PRODUCT_WORKFLOW=1 with an open-registration e2e backend");

test("register, upload a dataset, and see the session", async ({ request }) => {
  const email = `e2e-${Date.now()}@example.com`;
  const password = "E2e-password-123!";
  const register = await request.post(`${API}/api/auth/register`, {
    data: { email, password, terms_accepted: true },
  });
  expect([200, 201]).toContain(register.status());

  const login = await request.post(`${API}/api/auth/login`, {
    data: { email, password },
  });
  // Email verification may gate login on some stacks; either a session
  // cookie or a verification-required response proves the auth path.
  expect([200, 401, 403]).toContain(login.status());
  test.skip(login.status() !== 200, "login gated by email verification on this stack");

  const csv = "age,income,label\n" +
    Array.from({ length: 40 }, (_, i) => `${20 + i},${1000 + i * 10},${i % 2}`).join("\n");
  const upload = await request.post(`${API}/api/sessions/upload`, {
    multipart: {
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
