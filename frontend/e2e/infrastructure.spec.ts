import { expect, test } from "@playwright/test";

test("serves the real frontend and reaches the isolated FastAPI health endpoint", async ({ page }) => {
  const response = await page.goto("/login");
  expect(response).not.toBeNull();
  expect(response?.status()).toBeLessThan(400);
  await expect(page).toHaveTitle(/Melyron/);

  const apiHealth = await page.evaluate(async () => {
    const response = await fetch("http://127.0.0.1:18100/health", {
      credentials: "include",
    });
    return {
      status: response.status,
      body: await response.json(),
    };
  });
  expect(apiHealth.status).toBe(200);
  expect(apiHealth.body.status).toEqual("healthy");
  expect(typeof apiHealth.body.version).toEqual("string");
});
