import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

// PUX-27: automated accessibility + mobile checks on the public
// surfaces. axe-core ships transitively with eslint-plugin-jsx-a11y;
// inject its bundle directly so no new dependency is introduced.
const axeSource = readFileSync(
  join(process.cwd(), "node_modules/axe-core/axe.min.js"),
  "utf8",
);

async function expectNoSeriousAxeViolations(page: import("@playwright/test").Page) {
  await page.addScriptTag({ content: axeSource });
  const violations = await page.evaluate(async () => {
    const axe = (window as unknown as {
      axe: { run: () => Promise<{ violations: Array<{ id: string; impact: string | null }> }> };
    }).axe;
    const result = await axe.run();
    return result.violations
      .filter((violation) => violation.impact === "serious" || violation.impact === "critical")
      .map((violation) => violation.id);
  });
  expect(violations).toEqual([]);
}

for (const path of ["/", "/terms", "/privacy", "/support", "/login", "/register"]) {
  test(`no serious accessibility violations on ${path}`, async ({ page }) => {
    await page.goto(path);
    await expect(page.locator("h1")).toBeVisible();
    await expectNoSeriousAxeViolations(page);
  });
}

test("landing explains the free path and Beta limits before signup", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText(/AutoML/i);
  await expect(page.getByText(/no AI key/i).first()).toBeVisible();
  await expect(page.getByText(/Vision Transformers are not in V1/i)).toBeVisible();
});

test("Arabic switch flips direction and language (PUX-06)", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: "العربية" }).click();
  await expect(page.locator("html")).toHaveAttribute("dir", "rtl");
  await expect(page.locator("html")).toHaveAttribute("lang", "ar");
});

test("no horizontal overflow at a phone viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const path of ["/", "/login", "/support"]) {
    await page.goto(path);
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(overflow, `${path} overflows horizontally`).toBeLessThanOrEqual(1);
  }
});
