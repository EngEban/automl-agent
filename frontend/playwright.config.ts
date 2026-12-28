import { defineConfig, devices } from "@playwright/test";

const frontendUrl = "http://127.0.0.1:13000";
const apiUrl = "http://127.0.0.1:18100";
const npmCommand = process.platform === "win32" ? "npm.cmd" : "npm";

export default defineConfig({
  testDir: "./e2e",
  outputDir: "./test-results/e2e",
  fullyParallel: false,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: frontendUrl,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
    {
      // PUX-27: public-surface accessibility/mobile checks on a phone.
      name: "mobile-chromium",
      testMatch: /accessibility\.spec\.ts/,
      use: { ...devices["Pixel 7"] },
    },
  ],
  webServer: {
    command: `${npmCommand} run dev -- --hostname 127.0.0.1 --port 13000`,
    url: frontendUrl,
    reuseExistingServer: false,
    timeout: 180_000,
    env: {
      NEXT_PUBLIC_API_BASE_URL: apiUrl,
    },
  },
});
