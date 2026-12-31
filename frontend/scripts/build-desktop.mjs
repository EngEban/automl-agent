// Desktop static-export build: produces frontend/out for the Tauri
// shell (desktop/src-tauri/tauri.conf.json build.frontendDist).
//
// NEXT_PUBLIC_API_BASE_URL is only a build-time placeholder here: in
// the desktop app the shell injects the real loopback sidecar origin
// at launch (src/lib/runtime.ts). It must still be set so prerendering
// does not throw in resolveApiBaseUrl, and it is FORCED to loopback:
// inheriting a production API URL from the build environment would
// bake a remote fallback into the desktop bundle, so a missing or
// late shell injection could send the local session (and data) to
// the hosted backend instead of failing closed on loopback.
import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const frontendDir = join(dirname(fileURLToPath(import.meta.url)), "..");
const env = {
  ...process.env,
  DESKTOP_EXPORT: "1",
  NEXT_PUBLIC_API_BASE_URL: "http://127.0.0.1:8100",
};

const result = spawnSync("npx", ["next", "build"], {
  cwd: frontendDir,
  env,
  stdio: "inherit",
  shell: process.platform === "win32",
});
if (result.status !== 0) {
  console.error("Desktop static export build FAILED.");
  process.exit(result.status ?? 1);
}

const outDir = join(frontendDir, "out");
if (!existsSync(join(outDir, "index.html"))) {
  console.error("Desktop build finished but out/index.html is missing.");
  process.exit(1);
}

function dirSize(dir) {
  let total = 0;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    total += entry.isDirectory() ? dirSize(path) : statSync(path).size;
  }
  return total;
}

const mb = (dirSize(outDir) / (1024 * 1024)).toFixed(1);
console.log(`Desktop static export ready: frontend/out (${mb} MB)`);
