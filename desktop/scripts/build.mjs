// Cross-platform Tauri build entrypoint.
//
// On Linux the AppImage bundler runs linuxdeploy over the AppDir,
// which contains the PyInstaller sidecar and its _internal tree
// (hundreds of prebuilt manylinux ELF libraries). linuxdeploy's
// default strip pass fails / damages such prebuilt libraries, so
// NO_STRIP=1 disables it (the libraries are already stripped by
// their wheels). APPIMAGE_EXTRACT_AND_RUN=1 lets the linuxdeploy
// AppImage itself run on CI runners without FUSE. Both are the
// documented linuxdeploy/AppImage knobs and are no-ops elsewhere.
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const desktopDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const require = createRequire(import.meta.url);
// Resolve the Tauri CLI JS entry so this works identically on
// Windows (no .cmd shim spawning issues) and Linux.
const cliEntry = require.resolve("@tauri-apps/cli/tauri.js");

const env = { ...process.env };
if (process.platform === "linux") {
  env.NO_STRIP = env.NO_STRIP ?? "1";
  env.APPIMAGE_EXTRACT_AND_RUN = env.APPIMAGE_EXTRACT_AND_RUN ?? "1";
}

const result = spawnSync(
  process.execPath,
  [cliEntry, "build", ...process.argv.slice(2)],
  { cwd: desktopDir, env, stdio: "inherit" },
);
if (result.error) {
  console.error(result.error);
  process.exit(1);
}
process.exit(result.status ?? 1);
