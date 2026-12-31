import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, root), "utf8");

const { sanitizeFilename, truncateFilename, saveBlobAsDownload } =
  await import("../src/lib/download.ts");
const { recommendedImageConfig } =
  await import("../src/features/image/image-state.ts");

test("download filenames: extensions, compound extensions, surrogates", () => {
  assert.equal(sanitizeFilename(".pdf"), "download.pdf");
  assert.equal(sanitizeFilename("aux.tar.gz"), "aux_.tar.gz");
  assert.equal(sanitizeFilename("file.pdf..."), "file.pdf");
  assert.equal(sanitizeFilename("bad\uD800name.pdf"), "bad_name.pdf");
  const tarball = truncateFilename(`${"a".repeat(200)}.tar.gz`);
  assert.equal(tarball.length, 180);
  assert.ok(tarball.endsWith(".tar.gz"));
  // Cut landing inside a surrogate pair drops the half pair.
  const emoji = truncateFilename(`${"x".repeat(175)}\u{1F600}${"y".repeat(20)}.pdf`);
  assert.ok(!/[\uD800-\uDBFF]$/.test(emoji.replace(/\.pdf$/, "")));
  assert.ok(emoji.endsWith(".pdf"));
  // A spaced suffix is not an extension to preserve.
  const spaced = truncateFilename(`${"a".repeat(200)}.my ext`);
  assert.ok(!spaced.endsWith(".my ext"));
});

test("download feedback timer resets on a second download", () => {
  const timers = [];
  const cleared = [];
  let toast = null;
  const makeNode = () => ({
    href: "", download: "", className: "", textContent: "",
    setAttribute() {}, click() {}, remove() { toast = null; },
  });
  const deps = {
    desktop: true,
    createObjectURL: () => "blob:fake",
    revokeObjectURL: () => {},
    setTimeoutFn: (callback, ms) => {
      const handle = { callback, ms };
      timers.push(handle);
      return handle;
    },
    clearTimeoutFn: (handle) => cleared.push(handle),
    documentRef: {
      createElement: makeNode,
      querySelector: () => toast,
      body: { appendChild: (node) => { toast = node; } },
    },
  };
  saveBlobAsDownload(new Blob(["x"]), "one.pdf", deps);
  const firstFeedbackTimer = timers.find((timer) => timer.ms === 6000);
  saveBlobAsDownload(new Blob(["x"]), "two.pdf", deps);
  // The first toast timer was cancelled, so it cannot remove the
  // second message early; the toast shows the latest file.
  assert.deepEqual(cleared, [firstFeedbackTimer]);
  assert.match(toast.textContent, /two\.pdf/);
});

test("pretrained weights default off on desktop, on for web small data", () => {
  const meta = {
    total_images: 100,
    dimensions: { mean_width: 96, mean_height: 96 },
    imbalance_ratio: 1,
  };
  const web = recommendedImageConfig(meta);
  assert.equal(web.pretrained, true);
  assert.ok(web.pretrained_weights);
  const desktop = recommendedImageConfig(meta, { desktop: true });
  assert.equal(desktop.pretrained, false);
  assert.equal(desktop.pretrained_weights, null);
  assert.equal(desktop.training_mode, "fine_tuning");
  assert.equal(desktop.freeze_backbone_epochs, 0);
  const panel = read("src/features/image/image-panels.tsx");
  assert.match(panel, /recommendedImageConfig\(meta, \{ desktop: isDesktopRuntime\(\) \}\)/);
});

test("legal/auth/landing scroll fallback and desktop blur/smooth", () => {
  const css = read("src/app/globals.css");
  // Landing keeps one-screen fit with a scroll fallback.
  assert.match(css, /html\[data-melyron-desktop\] \.landing \{[^}]*overflow-y: auto;/);
  // Legal pages are exempt and keep their footer.
  assert.match(css, /\.landing\.legal-shell \{[^}]*height: auto;/);
  assert.match(css, /\.landing:not\(\.legal-shell\) \.landing-footer \{ display: none; \}/);
  assert.match(read("src/features/legal/legal-page.tsx"), /className="landing legal-shell"/);
  // Auth page scrolls instead of clipping on short windows.
  assert.match(css, /main\.auth-page \{[^}]*overflow-y: auto;/);
  const authCss = read("src/features/auth/auth-layout.module.css");
  assert.match(authCss, /\.formPanel \{[^}]*overflow-y: auto;/);
  assert.match(authCss, /\.layout \{ width: 100%; height: auto; min-height: 100dvh; overflow: visible;/);
  // Desktop: no backdrop blur anywhere (incl. CSS modules), no
  // smooth-scroll animation in the WebView.
  assert.match(css, /html\[data-melyron-desktop\] \*,[\s\S]*?backdrop-filter: none !important;/);
  assert.match(css, /html\[data-melyron-desktop\] \{ scroll-behavior: auto; \}/);
  assert.doesNotMatch(css, /data-melyron-desktop\] \.formPanel/);
});

test("robot stays square under the desktop height cap", () => {
  const css = read("src/app/globals.css");
  assert.match(
    css,
    /\.landing-hero-image > \* \{\s*width: min\(100%, calc\(100dvh - 150px\)\);\s*height: auto;\s*aspect-ratio: 1 \/ 1;/,
  );
  const robotCss = read("src/components/shared/melyron-robot-video.module.css");
  assert.match(robotCss, /aspect-ratio: 1 \/ 1;/);
  assert.match(robotCss, /object-fit: contain;/);
});

test("neural background resize is debounced", () => {
  const source = read("src/components/layout/neural-background.tsx");
  assert.match(source, /function onResize\(\) \{[^}]*clearTimeout\(resizeTimer\);[^}]*setTimeout/);
  assert.match(source, /addEventListener\("resize", onResize\)/);
  assert.match(source, /removeEventListener\("resize", onResize\)/);
  assert.doesNotMatch(source, /addEventListener\("resize", resize\)/);
});

test("desktop name prompt guard and rename path", () => {
  const shell = read("src/components/layout/app-shell.tsx");
  // Guard: never show a modal that cannot save (no token yet).
  assert.match(shell, /if \(!onDesktop \|\| !user \|\| !accessToken \|\| \(currentName && !renaming\)\) return null;/);
  // Double-submit guard shared by Enter key and button.
  assert.match(shell, /async function save\(\) \{\s*if \(saving\) return;/);
  // Rename path from the user menu, with cancel.
  assert.match(shell, /Change name/);
  assert.match(shell, /DESKTOP_RENAME_EVENT/);
  assert.match(shell, /renaming \? "Change your name"/);
  assert.match(shell, /cancelRename/);
});
