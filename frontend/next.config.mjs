/** @type {import('next').NextConfig} */

// CR4-18: connect-src is pinned to the configured API origin instead
// of any http/https host. In production resolveApiBaseUrl (client.ts)
// additionally refuses a non-https, non-loopback API origin.
function apiOrigin() {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (!configured) return "http://localhost:8100";
  try {
    return new URL(configured).origin;
  } catch {
    return "http://localhost:8100";
  }
}

const securityHeaders = [
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "X-Frame-Options", value: "DENY" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
  { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
  {
    key: "Content-Security-Policy",
    value: [
      "default-src 'self'",
      // Next.js emits inline flight/bootstrap scripts; a nonce CSP
      // would force dynamic rendering of every route. Kept
      // deliberately (documented in REPAIR_PROGRAM_AR.md CR4-18);
      // connect/img destinations are pinned below.
      // FRESH-F10 (skipped, wide): nonce-based script-src needs
      // per-request middleware + dynamic rendering audit; do not
      // bolt it on without measuring the static-route cost.
      "script-src 'self' 'unsafe-inline'",
      // FE-18: fonts are self-hosted via next/font and no Google
      // avatar/content images are loaded, so the former Google
      // Fonts / user-content origins are removed from the CSP.
      "style-src 'self' 'unsafe-inline'",
      "img-src 'self' data: blob:",
      "font-src 'self' data:",
      `connect-src 'self' ${apiOrigin()}`,
      "frame-ancestors 'none'",
      "base-uri 'self'",
      "form-action 'self' https://accounts.google.com",
      "object-src 'none'",
    ].join("; "),
  },
];

// Desktop (Tauri) builds set DESKTOP_EXPORT=1: static export served by
// the shell from frontend/out, images unoptimized (no image server),
// and no headers() (unsupported in export; the Tauri CSP in
// desktop/src-tauri/tauri.conf.json replaces the web CSP there).
// Web builds are unchanged.
const desktopExport = process.env.DESKTOP_EXPORT === "1";

const nextConfig = desktopExport
  ? {
      output: "export",
      images: { unoptimized: true },
    }
  : {
      // INF-12: standalone output lets the Docker runner ship only the
      // traced runtime files (no devDependencies, no npm as PID 1); the
      // runner copies public/ and .next/static alongside server.js.
      output: "standalone",
      async headers() {
        return [{ source: "/(.*)", headers: securityHeaders }];
      },
    };

export default nextConfig;
