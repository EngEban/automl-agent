export const DEFAULT_AUTH_DESTINATION = "/workspace";

// CR4-27: post-login destinations are limited to workspace routes,
// and sensitive query parameters never ride along in `next`.
const ALLOWED_DESTINATION_PREFIXES = ["/workspace"];
const SENSITIVE_PARAMS = new Set([
  "token", "access_token", "refresh_token", "reset_token", "code",
  "password", "secret", "api_key", "session", "auth",
]);

export function safeAuthDestination(candidate: string | null | undefined): string {
  if (!candidate || !candidate.startsWith("/") || candidate.startsWith("//") || candidate.includes("\\")) {
    return DEFAULT_AUTH_DESTINATION;
  }

  try {
    const parsed = new URL(candidate, "http://automl-agent.local");
    if (parsed.origin !== "http://automl-agent.local") return DEFAULT_AUTH_DESTINATION;
    const allowed = ALLOWED_DESTINATION_PREFIXES.some(
      (prefix) => parsed.pathname === prefix || parsed.pathname.startsWith(`${prefix}/`),
    );
    if (!allowed) return DEFAULT_AUTH_DESTINATION;
    for (const name of [...parsed.searchParams.keys()]) {
      if (SENSITIVE_PARAMS.has(name.toLowerCase())) parsed.searchParams.delete(name);
    }
    const search = parsed.searchParams.toString();
    return `${parsed.pathname}${search ? `?${search}` : ""}${parsed.hash}`;
  } catch {
    return DEFAULT_AUTH_DESTINATION;
  }
}

export function authLoginHref(pathname: string | null | undefined, search = "", hash = ""): string {
  const destination = safeAuthDestination(`${pathname || DEFAULT_AUTH_DESTINATION}${search}${hash}`);
  return `/login?next=${encodeURIComponent(destination)}`;
}
