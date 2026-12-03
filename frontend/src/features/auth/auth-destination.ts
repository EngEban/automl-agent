export const DEFAULT_AUTH_DESTINATION = "/workspace";

export function safeAuthDestination(candidate: string | null | undefined): string {
  if (!candidate || !candidate.startsWith("/") || candidate.startsWith("//") || candidate.includes("\\")) {
    return DEFAULT_AUTH_DESTINATION;
  }

  try {
    const parsed = new URL(candidate, "http://automl-agent.local");
    if (parsed.origin !== "http://automl-agent.local") return DEFAULT_AUTH_DESTINATION;
    if (["/login", "/register"].includes(parsed.pathname)) return DEFAULT_AUTH_DESTINATION;
    return `${parsed.pathname}${parsed.search}${parsed.hash}`;
  } catch {
    return DEFAULT_AUTH_DESTINATION;
  }
}

export function authLoginHref(pathname: string | null | undefined, search = "", hash = ""): string {
  const destination = safeAuthDestination(`${pathname || DEFAULT_AUTH_DESTINATION}${search}${hash}`);
  return `/login?next=${encodeURIComponent(destination)}`;
}
