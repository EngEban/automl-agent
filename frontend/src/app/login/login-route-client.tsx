"use client";

// Client-side search-param reading so this route works in the desktop
// static export (no server to resolve searchParams). Behaviour and
// props are identical to the former server page.
import { useEffect, useSyncExternalStore } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { isDesktopRuntime } from "@/lib/runtime";
import { AuthLayout } from "@/features/auth/auth-layout";
import { LoginForm } from "@/features/auth/login-form";
import { firstAuthSearchParam, safeAuthDestination } from "@/features/auth/auth-utils";

export function LoginRouteClient() {
  const router = useRouter();
  const params = useSearchParams();
  // Desktop has no login/registration: go straight to the workspace,
  // where the auto local session bootstraps.
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  useEffect(() => {
    if (isDesktopRuntime()) router.replace("/workspace");
  }, [router]);
  // No flash: data-hide-on-desktop hides the prerendered form
  // before hydration (globals.css), and once hydrated desktop
  // renders nothing while the redirect lands.
  if (onDesktop) return null;
  const get = (name: string) => firstAuthSearchParam(params.get(name) ?? undefined);
  return (
    <main className="auth-page" data-hide-on-desktop>
      <AuthLayout>
        <LoginForm
          destination={safeAuthDestination(get("next"))}
          registered={get("registered") === "1"}
          verified={get("verified") === "true"}
          emailChanged={get("email_changed") === "true"}
          deactivated={get("deactivated") === "true"}
          // FE-M2: reset_token is intentionally NOT read here; LoginForm
          // reads it client-side and strips it from the URL on mount.
          googleResult={get("google")}
          googleErrorCode={get("google_error")}
        />
      </AuthLayout>
    </main>
  );
}
