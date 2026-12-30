"use client";

// Client-side search-param reading so this route works in the desktop
// static export (no server to resolve searchParams). Behaviour and
// props are identical to the former server page.
import { useSearchParams } from "next/navigation";
import { AuthLayout } from "@/features/auth/auth-layout";
import { LoginForm } from "@/features/auth/login-form";
import { firstAuthSearchParam, safeAuthDestination } from "@/features/auth/auth-utils";

export function LoginRouteClient() {
  const params = useSearchParams();
  const get = (name: string) => firstAuthSearchParam(params.get(name) ?? undefined);
  return (
    <main className="auth-page">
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
