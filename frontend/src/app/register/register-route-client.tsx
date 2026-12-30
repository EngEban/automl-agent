"use client";

import { useEffect, useSyncExternalStore } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { isDesktopRuntime } from "@/lib/runtime";
import { AuthLayout } from "@/features/auth/auth-layout";
import { RegisterForm } from "@/features/auth/register-form";
import { firstAuthSearchParam, safeAuthDestination } from "@/features/auth/auth-utils";

export function RegisterRouteClient() {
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
  return (
    <main className="auth-page" data-hide-on-desktop>
      <AuthLayout>
        <RegisterForm
          destination={safeAuthDestination(
            firstAuthSearchParam(params.get("next") ?? undefined),
          )}
        />
      </AuthLayout>
    </main>
  );
}
