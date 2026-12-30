"use client";

import { useEffect } from "react";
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
  useEffect(() => {
    if (isDesktopRuntime()) router.replace("/workspace");
  }, [router]);
  return (
    <main className="auth-page">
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
