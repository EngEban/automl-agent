"use client";

import { useSearchParams } from "next/navigation";
import { AuthLayout } from "@/features/auth/auth-layout";
import { RegisterForm } from "@/features/auth/register-form";
import { firstAuthSearchParam, safeAuthDestination } from "@/features/auth/auth-utils";

export function RegisterRouteClient() {
  const params = useSearchParams();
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
