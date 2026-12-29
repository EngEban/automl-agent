import type { Metadata } from "next";
import { AuthLayout } from "@/features/auth/auth-layout";
import { LoginForm } from "@/features/auth/login-form";
import { firstAuthSearchParam, safeAuthDestination } from "@/features/auth/auth-utils";

export const metadata: Metadata = {
  title: "Sign in",
  robots: { index: false, follow: false },
};

type LoginSearchParams = Record<string, string | string[] | undefined>;

export default async function LoginPage({ searchParams }: { searchParams: Promise<LoginSearchParams> }) {
  const params = await searchParams;
  return (
    <main className="auth-page">
      <AuthLayout>
        <LoginForm
          destination={safeAuthDestination(firstAuthSearchParam(params.next))}
          registered={firstAuthSearchParam(params.registered) === "1"}
          verified={firstAuthSearchParam(params.verified) === "true"}
          emailChanged={firstAuthSearchParam(params.email_changed) === "true"}
          deactivated={firstAuthSearchParam(params.deactivated) === "true"}
          // FE-M2: reset_token is intentionally NOT read here. A
          // Server Component prop would embed the one-time token in
          // the RSC payload; LoginForm reads it client-side from the
          // fragment/query and strips it from the URL on mount.
          googleResult={firstAuthSearchParam(params.google)}
          googleErrorCode={firstAuthSearchParam(params.google_error)}
        />
      </AuthLayout>
    </main>
  );
}
