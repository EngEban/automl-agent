import type { Metadata } from "next";
import { Suspense } from "react";
import { LoginRouteClient } from "./login-route-client";

export const metadata: Metadata = {
  title: "Sign in",
  robots: { index: false, follow: false },
};

export default function LoginPage() {
  return (
    <Suspense>
      <LoginRouteClient />
    </Suspense>
  );
}
