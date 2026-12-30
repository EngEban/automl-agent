import type { Metadata } from "next";
import { Suspense } from "react";
import { RegisterRouteClient } from "./register-route-client";

export const metadata: Metadata = {
  title: "Create account",
  robots: { index: false, follow: false },
};

export default function RegisterPage() {
  return (
    <Suspense>
      <RegisterRouteClient />
    </Suspense>
  );
}
