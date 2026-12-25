"use client";

import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/feedback";
import { useAuth } from "@/features/auth/auth-provider";
import { authLoginHref } from "@/features/auth/auth-utils";

export function ProtectedRoute({ children }: { children: ReactNode }) {
  const { status, user, isAuthenticated, verifySession } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  // Key verification by user identity only: a token refresh must not
  // remount the workspace (losing form state and refetching everything).
  const verificationKey = useMemo(() => ({
    userId: user?.id,
    status,
    isAuthenticated,
  }), [user?.id, status, isAuthenticated]);
  const [verificationResult, setVerificationResult] = useState<{
    key: typeof verificationKey;
    status: "checking" | "verified" | "failed";
  } | null>(null);
  const verificationLock = useRef(false);
  const verification = verificationResult?.key.userId === user?.id
    && verificationResult?.status === "verified"
    ? "verified"
    : verificationResult?.key === verificationKey
      ? verificationResult.status
      : "checking";

  const redirectToLogin = useCallback(() => {
    const search = typeof window === "undefined" ? "" : window.location.search;
    const hash = typeof window === "undefined" ? "" : window.location.hash;
    router.replace(authLoginHref(pathname, search, hash));
  }, [pathname, router]);

  useEffect(() => {
    if (status === "unauthenticated") {
      redirectToLogin();
    }
  }, [status, redirectToLogin]);

  useEffect(() => {
    if (status !== "authenticated") return;
    if (verification === "verified") return;
    let active = true;
    verifySession()
      .then((valid) => {
        if (!active) return;
        if (valid) setVerificationResult({ key: verificationKey, status: "verified" });
        else redirectToLogin();
      })
      .catch(() => {
        if (active) setVerificationResult({ key: verificationKey, status: "failed" });
      });
    return () => { active = false; };
  }, [status, redirectToLogin, verifySession, verificationKey, verification]);

  const retryVerification = useCallback(async () => {
    if (verificationLock.current) return;
    verificationLock.current = true;
    setVerificationResult({ key: verificationKey, status: "checking" });
    try {
      const valid = await verifySession();
      if (valid) setVerificationResult({ key: verificationKey, status: "verified" });
      else redirectToLogin();
    } catch {
      setVerificationResult({ key: verificationKey, status: "failed" });
    } finally {
      verificationLock.current = false;
    }
  }, [verifySession, redirectToLogin, verificationKey]);

  if (status === "unavailable") {
    return (
      <main className="protected-loading" aria-live="polite">
        <p>We couldn’t reach the server to check your session. Check your connection and try again.</p>
        <Button variant="outline" onClick={() => void verifySession()}>Try again</Button>
      </main>
    );
  }

  if (status !== "authenticated" || !isAuthenticated || verification === "checking") {
    return (
      <main className="protected-loading" aria-live="polite" aria-busy="true">
        <Spinner size="lg" />
        <p>{status === "unauthenticated" ? "Taking you to sign in…" : "Checking your session…"}</p>
      </main>
    );
  }

  if (verification === "failed") {
    return (
      <main className="protected-loading" aria-live="polite">
        <p>We couldn’t verify your session. Check your connection and try again.</p>
        <Button variant="outline" onClick={retryVerification}>Try again</Button>
      </main>
    );
  }

  return <>{children}</>;
}
