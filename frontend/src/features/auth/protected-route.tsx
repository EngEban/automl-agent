"use client";

import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/feedback";
import { useAuth } from "@/features/auth/auth-provider";
import { authLoginHref } from "@/features/auth/auth-utils";
import {
  shouldReverify,
  verificationAction,
} from "@/features/auth/protected-route-state";
import type { SessionVerification } from "@/features/auth/protected-route-state";
import { useLocale } from "@/features/i18n/locale-provider";
import { isDesktopRuntime } from "@/lib/runtime";

type VerificationState = "checking" | "verified" | "failed";

export function ProtectedRoute({ children }: { children: ReactNode }) {
  const { t } = useLocale();
  const { status, user, isAuthenticated, verifySession } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  const [verification, setVerification] = useState<{
    userId: string | undefined;
    state: VerificationState;
  }>({ userId: undefined, state: "checking" });
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState("");
  const userId = user?.id;
  const lockRef = useRef(false);
  const lastVerifiedAtRef = useRef<number | null>(null);

  const redirectToLogin = useCallback(() => {
    const search = typeof window === "undefined" ? "" : window.location.search;
    const hash = typeof window === "undefined" ? "" : window.location.hash;
    router.replace(authLoginHref(pathname, search, hash));
  }, [pathname, router]);

  const runVerification = useCallback(async (): Promise<SessionVerification> => {
    if (lockRef.current) return "unavailable";
    lockRef.current = true;
    try {
      const result = await verifySession();
      const action = verificationAction(result);
      if (action === "render") {
        lastVerifiedAtRef.current = Date.now();
        setVerification({ userId: userId, state: "verified" });
        setRetryError("");
      } else if (action === "redirect-login" && !isDesktopRuntime()) {
        redirectToLogin();
      } else {
        // CR4-08: unavailable is not invalid — stay, show retry.
        setVerification((current) => (
          current.state === "verified"
            ? current
            : { userId: userId, state: "failed" }
        ));
      }
      return result;
    } catch {
      setVerification((current) => (
        current.state === "verified"
          ? current
          : { userId: userId, state: "failed" }
      ));
      return "unavailable";
    } finally {
      lockRef.current = false;
    }
  }, [verifySession, redirectToLogin, userId]);

  useEffect(() => {
    if (status !== "unauthenticated") return;
    // Desktop has no login page: re-bootstrap the local session
    // instead of redirecting to credentials that do not exist.
    if (isDesktopRuntime()) {
      queueMicrotask(() => { void runVerification(); });
      return;
    }
    redirectToLogin();
  }, [status, redirectToLogin, runVerification]);

  // Initial verification per identity (token refresh does not change
  // user.id, so forms are not remounted — CR4-05 preserved).
  useEffect(() => {
    if (status !== "authenticated") return;
    if (verification.userId === user?.id && verification.state === "verified") return;
    if (verification.userId === user?.id && verification.state === "failed") return;
    // Verification is an async external check; start it after this
    // effect body so no state write can cascade from the effect.
    queueMicrotask(() => { void runVerification(); });
  }, [status, user?.id, verification, runVerification]);

  // CR4-08: re-verify on navigation/focus, throttled, so a session
  // revoked server-side does not stay "verified" indefinitely. A
  // failed re-check keeps rendering; only "invalid" redirects.
  useEffect(() => {
    if (status !== "authenticated") return;
    if (shouldReverify(lastVerifiedAtRef.current, Date.now())) {
      void runVerification();
    }
  }, [pathname, status, runVerification]);

  useEffect(() => {
    if (status !== "authenticated") return;
    const onFocus = () => {
      if (shouldReverify(lastVerifiedAtRef.current, Date.now())) {
        void runVerification();
      }
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [status, runVerification]);

  const retry = useCallback(async () => {
    if (retrying) return;
    setRetrying(true);
    setRetryError("");
    try {
      const result = await runVerification();
      if (result === "unavailable") {
        setRetryError(t("protected.stillUnreachable"));
      }
    } finally {
      setRetrying(false);
    }
  }, [retrying, runVerification, t]);

  if (status === "unavailable") {
    return (
      <main id="workspace-content" className="protected-loading" aria-live="polite" tabIndex={-1}>
        <p>{t("protected.unreachable")}</p>
        {retryError && <p role="alert">{retryError}</p>}
        <Button variant="outline" onClick={() => void retry()} disabled={retrying}>
          {retrying ? t("protected.checking") : t("protected.tryAgain")}
        </Button>
      </main>
    );
  }

  const verifiedForUser = verification.userId === user?.id
    && verification.state === "verified";
  const failedForUser = verification.userId === user?.id
    && verification.state === "failed";

  if (status === "authenticated" && isAuthenticated && failedForUser) {
    return (
      <main id="workspace-content" className="protected-loading" aria-live="polite" tabIndex={-1}>
        <p>{t("protected.unverified")}</p>
        {retryError && <p role="alert">{retryError}</p>}
        <Button variant="outline" onClick={() => void retry()} disabled={retrying}>
          {retrying ? t("protected.checking") : t("protected.tryAgain")}
        </Button>
      </main>
    );
  }

  if (status !== "authenticated" || !isAuthenticated || !verifiedForUser) {
    return (
      <main id="workspace-content" className="protected-loading" aria-live="polite" aria-busy="true" tabIndex={-1}>
        <Spinner size="lg" />
        <p>{status === "unauthenticated" && !isDesktopRuntime() ? t("protected.toSignIn") : t("protected.checkingSession")}</p>
      </main>
    );
  }

  return <>{children}</>;
}
