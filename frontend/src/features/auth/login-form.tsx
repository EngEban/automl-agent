"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/feedback";
import { focusFirstInvalidField, PasswordInput, TextInput } from "@/components/ui/form-controls";
import { useAuth } from "@/features/auth/auth-provider";
import { AuthError } from "@/features/auth/auth-form-parts";
import { authErrorMessage } from "@/features/auth/auth-utils";
import { apiRequest, getApiBaseUrl } from "@/lib/api/client";
import {
  extractResetTokenFromUrl,
  PASSWORD_RESET_COMPLETE_PATH,
  PASSWORD_RESET_REQUEST_PATH,
  RESEND_VERIFICATION_PATH,
  validateNewPassword,
} from "@/features/auth/auth-recovery";
import { assertFields } from "@/lib/api/response-validation";
import { buildGoogleLoginStartUrl, googleAuthErrorMessage } from "@/features/auth/google-auth";
import { isValidEmail } from "@/lib/validation";
import { useLocale } from "@/features/i18n/locale-provider";
import { isDesktopRuntime } from "@/lib/runtime";



// FE-M2: one-shot client capture. The first snapshot read extracts
// the token and strips it from the URL/history (preserving other
// parameters such as `next`); the cached value keeps the snapshot
// stable across renders. Cleared after a successful reset so a
// later visit to /login does not resurrect the consumed token.
let capturedResetTokenCache: string | null | undefined;

function readAndStripResetToken(): string | null {
  if (capturedResetTokenCache !== undefined) return capturedResetTokenCache;
  const { token, search, hash } = extractResetTokenFromUrl(
    window.location.search,
    window.location.hash,
  );
  if (search !== window.location.search || hash !== window.location.hash) {
    window.history.replaceState(
      window.history.state,
      "",
      `${window.location.pathname}${search}${hash}`,
    );
  }
  capturedResetTokenCache = token;
  return token;
}

function forgetCapturedResetToken(): void {
  capturedResetTokenCache = null;
}

// FRESH-F11: the captured one-time token must not outlive the login
// form. A refcounted subscription clears the module cache when the
// last form unmounts (deferred a microtask so a StrictMode
// mount/unmount/remount cycle keeps the token it just stripped
// from the URL); a later visit re-reads the URL, which no longer
// carries the token, instead of resurrecting the secret.
let resetTokenSubscribers = 0;

function subscribeResetToken(): () => void {
  resetTokenSubscribers += 1;
  return () => {
    resetTokenSubscribers -= 1;
    if (resetTokenSubscribers > 0) return;
    queueMicrotask(() => {
      if (resetTokenSubscribers === 0) capturedResetTokenCache = undefined;
    });
  };
}

export function LoginForm({
  destination,
  registered,
  verified,
  emailChanged = false,
  deactivated = false,
  googleResult,
  googleErrorCode,
}: {
  destination: string;
  registered: boolean;
  verified: boolean;
  emailChanged?: boolean;
  deactivated?: boolean;
  googleResult?: string | null;
  googleErrorCode?: string | null;
}) {
  const router = useRouter();
  const { t, locale } = useLocale();
  const { status, isAuthenticated, login, verifySession } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fieldErrors, setFieldErrors] = useState<{ email?: string; password?: string }>({});
  const [requestError, setRequestError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [googleRedirecting, setGoogleRedirecting] = useState(() => googleResult === "success");
  // Desktop has no Google OAuth redirect or mail server; offering
  // those actions there would only dead-end. Local account only.
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  // null means "show the message derived from the Google error code",
  // so switching language re-translates it.
  const [googleMessage, setGoogleMessage] = useState<string | null>(null);
  const googleErrorText = googleMessage
    ?? (googleErrorCode ? googleAuthErrorMessage(googleErrorCode, locale) : "");
  const [recoveryMessage, setRecoveryMessage] = useState("");
  const [recoveryBusy, setRecoveryBusy] = useState<"reset" | "resend" | null>(null);
  // FE-M2 (supersedes FE-7): capture the one-time reset token
  // client-side only — from the URL fragment when present, else the
  // legacy query parameter — and strip it from the URL/history
  // immediately on mount, preserving other parameters such as
  // `next`. The token is never a Server Component prop, so it does
  // not appear in the RSC payload.
  const capturedResetToken = useSyncExternalStore(
    subscribeResetToken,
    readAndStripResetToken,
    () => null,
  );
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [resetError, setResetError] = useState("");
  const [resetDone, setResetDone] = useState(false);
  const [resetSubmitting, setResetSubmitting] = useState(false);
  const submitLock = useRef(false);
  const googleSubmitLock = useRef(false);
  const googleRestoreStarted = useRef(false);

  useEffect(() => {
    if (isAuthenticated) router.replace(destination);
  }, [isAuthenticated, destination, router]);

  useEffect(() => {
    if (googleResult !== "success" || googleRestoreStarted.current) return;
    googleRestoreStarted.current = true;
    void verifySession().then((restored) => {
      if (restored !== "verified") {
        setGoogleMessage(t("auth.login.googleRestoreFailed"));
      }
      setGoogleRedirecting(false);
    }).catch(() => {
      setGoogleMessage(t("auth.login.googleConfirmFailed"));
      setGoogleRedirecting(false);
    });
  }, [googleResult, verifySession, t]);

  function continueWithGoogle() {
    if (googleSubmitLock.current || submitting || googleRedirecting || isAuthenticated) return;
    googleSubmitLock.current = true;
    setGoogleMessage("");
    setGoogleRedirecting(true);
    try {
      window.location.assign(buildGoogleLoginStartUrl(getApiBaseUrl(), destination));
    } catch {
      googleSubmitLock.current = false;
      setGoogleRedirecting(false);
      setGoogleMessage(t("auth.login.googleStartFailed"));
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitLock.current) return;
    const nextErrors: { email?: string; password?: string } = {};
    const normalizedEmail = email.trim();
    if (!isValidEmail(normalizedEmail)) nextErrors.email = t("auth.common.validEmail");
    if (!password) nextErrors.password = t("auth.login.enterPassword");
    setFieldErrors(nextErrors);
    setRequestError("");
    if (Object.keys(nextErrors).length) {
      focusFirstInvalidField(event.currentTarget); // sync path: currentTarget still set
      return;
    }

    submitLock.current = true;
    setSubmitting(true);
    try {
      await login({ email: normalizedEmail, password });
    } catch (error) {
      setRequestError(authErrorMessage(error, "login", locale));
    } finally {
      submitLock.current = false;
      setSubmitting(false);
    }
  }

  async function requestRecovery(kind: "reset" | "resend") {
    const normalizedEmail = email.trim();
    setRecoveryMessage("");
    setRequestError("");
    if (!isValidEmail(normalizedEmail)) {
      setFieldErrors((current) => ({
        ...current,
        email: t("auth.login.emailFirst"),
      }));
      return;
    }
    setRecoveryBusy(kind);
    try {
      const result = await apiRequest<{ message: string }, { email: string }>(
        kind === "reset" ? PASSWORD_RESET_REQUEST_PATH : RESEND_VERIFICATION_PATH,
        {
          method: "POST",
          body: { email: normalizedEmail },
          validateResponse: (value) => assertFields(value, { message: "string" }),
        },
      );
      setRecoveryMessage(result.message);
    } catch {
      setRequestError(t("auth.login.sendFailed"));
    } finally {
      setRecoveryBusy(null);
    }
  }

  async function handleResetSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!capturedResetToken || resetSubmitting) return;
    const validation = validateNewPassword(newPassword, confirmPassword, locale);
    setResetError(validation ?? "");
    if (validation) return;
    setResetSubmitting(true);
    try {
      await apiRequest<{ message: string }, { token: string; password: string }>(
        PASSWORD_RESET_COMPLETE_PATH,
        {
          method: "POST",
          body: { token: capturedResetToken, password: newPassword },
          validateResponse: (value) => assertFields(value, { message: "string" }),
        },
      );
      forgetCapturedResetToken();
      setResetDone(true);
      // The token was already stripped from the URL on mount (FE-M2).
    } catch {
      setResetError(t("auth.reset.invalidLink"));
    } finally {
      setResetSubmitting(false);
    }
  }

  if (capturedResetToken && !resetDone) {
    return (
      <div className="auth-form-content-inner">
        <div className="auth-page-heading">
          <span className="auth-form-eyebrow">{t("auth.reset.eyebrow")}</span>
          <h1>{t("auth.reset.title")}</h1>
          <p>{t("auth.reset.subtitle")}</p>
        </div>
        {resetError && <AuthError message={resetError} />}
        <form className="auth-form" onSubmit={handleResetSubmit} noValidate>
          <PasswordInput
            label={t("auth.reset.newPassword")}
            name="new-password"
            autoComplete="new-password"
            placeholder={t("auth.reset.newPasswordPlaceholder")}
            value={newPassword}
            onChange={(event) => setNewPassword(event.target.value)}
            required
          />
          <PasswordInput
            label={t("auth.common.confirmPassword")}
            name="confirm-password"
            autoComplete="new-password"
            placeholder={t("auth.reset.confirmPlaceholder")}
            value={confirmPassword}
            onChange={(event) => setConfirmPassword(event.target.value)}
            required
          />
          <Button className="auth-submit" type="submit" loading={resetSubmitting}>
            {t("auth.reset.updateButton")}
          </Button>
        </form>
        <p className="auth-switch-copy">
          {t("auth.reset.linkExpired")} <Link href="/login">{t("auth.reset.backToSignIn")}</Link> {t("auth.reset.requestNew")}
        </p>
      </div>
    );
  }


  return (
    <div className="auth-form-content-inner">
      <div className="auth-page-heading">
        <span className="auth-form-eyebrow">{t("auth.login.eyebrow")}</span>
        <h1>{t("auth.login.title")}</h1>
        <p>{t("auth.login.subtitle")}</p>
      </div>

      {verified && <Alert tone="success" title={t("auth.login.verifiedTitle")}>{t("auth.login.verifiedBody")}</Alert>}
      {deactivated && <Alert tone="warning" title={t("auth.login.deactivatedTitle")}>{t("auth.login.deactivatedBody")}</Alert>}
      {emailChanged && <Alert tone="success" title={t("auth.login.emailChangedTitle")}>{t("auth.login.emailChangedBody")}</Alert>}
      {resetDone && <Alert tone="success" title={t("auth.login.resetDoneTitle")}>{t("auth.login.resetDoneBody")}</Alert>}
      {recoveryMessage && <Alert tone="info" title={t("auth.login.checkInboxTitle")}>{recoveryMessage}</Alert>}
      {registered && <Alert tone="success" title={t("auth.login.registeredTitle")}>{t(onDesktop ? "auth.login.registeredDesktopBody" : "auth.login.registeredBody")}</Alert>}
      {googleResult === "success" && googleRedirecting && <Alert tone="info" title={t("auth.login.googleFinishingTitle")}>{t("auth.login.googleFinishingBody")}</Alert>}
      {googleErrorText && <Alert tone="error" title={t("auth.login.googleErrorTitle")}>{googleErrorText}</Alert>}
      {requestError && <AuthError message={requestError} />}

      {!onDesktop && (
      <>
      <Button
        className="google-auth-submit"
        type="button"
        variant="outline"
        loading={googleRedirecting}
        disabled={submitting || googleRedirecting || isAuthenticated || status === "loading"}
        onClick={continueWithGoogle}
      >
        <span className="google-auth-mark" aria-hidden="true">G</span>
        {t("auth.login.googleButton")}
      </Button>
      <div className="auth-method-divider" role="separator"><span>{t("auth.login.emailDivider")}</span></div>
      </>
      )}

      <form className="auth-form" onSubmit={handleSubmit} noValidate>
        <TextInput
          label={t("auth.common.email")}
          type="email"
          name="email"
          autoComplete="email"
          inputMode="email"
          placeholder="you@example.com"
          value={email}
          onChange={(event) => {
            setEmail(event.target.value);
            setFieldErrors((current) => ({ ...current, email: undefined }));
          }}
          error={fieldErrors.email}
          required
        />
        <PasswordInput
          label={t("auth.common.password")}
          name="password"
          autoComplete="current-password"
          placeholder={t("auth.login.passwordPlaceholder")}
          value={password}
          onChange={(event) => {
            setPassword(event.target.value);
            setFieldErrors((current) => ({ ...current, password: undefined }));
          }}
          error={fieldErrors.password}
          required
        />
        <Button className="auth-submit" type="submit" loading={submitting} disabled={status === "loading" && !submitting}>
          {t("auth.common.signIn")}
        </Button>
      </form>

      {!onDesktop && (
      <div className="auth-recovery-actions">
        <Button
          type="button"
          variant="ghost"
          loading={recoveryBusy === "reset"}
          disabled={recoveryBusy !== null}
          onClick={() => void requestRecovery("reset")}
        >
          {t("auth.login.forgotPassword")}
        </Button>
        <Button
          type="button"
          variant="ghost"
          loading={recoveryBusy === "resend"}
          disabled={recoveryBusy !== null}
          onClick={() => void requestRecovery("resend")}
        >
          {t("auth.login.resendVerification")}
        </Button>
      </div>
      )}

      <p className="auth-switch-copy">{t("auth.login.newToMelyron")} <Link href={`/register?next=${encodeURIComponent(destination)}`}>{t("auth.common.createAccount")}</Link></p>
    </div>
  );
}
