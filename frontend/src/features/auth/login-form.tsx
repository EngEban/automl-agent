"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/feedback";
import { focusFirstInvalidField, PasswordInput, TextInput } from "@/components/ui/form-controls";
import { useAuth } from "@/features/auth/auth-provider";
import { AuthError } from "@/features/auth/auth-form-parts";
import { authErrorMessage } from "@/features/auth/auth-utils";
import { API_BASE_URL, apiRequest } from "@/lib/api/client";
import {
  PASSWORD_RESET_COMPLETE_PATH,
  PASSWORD_RESET_REQUEST_PATH,
  RESEND_VERIFICATION_PATH,
  validateNewPassword,
} from "@/features/auth/auth-recovery";
import { buildGoogleLoginStartUrl, googleAuthErrorMessage } from "@/features/auth/google-auth";
import { isValidEmail } from "@/lib/validation";
import { useLocale } from "@/features/i18n/locale-provider";



export function LoginForm({
  destination,
  registered,
  verified,
  emailChanged = false,
  deactivated = false,
  resetToken = null,
  googleResult,
  googleErrorCode,
}: {
  destination: string;
  registered: boolean;
  verified: boolean;
  emailChanged?: boolean;
  deactivated?: boolean;
  resetToken?: string | null;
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
  // null means "show the message derived from the Google error code",
  // so switching language re-translates it.
  const [googleMessage, setGoogleMessage] = useState<string | null>(null);
  const googleErrorText = googleMessage
    ?? (googleErrorCode ? googleAuthErrorMessage(googleErrorCode, locale) : "");
  const [recoveryMessage, setRecoveryMessage] = useState("");
  const [recoveryBusy, setRecoveryBusy] = useState<"reset" | "resend" | null>(null);
  // FE-7: capture the one-time reset token in memory and strip it
  // from the URL/history immediately on mount, not only after a
  // successful reset, so it cannot leak via history, screenshots,
  // or a copied link while the form is open.
  const [capturedResetToken] = useState(resetToken);
  useEffect(() => {
    // Runs once with the token present; after the replace the
    // server prop is null and this is a no-op.
    if (resetToken) router.replace("/login");
  }, [resetToken, router]);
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
      window.location.assign(buildGoogleLoginStartUrl(API_BASE_URL, destination));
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
        { method: "POST", body: { email: normalizedEmail } },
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
        { method: "POST", body: { token: capturedResetToken, password: newPassword } },
      );
      setResetDone(true);
      // The token was already stripped from the URL on mount (FE-7).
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
      {registered && <Alert tone="success" title={t("auth.login.registeredTitle")}>{t("auth.login.registeredBody")}</Alert>}
      {googleResult === "success" && googleRedirecting && <Alert tone="info" title={t("auth.login.googleFinishingTitle")}>{t("auth.login.googleFinishingBody")}</Alert>}
      {googleErrorText && <Alert tone="error" title={t("auth.login.googleErrorTitle")}>{googleErrorText}</Alert>}
      {requestError && <AuthError message={requestError} />}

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

      <p className="auth-switch-copy">{t("auth.login.newToMelyron")} <Link href={`/register?next=${encodeURIComponent(destination)}`}>{t("auth.common.createAccount")}</Link></p>
    </div>
  );
}
