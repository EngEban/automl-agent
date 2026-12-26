"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/feedback";
import { PasswordInput, TextInput } from "@/components/ui/form-controls";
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
  const { status, isAuthenticated, login, verifySession } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fieldErrors, setFieldErrors] = useState<{ email?: string; password?: string }>({});
  const [requestError, setRequestError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [googleRedirecting, setGoogleRedirecting] = useState(() => googleResult === "success");
  const [googleMessage, setGoogleMessage] = useState(() => (
    googleErrorCode ? googleAuthErrorMessage(googleErrorCode) : ""
  ));
  const [recoveryMessage, setRecoveryMessage] = useState("");
  const [recoveryBusy, setRecoveryBusy] = useState<"reset" | "resend" | null>(null);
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
        setGoogleMessage("Google sign-in completed, but the application session could not be restored. Please try again.");
      }
      setGoogleRedirecting(false);
    }).catch(() => {
      setGoogleMessage("We could not confirm your Google sign-in. Please try again.");
      setGoogleRedirecting(false);
    });
  }, [googleResult, verifySession]);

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
      setGoogleMessage("Google sign-in could not be started. Please try again.");
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitLock.current) return;
    const nextErrors: { email?: string; password?: string } = {};
    const normalizedEmail = email.trim();
    if (!isValidEmail(normalizedEmail)) nextErrors.email = "Enter a valid email address.";
    if (!password) nextErrors.password = "Enter your password.";
    setFieldErrors(nextErrors);
    setRequestError("");
    if (Object.keys(nextErrors).length) return;

    submitLock.current = true;
    setSubmitting(true);
    try {
      await login({ email: normalizedEmail, password });
    } catch (error) {
      setRequestError(authErrorMessage(error, "login"));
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
        email: "Enter your email address first, then request a new link.",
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
      setRequestError("We could not send that email. Please try again shortly.");
    } finally {
      setRecoveryBusy(null);
    }
  }

  async function handleResetSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!resetToken || resetSubmitting) return;
    const validation = validateNewPassword(newPassword, confirmPassword);
    setResetError(validation ?? "");
    if (validation) return;
    setResetSubmitting(true);
    try {
      await apiRequest<{ message: string }, { token: string; password: string }>(
        PASSWORD_RESET_COMPLETE_PATH,
        { method: "POST", body: { token: resetToken, password: newPassword } },
      );
      setResetDone(true);
      // Drop the one-time token from the URL/history.
      router.replace("/login");
    } catch {
      setResetError(
        "This reset link is invalid or has expired. Request a new one below.",
      );
    } finally {
      setResetSubmitting(false);
    }
  }

  if (resetToken && !resetDone) {
    return (
      <div className="auth-form-content-inner">
        <div className="auth-page-heading">
          <span className="auth-form-eyebrow">ACCOUNT RECOVERY</span>
          <h1>Set a new password</h1>
          <p>Choose a new password for your Melyron account.</p>
        </div>
        {resetError && <AuthError message={resetError} />}
        <form className="auth-form" onSubmit={handleResetSubmit} noValidate>
          <PasswordInput
            label="New password"
            name="new-password"
            autoComplete="new-password"
            placeholder="At least 8 characters"
            value={newPassword}
            onChange={(event) => setNewPassword(event.target.value)}
            required
          />
          <PasswordInput
            label="Confirm new password"
            name="confirm-password"
            autoComplete="new-password"
            placeholder="Repeat your new password"
            value={confirmPassword}
            onChange={(event) => setConfirmPassword(event.target.value)}
            required
          />
          <Button className="auth-submit" type="submit" loading={resetSubmitting}>
            Update password
          </Button>
        </form>
        <p className="auth-switch-copy">
          Link expired? <Link href="/login">Back to sign in</Link> and request a new one.
        </p>
      </div>
    );
  }


  return (
    <div className="auth-form-content-inner">
      <div className="auth-page-heading">
        <span className="auth-form-eyebrow">YOUR WORKSPACE AWAITS</span>
        <h1>Welcome back</h1>
        <p>Sign in to continue your data science work.</p>
      </div>

      {verified && <Alert tone="success" title="Email verified">Your account is active. You can sign in now.</Alert>}
      {deactivated && <Alert tone="warning" title="Account deactivated">Your account has been deactivated and you have been signed out. Contact support if you need help restoring access.</Alert>}
      {emailChanged && <Alert tone="success" title="Email updated">Your email address has been changed. Sign in with the new address.</Alert>}
      {resetDone && <Alert tone="success" title="Password updated">Sign in with your new password.</Alert>}
      {recoveryMessage && <Alert tone="info" title="Check your inbox">{recoveryMessage}</Alert>}
      {registered && <Alert tone="success" title="Account created">Email verification is required before sign-in. Check your inbox for the verification link.</Alert>}
      {googleResult === "success" && googleRedirecting && <Alert tone="info" title="Finishing Google sign-in">Restoring your secure application session…</Alert>}
      {googleMessage && <Alert tone="error" title="Google sign-in could not continue">{googleMessage}</Alert>}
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
        Continue with Google
      </Button>
      <div className="auth-method-divider" role="separator"><span>or continue with email</span></div>

      <form className="auth-form" onSubmit={handleSubmit} noValidate>
        <TextInput
          label="Email address"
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
          label="Password"
          name="password"
          autoComplete="current-password"
          placeholder="Enter your password"
          value={password}
          onChange={(event) => {
            setPassword(event.target.value);
            setFieldErrors((current) => ({ ...current, password: undefined }));
          }}
          error={fieldErrors.password}
          required
        />
        <Button className="auth-submit" type="submit" loading={submitting} disabled={status === "loading" && !submitting}>
          Sign in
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
          Forgot password?
        </Button>
        <Button
          type="button"
          variant="ghost"
          loading={recoveryBusy === "resend"}
          disabled={recoveryBusy !== null}
          onClick={() => void requestRecovery("resend")}
        >
          Resend verification email
        </Button>
      </div>

      <p className="auth-switch-copy">New to Melyron? <Link href={`/register?next=${encodeURIComponent(destination)}`}>Create an account</Link></p>
    </div>
  );
}
