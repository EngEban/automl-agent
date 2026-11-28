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
import { API_BASE_URL } from "@/lib/api/client";
import { buildGoogleLoginStartUrl, googleAuthErrorMessage } from "@/features/auth/google-auth";

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function LoginForm({
  destination,
  registered,
  verified,
  googleResult,
  googleErrorCode,
}: {
  destination: string;
  registered: boolean;
  verified: boolean;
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
      if (!restored) {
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
    if (!EMAIL_PATTERN.test(normalizedEmail)) nextErrors.email = "Enter a valid email address.";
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

  return (
    <div className="auth-form-content-inner">
      <div className="auth-page-heading">
        <span className="auth-form-eyebrow">YOUR WORKSPACE AWAITS</span>
        <h1>Welcome back</h1>
        <p>Sign in to continue your data science work.</p>
      </div>

      {verified && <Alert tone="success" title="Email verified">Your account is active. You can sign in now.</Alert>}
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

      <p className="auth-switch-copy">New to AutoML Agent? <Link href={`/register?next=${encodeURIComponent(destination)}`}>Create an account</Link></p>
    </div>
  );
}
