"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { CheckboxField, PasswordInput, TextInput } from "@/components/ui/form-controls";
import { AuthError, PasswordStrength } from "@/features/auth/auth-form-parts";
import { useAuth } from "@/features/auth/auth-provider";
import { authErrorMessage } from "@/features/auth/auth-utils";
import { isValidEmail, validatePassword } from "@/lib/validation";
import { ApiError } from "@/lib/api/errors";
import { apiRequest } from "@/lib/api/client";



export function RegisterForm({ destination }: { destination: string }) {
  const router = useRouter();
  const { isAuthenticated, register } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [fieldErrors, setFieldErrors] = useState<{ email?: string; password?: string; confirmation?: string }>({});
  const [requestError, setRequestError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [termsAccepted, setTermsAccepted] = useState(false);
  const [inviteCode, setInviteCode] = useState("");
  const [registrationMode, setRegistrationMode] = useState<"open" | "invite" | "closed" | "unknown">("unknown");

  useEffect(() => {
    let active = true;
    apiRequest<{ mode: string }>("/auth/registration")
      .then((result) => {
        if (!active) return;
        setRegistrationMode(result.mode === "invite" || result.mode === "closed" ? result.mode : "open");
      })
      .catch(() => { if (active) setRegistrationMode("unknown"); });
    return () => { active = false; };
  }, []);
  const submitLock = useRef(false);

  useEffect(() => {
    if (isAuthenticated) router.replace(destination);
  }, [isAuthenticated, destination, router]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitLock.current) return;
    const normalizedEmail = email.trim();
    const nextErrors: { email?: string; password?: string; confirmation?: string } = {};
    if (!isValidEmail(normalizedEmail)) nextErrors.email = "Enter a valid email address.";
    const passwordError = validatePassword(password);
    if (passwordError) nextErrors.password = passwordError;
    if (confirmation !== password) nextErrors.confirmation = "Passwords do not match.";
    if (!termsAccepted) {
      setRequestError("Please accept the Beta terms and privacy notice to register.");
      return;
    }
    if (registrationMode === "invite" && !inviteCode.trim()) {
      setRequestError("Enter your Beta invite code to register.");
      return;
    }
    setFieldErrors(nextErrors);
    setRequestError("");
    if (Object.keys(nextErrors).length) return;

    submitLock.current = true;
    setSubmitting(true);
    try {
      const result = await register({ email: normalizedEmail, password, terms_accepted: termsAccepted, ...(inviteCode.trim() ? { invite_code: inviteCode.trim() } : {}) });
      if (typeof result.message !== "string" || !result.message.trim()) {
        throw new Error("Unexpected registration response.");
      }
      router.replace(`/login?registered=1&next=${encodeURIComponent(destination)}`);
    } catch (error) {
      if (error instanceof ApiError && error.fieldErrors.length) {
        const map = error.fieldErrorMap();
        setFieldErrors((current) => ({
          ...current,
          ...(map.email ? { email: map.email } : {}),
          ...(map.password ? { password: map.password } : {}),
        }));
      }
      setRequestError(authErrorMessage(error, "register"));
    } finally {
      submitLock.current = false;
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-form-content-inner">
      <div className="auth-page-heading">
        <span className="auth-form-eyebrow">A CLEARER WAY TO BUILD</span>
        <h1>Create your account</h1>
        <p>Start exploring data and building better models.</p>
      </div>

      {requestError && <AuthError message={requestError} />}

      <form className="auth-form auth-register-form" onSubmit={handleSubmit} noValidate>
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
          name="new-password"
          autoComplete="new-password"
          placeholder="Create a password"
          value={password}
          onChange={(event) => {
            setPassword(event.target.value);
            setFieldErrors((current) => ({ ...current, password: undefined }));
          }}
          error={fieldErrors.password}
          required
        />
        <PasswordStrength password={password} />
        <PasswordInput
          label="Confirm password"
          name="confirm-password"
          autoComplete="new-password"
          placeholder="Enter your password again"
          value={confirmation}
          onChange={(event) => {
            setConfirmation(event.target.value);
            setFieldErrors((current) => ({ ...current, confirmation: undefined }));
          }}
          error={fieldErrors.confirmation}
          required
        />
        {registrationMode === "invite" && (
          <TextInput
            label="Beta invite code"
            value={inviteCode}
            onChange={(event) => setInviteCode(event.target.value)}
            placeholder="Your invite code"
            required
          />
        )}
        <CheckboxField
          label="I accept the Beta terms and privacy notice"
          checked={termsAccepted}
          onChange={(event) => setTermsAccepted(event.currentTarget.checked)}
          required
        />
        <p className="auth-switch-copy">
          Read the <Link href="/terms">Beta terms</Link> and <Link href="/privacy">privacy notice</Link> before registering.
        </p>
        {registrationMode === "closed" ? (
          <p role="status">Registration is currently closed — Melyron is in private Beta. Existing accounts can sign in.</p>
        ) : (
          <Button className="auth-submit" type="submit" loading={submitting}>Create account</Button>
        )}
      </form>

      <p className="auth-switch-copy">Already have an account? <Link href={`/login?next=${encodeURIComponent(destination)}`}>Sign in</Link></p>
    </div>
  );
}
