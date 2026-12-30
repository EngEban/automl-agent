"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { CheckboxField, focusFirstInvalidField, PasswordInput, TextInput } from "@/components/ui/form-controls";
import { AuthError, PasswordStrength } from "@/features/auth/auth-form-parts";
import { useAuth } from "@/features/auth/auth-provider";
import { authErrorMessage, registrationModeFromError } from "@/features/auth/auth-utils";
import { isValidEmail, validatePassword } from "@/lib/validation";
import { ApiError } from "@/lib/api/errors";
import { apiRequest } from "@/lib/api/client";
import { assertFields } from "@/lib/api/response-validation";
import { useLocale } from "@/features/i18n/locale-provider";



export function RegisterForm({ destination }: { destination: string }) {
  const router = useRouter();
  const { t, locale } = useLocale();
  const { isAuthenticated, register } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [fieldErrors, setFieldErrors] = useState<{ email?: string; password?: string; confirmation?: string; invite?: string; terms?: string }>({});
  const [requestError, setRequestError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [termsAccepted, setTermsAccepted] = useState(false);
  const [inviteCode, setInviteCode] = useState("");
  const [registrationMode, setRegistrationMode] = useState<"open" | "invite" | "closed" | "unknown" | "unavailable">("unknown");
  const [modeAttempt, setModeAttempt] = useState(0);

  useEffect(() => {
    let active = true;
    // The desktop sidecar may still be starting (or restarting) when
    // this page mounts; retry with backoff instead of leaving the
    // form on "Checking…" forever after one failed request.
    const delaysMs = [0, 1000, 2000, 4000, 8000];
    (async () => {
      for (const delayMs of delaysMs) {
        if (delayMs) await new Promise((resolve) => setTimeout(resolve, delayMs));
        if (!active) return;
        try {
          const result = await apiRequest<{ mode: string }>("/auth/registration", {
            timeoutMs: 5000,
            validateResponse: (value) => assertFields(value, { mode: "nonempty-string" }),
          });
          if (!active) return;
          // FE-25: map the backend mode strictly.  Anything
          // unrecognized stays "unknown" (submit disabled) instead
          // of defaulting to open into a closed/invite gate.
          setRegistrationMode(
            result.mode === "open" || result.mode === "invite" || result.mode === "closed"
              ? result.mode
              : "unknown",
          );
          return;
        } catch {
          // Fall through to the next retry.
        }
      }
      if (active) setRegistrationMode("unavailable");
    })();
    return () => { active = false; };
  }, [modeAttempt]);
  const submitLock = useRef(false);

  useEffect(() => {
    if (isAuthenticated) router.replace(destination);
  }, [isAuthenticated, destination, router]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    if (submitLock.current) return;
    // FE-25: never submit while the registration gate is unresolved.
    if (registrationMode === "unknown" || registrationMode === "unavailable" || registrationMode === "closed") return;
    const normalizedEmail = email.trim();
    const nextErrors: { email?: string; password?: string; confirmation?: string; invite?: string; terms?: string } = {};
    if (!isValidEmail(normalizedEmail)) nextErrors.email = t("auth.common.validEmail");
    const passwordError = validatePassword(password);
    if (passwordError) {
      nextErrors.password = passwordError.includes("72 bytes")
        ? t("auth.common.passwordTooLong")
        : t("auth.common.passwordTooShort");
    }
    if (confirmation !== password) nextErrors.confirmation = t("auth.common.passwordMismatch");
    // FE-12: validate everything atomically and report every field
    // error at once, instead of returning early on terms/invite and
    // hiding the email/password errors computed above.
    if (registrationMode === "invite" && !inviteCode.trim()) {
      nextErrors.invite = t("auth.register.inviteRequiredError");
    }
    if (!termsAccepted) {
      nextErrors.terms = t("auth.register.acceptTermsError");
    }
    setFieldErrors(nextErrors);
    setRequestError("");
    if (Object.keys(nextErrors).length) {
      focusFirstInvalidField(form);
      return;
    }

    submitLock.current = true;
    setSubmitting(true);
    try {
      const result = await register({ email: normalizedEmail, password, terms_accepted: termsAccepted, ...(inviteCode.trim() ? { invite_code: inviteCode.trim() } : {}) });
      if (typeof result.message !== "string" || !result.message.trim()) {
        throw new Error("Unexpected registration response.");
      }
      router.replace(`/login?registered=1&next=${encodeURIComponent(destination)}`);
    } catch (error) {
      const gate = registrationModeFromError(error);
      if (gate) setRegistrationMode(gate);
      if (error instanceof ApiError && error.fieldErrors.length) {
        const map = error.fieldErrorMap();
        setFieldErrors((current) => ({
          ...current,
          ...(map.email ? { email: map.email } : {}),
          ...(map.password ? { password: map.password } : {}),
        }));
        focusFirstInvalidField(form);
      }
      setRequestError(authErrorMessage(error, "register", locale));
    } finally {
      submitLock.current = false;
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-form-content-inner">
      <div className="auth-page-heading">
        <span className="auth-form-eyebrow">{t("auth.register.eyebrow")}</span>
        <h1>{t("auth.register.title")}</h1>
        <p>{t("auth.register.subtitle")}</p>
      </div>

      {requestError && <AuthError message={requestError} />}

      <form className="auth-form auth-register-form" onSubmit={handleSubmit} noValidate>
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
          name="new-password"
          autoComplete="new-password"
          placeholder={t("auth.register.passwordPlaceholder")}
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
          label={t("auth.common.confirmPassword")}
          name="confirm-password"
          autoComplete="new-password"
          placeholder={t("auth.register.confirmPlaceholder")}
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
            label={t("auth.register.inviteCode")}
            name="invite-code"
            autoComplete="off"
            value={inviteCode}
            onChange={(event) => {
              setInviteCode(event.target.value);
              setFieldErrors((current) => ({ ...current, invite: undefined }));
            }}
            placeholder={t("auth.register.invitePlaceholder")}
            error={fieldErrors.invite}
            required
          />
        )}
        <CheckboxField
          label={t("auth.register.termsAccept")}
          name="terms-accepted"
          checked={termsAccepted}
          onChange={(event) => {
            setTermsAccepted(event.currentTarget.checked);
            setFieldErrors((current) => ({ ...current, terms: undefined }));
          }}
          error={fieldErrors.terms}
          required
        />
        <p className="auth-switch-copy">
          {t("auth.register.readPrefix")} <Link href="/terms">{t("auth.register.termsLink")}</Link> {t("auth.register.readMiddle")} <Link href="/privacy">{t("auth.register.privacyLink")}</Link> {t("auth.register.readSuffix")}
        </p>
        {registrationMode === "closed" ? (
          <p role="status">{t("auth.register.closed")}</p>
        ) : registrationMode === "unknown" || registrationMode === "unavailable" ? (
          <>
            <p role="status">{t(registrationMode === "unavailable" ? "auth.register.modeUnavailable" : "auth.register.modeUnknown")}</p>
            <Button className="auth-submit" type="submit" loading={submitting} disabled>
              {t("auth.common.createAccount")}
            </Button>
            <Button type="button" variant="outline" onClick={() => setModeAttempt((value) => value + 1)}>
              {t("auth.register.modeRetry")}
            </Button>
          </>
        ) : (
          <Button className="auth-submit" type="submit" loading={submitting}>{t("auth.common.createAccount")}</Button>
        )}
      </form>

      <p className="auth-switch-copy">{t("auth.register.alreadyHave")} <Link href={`/login?next=${encodeURIComponent(destination)}`}>{t("auth.common.signIn")}</Link></p>
    </div>
  );
}
