"use client";

import { Alert } from "@/components/ui/feedback";
import { useLocale } from "@/features/i18n/locale-provider";

export function PasswordStrength({ password }: { password: string }) {
  const { t } = useLocale();
  const score = !password
    ? 0
    : Math.min(3, (password.length >= 8 ? 1 : 0) + (password.length >= 12 ? 1 : 0) + (/[a-z]/.test(password) && /[A-Z0-9\W]/.test(password) ? 1 : 0));
  const labels = [t("auth.strength.empty"), t("auth.strength.started"), t("auth.strength.good"), t("auth.strength.strong")];

  return (
    <div className="password-strength" aria-live="polite">
      <div className="password-strength-heading">
        <span>{t("auth.strength.label")}</span>
        <span>{labels[score]}</span>
      </div>
      <div className="password-strength-bars" role="progressbar" aria-label={t("auth.strength.label")} aria-valuemin={0} aria-valuemax={3} aria-valuenow={score}>
        {[1, 2, 3].map((bar) => <span className={bar <= score ? `strength-fill strength-${score}` : ""} key={bar} />)}
      </div>
      <p>{t("auth.strength.hint")}</p>
    </div>
  );
}

export function AuthError({ message }: { message: string }) {
  const { t } = useLocale();
  return <Alert tone="error" title={t("auth.common.errorTitle")}>{message}</Alert>;
}

