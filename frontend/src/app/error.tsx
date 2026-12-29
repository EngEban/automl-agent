"use client";

import { useLocale } from "@/features/i18n/locale-provider";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  const { t } = useLocale();
  return (
    <main className="app-page-content" role="alert" style={{ padding: "48px 24px", maxWidth: 640, margin: "0 auto" }}>
      <h1>{t("error.title")}</h1>
      <p>{t("error.body")}</p>
      {error.digest && <p>{t("error.supportReference")} <code dir="ltr">{error.digest}</code></p>}
      <button type="button" className="button" onClick={() => reset()}>
        {t("error.tryAgain")}
      </button>
    </main>
  );
}
