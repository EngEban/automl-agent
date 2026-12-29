"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useSyncExternalStore, type ReactNode } from "react";
import {
  directionForLocale,
  formatDate,
  formatNumber,
  readLocale,
  translate,
  writeLocale,
  type Locale,
  type TranslationKey,
} from "./locale";

interface LocaleContextValue {
  locale: Locale;
  setLocale: (locale: Locale) => void;
  t: (key: TranslationKey) => string;
  formatNumber: (value: number, options?: Intl.NumberFormatOptions) => string;
  formatDate: (value: Date | string | number, options?: Intl.DateTimeFormatOptions) => string;
}

const LocaleContext = createContext<LocaleContextValue>({
  locale: "en",
  setLocale: () => undefined,
  t: (key) => translate("en", key),
  formatNumber: (value, options) => formatNumber("en", value, options),
  formatDate: (value, options) => formatDate("en", value, options),
});

const LOCALE_EVENT = "melyron-locale-change";

function subscribeLocale(onChange: () => void): () => void {
  window.addEventListener(LOCALE_EVENT, onChange);
  window.addEventListener("storage", onChange);
  return () => {
    window.removeEventListener(LOCALE_EVENT, onChange);
    window.removeEventListener("storage", onChange);
  };
}

export function LocaleProvider({ children }: { children: ReactNode }) {
  const locale = useSyncExternalStore(
    subscribeLocale,
    () => readLocale(window.localStorage),
    () => "en" as Locale,
  );

  useEffect(() => {
    document.documentElement.lang = locale;
    document.documentElement.dir = directionForLocale(locale);
  }, [locale]);

  const setLocale = useCallback((next: Locale) => {
    writeLocale(window.localStorage, next);
    window.dispatchEvent(new Event(LOCALE_EVENT));
  }, []);

  const value = useMemo<LocaleContextValue>(
    () => ({
      locale,
      setLocale,
      t: (key) => translate(locale, key),
      formatNumber: (value, options) => formatNumber(locale, value, options),
      formatDate: (value, options) => formatDate(locale, value, options),
    }),
    [locale, setLocale],
  );
  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>;
}

export function useLocale(): LocaleContextValue {
  return useContext(LocaleContext);
}

export function LanguageSwitcher({ compact = false }: { compact?: boolean }) {
  const { locale, setLocale, t } = useLocale();
  return (
    <fieldset className="language-switcher">
      <legend>{t("shell.language")}</legend>
      <div role="radiogroup" aria-label={t("shell.language")}>
        {(["en", "ar"] as const).map((value) => (
          <button
            key={value}
            type="button"
            role="radio"
            aria-checked={locale === value}
            lang={value}
            onClick={() => setLocale(value)}
          >
            {value === "en" ? "English" : "العربية"}
          </button>
        ))}
      </div>
      {!compact && <p>{t("shell.languageNote")}</p>}
    </fieldset>
  );
}
