"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useSyncExternalStore, type KeyboardEvent, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import { elementDirection, nextRadioIndex } from "@/components/ui/radio-group";
import { usePathname } from "next/navigation";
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
import { isDesktopRuntime } from "@/lib/runtime";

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
    // Desktop is English-only; never persist or apply Arabic there.
    writeLocale(window.localStorage, isDesktopRuntime() ? "en" : next);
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

/**
 * FE-11: the one skip link for the whole app, localized. Workspace
 * routes skip the sidebar/header to the AppShell <main>; every
 * other route skips to the root content wrapper.
 */
export function SkipLink() {
  const { t } = useLocale();
  const pathname = usePathname();
  const href = pathname?.startsWith("/workspace")
    ? "#workspace-content"
    : "#main-content";
  // FRESH-F8: on workspace routes the AppShell <main> may not be
  // mounted yet (protected-route loading, error boundary). Fall
  // back to the always-present root wrapper and move focus
  // explicitly instead of leaving a dead anchor.
  const onClick = (event: ReactMouseEvent<HTMLAnchorElement>) => {
    const target = document.querySelector<HTMLElement>(href)
      ?? document.getElementById("main-content");
    if (!target) return;
    event.preventDefault();
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "start" });
  };
  return <a className="skip-link" href={href} onClick={onClick}>{t("shell.skip")}</a>;
}

export function LanguageSwitcher({ compact = false }: { compact?: boolean }) {
  const { locale, setLocale, t } = useLocale();
  // Desktop is English-only: no language button there. The web
  // switcher is unchanged. Server snapshot is web (false), matching
  // the prerendered HTML; the client snapshot hides it on desktop.
  const desktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  const options = ["en", "ar"] as const;
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  if (desktop) return null;
  // FE-13: radio-group keyboard model — roving tabindex, arrows
  // move and select (direction-aware), Home/End jump.
  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const next = nextRadioIndex(
      event.key, index, options.length, elementDirection(event.currentTarget),
    );
    if (next < 0) return;
    event.preventDefault();
    setLocale(options[next]);
    optionRefs.current[next]?.focus();
  }
  return (
    <fieldset className="language-switcher" data-hide-on-desktop>
      <legend>{t("shell.language")}</legend>
      <div role="radiogroup" aria-label={t("shell.language")}>
        {options.map((value, index) => (
          <button
            key={value}
            ref={(node) => { optionRefs.current[index] = node; }}
            type="button"
            role="radio"
            aria-checked={locale === value}
            tabIndex={locale === value ? 0 : -1}
            lang={value}
            onClick={() => setLocale(value)}
            onKeyDown={(event) => onKeyDown(event, index)}
          >
            {value === "en" ? "English" : "العربية"}
          </button>
        ))}
      </div>
      {!compact && <p>{t("shell.languageNote")}</p>}
    </fieldset>
  );
}
