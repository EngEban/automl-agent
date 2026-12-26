"use client";

import type { ReactNode } from "react";
import Link from "next/link";
import { BrandMark } from "@/components/shared/brand-mark";
import { cn } from "@/lib/utils";
import styles from "./auth-layout.module.css";
import { LanguageSwitcher, useLocale } from "@/features/i18n/locale-provider";

export function AuthLayout({ children, preview = false }: { children: ReactNode; preview?: boolean }) {
  const { t } = useLocale();
  return (
    <div className={cn(styles.layout, preview && styles.preview)}>
      <section className={styles.formPanel} aria-label="Authentication form layout">
        <Link className={styles.brand} href="/" aria-label="Melyron home"><BrandMark /></Link>
        <div className={styles.formContent}>{children}</div>
        <div className={styles.footer}><span>Melyron · From Data to Intelligence</span><LanguageSwitcher compact /></div>
      </section>
      <aside className={styles.visualPanel} aria-label="Melyron workspace overview">
        <div className={styles.visualGlow} aria-hidden="true" />
        <div className={styles.visualCopy}>
          <span className={styles.eyebrow}><span aria-hidden="true" /> {t("auth.eyebrow")}</span>
          <h2>{t("auth.title")}</h2>
          <p>{t("auth.description")}</p>
        </div>
        <div className={styles.artwork} aria-hidden="true">
          <svg viewBox="0 0 640 360" role="presentation" focusable="false">
            <defs>
              <linearGradient id="melyron-auth-curve" x1="0" x2="1">
                <stop offset="0" stopColor="var(--brand-lemon)" />
                <stop offset="1" stopColor="var(--brand-orange)" />
              </linearGradient>
              <radialGradient id="melyron-auth-glass">
                <stop offset="0" stopColor="var(--brand-lemon)" stopOpacity=".15" />
                <stop offset="1" stopColor="var(--brand-lemon)" stopOpacity="0" />
              </radialGradient>
            </defs>
            <circle cx="326" cy="182" r="164" fill="url(#melyron-auth-glass)" />
            <path className={styles.networkLine} d="M86 254 176 204 250 234 320 145 402 181 486 102 554 138" />
            <path className={styles.networkLineMuted} d="M112 114 176 204 220 84 320 145 368 72 486 102 522 244 402 181 320 286 250 234" />
            <path className={styles.fitCurve} d="M98 278C178 260 224 187 289 177S405 205 544 66" />
            <g className={styles.dataPoints}>
              <circle cx="86" cy="254" r="5" /><circle cx="112" cy="114" r="4" />
              <circle cx="176" cy="204" r="6" /><circle cx="220" cy="84" r="4" />
              <circle cx="250" cy="234" r="5" /><circle cx="320" cy="145" r="7" />
              <circle cx="320" cy="286" r="4" /><circle cx="368" cy="72" r="5" />
              <circle cx="402" cy="181" r="6" /><circle cx="486" cy="102" r="5" />
              <circle cx="522" cy="244" r="4" /><circle cx="554" cy="138" r="6" />
            </g>
            <circle className={styles.resultNode} cx="544" cy="66" r="9" />
            <circle className={styles.resultNodeRing} cx="544" cy="66" r="17" />
          </svg>
        </div>
        <div className={styles.visualFootnote}>
          <span aria-hidden="true" />
          <span>{t("auth.footnote")}</span>
        </div>
      </aside>
    </div>
  );
}
