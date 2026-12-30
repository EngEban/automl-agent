"use client";

// PUX-05: a public landing page instead of an instant redirect, so a
// Beta visitor learns what Melyron is, that the free path needs no AI
// key, and what V1 does not do — before creating an account.
import Link from "next/link";
import { useSyncExternalStore } from "react";
import { desktopDownloadUrl, isDesktopRuntime } from "@/lib/runtime";
import { BrandMark } from "@/components/shared/brand-mark";
import { MelyronRobotVideo } from "@/components/shared/melyron-robot-video";
import { useAuth } from "@/features/auth/auth-provider";
import { LanguageSwitcher, useLocale } from "@/features/i18n/locale-provider";

export function LandingPage() {
  const { isAuthenticated, status } = useAuth();
  // FRESH-F13: while the session check is in flight, show a neutral
  // placeholder instead of flashing sign-in/register CTAs at a user
  // who is about to be recognized as authenticated.
  const authPending = status === "loading";
  const { t } = useLocale();
  // Desktop download section: the link comes from
  // NEXT_PUBLIC_DESKTOP_DOWNLOAD_URL and is unset until the user
  // publishes an installer, so the section renders a disabled
  // "coming soon" state by default. Inside the desktop app itself the
  // section is hidden (checked after mount to avoid hydration drift).
  const downloadUrl = desktopDownloadUrl();
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  const cards = [
    { title: t("landing.freeTitle"), body: t("landing.freeBody") },
    { title: t("landing.imageTitle"), body: t("landing.imageBody") },
    { title: t("landing.sampleTitle"), body: t("landing.sampleBody") },
    { title: t("landing.limitsTitle"), body: t("landing.limitsBody") },
  ];
  return (
    <div className="landing">
      <header className="landing-header">
        <BrandMark />
        <nav aria-label={t("landing.navLabel")}>
          <LanguageSwitcher compact />
          {onDesktop ? (
            <Link className="button button-primary" href="/workspace">{t("landing.openWorkspace")}</Link>
          ) : authPending ? (
            <span className="button button-primary" aria-busy="true" aria-live="polite">{t("landing.checkingSession")}</span>
          ) : isAuthenticated ? (
            <Link className="button button-primary" href="/workspace">{t("landing.openWorkspace")}</Link>
          ) : (
            <>
              <Link className="button button-ghost" href="/login">{t("landing.signIn")}</Link>
              <Link className="button button-primary" href="/register">{t("landing.start")}</Link>
            </>
          )}
        </nav>
      </header>
      <main className="landing-main">
        <section className="landing-hero">
          <div>
            <p className="section-overline">{t("landing.eyebrow")}</p>
            <h1>{t("landing.title")}</h1>
            <p className="landing-lede">{t("landing.description")}</p>
            <div className="landing-actions">
              {onDesktop ? (
                <Link className="button button-primary" href="/workspace">{t("landing.openWorkspace")}</Link>
              ) : authPending ? (
                <span className="button button-primary" aria-busy="true" aria-live="polite">{t("landing.checkingSession")}</span>
              ) : isAuthenticated ? (
                <Link className="button button-primary" href="/workspace">{t("landing.openWorkspace")}</Link>
              ) : (
                <>
                  <Link className="button button-primary" href="/register">{t("landing.start")}</Link>
                  <Link className="button button-outline" href="/login">{t("landing.signIn")}</Link>
                </>
              )}
            </div>
            <p className="landing-note">
              <Link href="/terms">Beta terms</Link> · <Link href="/privacy">Privacy</Link> ·{" "}
              <Link href="/support">Support</Link>
            </p>
          </div>
          <div className="landing-hero-image">
            <MelyronRobotVideo variant="hero" />
          </div>
        </section>
        <section className="landing-cards" aria-label={t("landing.featuresLabel")}>
          {cards.map((card) => (
            <article key={card.title} className="card landing-card">
              <h2>{card.title}</h2>
              <p>{card.body}</p>
            </article>
          ))}
        </section>
        {!onDesktop && (
          <section className="landing-desktop" data-hide-on-desktop aria-label={t("landing.desktopTitle")}>
            <div>
              <h2>{t("landing.desktopTitle")}</h2>
              <p>{t("landing.desktopBody")}</p>
            </div>
            {downloadUrl ? (
              <a className="button button-primary" href={downloadUrl}>
                {t("landing.desktopDownload")}
              </a>
            ) : (
              <span className="button button-outline" aria-disabled="true">
                {t("landing.desktopUnavailable")}
              </span>
            )}
          </section>
        )}
      </main>
      <footer className="landing-footer">
        <span>Melyron · From Data to Intelligence</span>
        <span>
          <Link href="/terms">Terms</Link> · <Link href="/privacy">Privacy</Link> ·{" "}
          <Link href="/support">Support &amp; feedback</Link>
        </span>
      </footer>
    </div>
  );
}
