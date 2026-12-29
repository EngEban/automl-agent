"use client";

// PUX-05: a public landing page instead of an instant redirect, so a
// Beta visitor learns what Melyron is, that the free path needs no AI
// key, and what V1 does not do — before creating an account.
import Link from "next/link";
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
          {authPending ? (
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
              {authPending ? (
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
