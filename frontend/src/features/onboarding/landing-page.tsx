"use client";

// PUX-05: a public landing page instead of an instant redirect, so a
// Beta visitor learns what Melyron is, that the free path needs no AI
// key, and what V1 does not do — before creating an account.
import Image from "next/image";
import Link from "next/link";
import { BrandMark } from "@/components/shared/brand-mark";
import { useAuth } from "@/features/auth/auth-provider";
import { LanguageSwitcher, useLocale } from "@/features/i18n/locale-provider";

export function LandingPage() {
  const { isAuthenticated } = useAuth();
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
        <nav aria-label="Landing">
          <LanguageSwitcher compact />
          {isAuthenticated ? (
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
              {isAuthenticated ? (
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
          <Image
            src="/images/automl-agent-illustrations/01-hero-ai-agent.webp"
            width={815}
            height={306}
            sizes="(max-width: 900px) 100vw, 560px"
            alt=""
            aria-hidden="true"
            priority
            className="landing-hero-image"
          />
        </section>
        <section className="landing-cards" aria-label="What Melyron does">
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
