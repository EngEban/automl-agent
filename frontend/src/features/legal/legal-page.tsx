"use client";

// PUX-08: Beta legal/support surface. This text describes the
// product's actual current behaviour and is marked as a Beta draft:
// final legal wording, the operator's identity, and a support address
// are product/legal decisions for the owner before public launch.
import Link from "next/link";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { BrandMark } from "@/components/shared/brand-mark";
import { LanguageSwitcher } from "@/features/i18n/locale-provider";
import { APP_RELEASE_LABEL } from "@/lib/app-version";
import { validSupportEmail } from "@/lib/validation";
import { isDesktopRuntime, openExternalUrl } from "@/lib/runtime";

function LegalShell({ title, children }: { title: string; children: React.ReactNode }) {
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  return (
    <div className="landing legal-shell">
      <header className="landing-header">
        <Link href="/"><BrandMark /></Link>
        <nav aria-label="Legal">
          <LanguageSwitcher compact />
          <Link className="button button-ghost" href="/terms">Terms</Link>
          <Link className="button button-ghost" href="/privacy">Privacy</Link>
          <Link className="button button-ghost" href="/support">Support</Link>
        </nav>
      </header>
      <main className="legal-main">
        <p className="section-overline">{APP_RELEASE_LABEL}</p>
        <h1>{title}</h1>
        <p className="legal-draft" role="note">
          Beta draft: this page describes how Melyron actually behaves today.
          Final legal wording and the operator&apos;s contact details will be
          confirmed before public launch.
        </p>
        {children}
      </main>
      <footer className="landing-footer">
        <span>{APP_RELEASE_LABEL}</span>
        <span><Link href="/">Home</Link>{!onDesktop && <> · <Link href="/login">Sign in</Link></>}</span>
      </footer>
    </div>
  );
}

export function TermsPage() {
  return (
    <LegalShell title="Beta terms">
      <h2>What Melyron is</h2>
      <p>
        Melyron is a private-Beta AutoML workspace for tabular data and image
        classification. Standard AutoML and image training run without an AI
        provider; the optional Agent and AI planning use a provider account
        and API key that you supply, under that provider&apos;s terms and pricing.
      </p>
      <h2>Beta limits</h2>
      <ul>
        <li>Registration may be open, invite-only, or closed; the register page shows the current state.</li>
        <li>Per-account caps apply to datasets, storage, and concurrent runs; the Datasets page shows your quota.</li>
        <li>Image regression and Vision Transformers are not part of V1.</li>
        <li>Features may change or be removed during Beta, and results should be reviewed before real decisions.</li>
      </ul>
      <h2>Your data and models</h2>
      <p>
        You keep ownership of datasets you upload and models you train.
        Only upload data you have the right to use. Do not upload secrets,
        credentials, or other people&apos;s personal data without a lawful basis.
      </p>
      <h2>Account closure and deletion</h2>
      <p>
        Deactivating your account signs out all sessions and removes stored
        provider credentials, but datasets, runs, models, and files are
        retained — deactivation is not deletion. Permanent deletion is not
        self-service yet; contact support (see the Support page) to request
        it, and it will be handled manually during Beta.
      </p>
      <h2>Acceptable use</h2>
      <p>
        No abuse of shared infrastructure, no attempts to access other
        accounts&apos; data, and no use that violates applicable law or your
        AI provider&apos;s policies.
      </p>
    </LegalShell>
  );
}

export function PrivacyPage() {
  return (
    <LegalShell title="Privacy notice">
      <h2>What we store</h2>
      <ul>
        <li>Account email and a hashed password (or your Google subject identifier if you use Google sign-in).</li>
        <li>Datasets, images, runs, models, reports, and chat history you create in your workspace.</li>
        <li>AI provider profiles you configure; provider API keys are stored encrypted and never shown back.</li>
        <li>Operational logs needed to run and secure the service, including request identifiers shown in error support references.</li>
      </ul>
      <h2>What leaves Melyron</h2>
      <p>
        Standard AutoML and image training do not send your data to an AI
        provider. When you use the Agent or AI planning, the relevant
        request, dataset column names/types, and conversation are sent to
        the provider you configured, under their privacy terms. Imports from
        Kaggle, UCI, or a public URL fetch from those sources at your request.
      </p>
      <h2>Cookies and storage</h2>
      <p>
        Sign-in uses secure session cookies. Theme and language preferences
        are kept in your browser&apos;s local storage. Fonts are served from
        Melyron&apos;s own origin, not a third-party CDN.
      </p>
      <h2>Retention and deletion</h2>
      <p>
        Your workspace data is kept until you delete datasets or request
        account deletion. Deactivation retains data (see Terms). Permanent
        deletion is handled manually via support during Beta; export your
        account data first from Account &amp; Security if you need a copy.
      </p>
      <h2>Your choices</h2>
      <p>
        You can export account metadata, revoke sessions, remove provider
        credentials, and delete datasets from inside the product. For
        anything else, use the Support page.
      </p>
    </LegalShell>
  );
}

export function SupportPage() {
  const [message, setMessage] = useState("");
  // FE-21: explicit copy outcome with feedback and reset, instead of
  // a boolean that silently stayed false when the clipboard failed.
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");
  const copyTimer = useRef<number | null>(null);
  // FE-27: only a validated plain address may reach the mailto URL.
  const supportEmail = validSupportEmail(process.env.NEXT_PUBLIC_SUPPORT_EMAIL);
  useEffect(() => () => {
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
  }, []);
  function scheduleCopyReset() {
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
    copyTimer.current = window.setTimeout(() => setCopyState("idle"), 4000);
  }
  async function copyReport(report: string) {
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText(report);
      setCopyState("copied");
    } catch {
      setCopyState("failed");
    }
    scheduleCopyReset();
  }
  const report = [
    `Melyron feedback (${APP_RELEASE_LABEL})`,
    "",
    message.trim() || "(describe the problem or idea)",
    "",
    "If an error showed a support reference, paste it here:",
  ].join("\n");
  return (
    <LegalShell title="Support & feedback">
      <p>
        Tell us what broke or what would help. Include the support reference
        shown under an error when there is one — it identifies the exact
        request without exposing your data.
      </p>
      <label className="field-label" htmlFor="feedback-message">Your message</label>
      <textarea
        id="feedback-message"
        className="input legal-feedback"
        rows={7}
        maxLength={4000}
        value={message}
        onChange={(event) => { setMessage(event.currentTarget.value); setCopyState("idle"); }}
        placeholder="What happened? What did you expect? Which dataset or run was involved?"
      />
      <div className="landing-actions">
        <button
          type="button"
          className="button button-primary"
          onClick={() => { void copyReport(report); }}
        >
          {copyState === "copied" ? "Copied — send it to support" : "Copy feedback report"}
        </button>
        {supportEmail && (
          <a
            className="button button-outline"
            href={`mailto:${encodeURIComponent(supportEmail).replace("%40", "@")}?subject=${encodeURIComponent("Melyron Beta feedback")}&body=${encodeURIComponent(report)}`}
            onClick={(event) => {
              // Inside the desktop WebView a mailto anchor goes
              // nowhere; hand it to the OS via the shell opener.
              if (!isDesktopRuntime()) return;
              event.preventDefault();
              void openExternalUrl(event.currentTarget.href);
            }}
          >
            Email support
          </a>
        )}
      </div>
      {copyState === "failed" && (
        <p className="legal-draft" role="alert">
          Copying failed — your browser blocked clipboard access. Select
          your message above and copy it manually, or use Email support
          if it is shown.
        </p>
      )}
      {copyState === "copied" && (
        <p className="legal-draft" role="status">Feedback report copied to your clipboard.</p>
      )}
      {!supportEmail && (
        <p className="legal-draft">
          A public support address is not configured yet in this deployment;
          copy the report and send it through the channel that invited you
          to the Beta.
        </p>
      )}
      <h2>Before you write</h2>
      <ul>
        <li>Registration closed or invite-only? The register page shows the current Beta gate.</li>
        <li>Agent unavailable? It needs your own AI provider; Standard AutoML training works without one.</li>
        <li>Deleting your account permanently is manual during Beta — say so explicitly in your message.</li>
      </ul>
    </LegalShell>
  );
}
