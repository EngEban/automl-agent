"use client";

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import type { FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { PasswordInput, TextInput } from "@/components/ui/form-controls";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { accountErrorMessage, validatePasswordChange } from "./account-form-state";
import {
  changeAccountPassword,
  deactivateAccount,
  downloadAccountExport,
  getAccountProfile,
  listAccountSessions,
  revokeAccountSession,
  revokeOtherAccountSessions,
  updateAccountProfile,
} from "./account-api";
import type { AccountProfile, AccountSession } from "./account-api";
import styles from "./account-settings-page.module.css";
import { validateEmailField } from "@/lib/validation";
import { shortId } from "@/lib/shared";
import { saveBlobAsDownload } from "@/lib/download";
import { dateTimeLabel } from "../../lib/shared.ts";
import { ApiError } from "@/lib/api/errors";
import { isDesktopRuntime } from "@/lib/runtime";

type Notice = { tone: "success" | "error" | "warning" | "info"; title: string; message: string };

const dateLabel = dateTimeLabel;

export function AccountSettingsPage() {
  const router = useRouter();
  // Desktop has no account credentials to manage (auto local
  // session); send direct visits back to the workspace.
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  useEffect(() => {
    if (isDesktopRuntime()) router.replace("/workspace");
  }, [router]);
  const { accessToken, user, replaceUser, confirmAccountDeactivated } = useAuth();
  const [profile, setProfile] = useState<AccountProfile | null>(null);
  const [sessions, setSessions] = useState<AccountSession[]>([]);
  const [loadError, setLoadError] = useState("");
  const [reloadKey, setReloadKey] = useState(0);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [email, setEmail] = useState("");
  const [profilePassword, setProfilePassword] = useState("");
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [deactivationPassword, setDeactivationPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  const reloadSessions = useCallback(async (token: string, signal?: AbortSignal) => {
    const result = await listAccountSessions(token, signal);
    setSessions(result);
  }, []);

  useEffect(() => {
    if (!accessToken || isDesktopRuntime()) return;
    const controller = new AbortController();
    Promise.all([
      getAccountProfile(accessToken, controller.signal),
      listAccountSessions(accessToken, controller.signal),
    ]).then(([currentProfile, currentSessions]) => {
      setLoadError("");
      setProfile(currentProfile);
      setEmail(currentProfile.email);
      setSessions(currentSessions);
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setLoadError(accountErrorMessage(error));
    });
    return () => controller.abort();
  }, [accessToken, reloadKey]);

  async function submitProfile(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken) return;
    const emailError = validateEmailField(email);
    if (emailError) {
      setNotice({ tone: "error", title: "Check the email address", message: emailError });
      return;
    }
    setPending("profile");
    setNotice(null);
    try {
      const updated = await updateAccountProfile(accessToken, email.trim(), profilePassword);
      setProfile(updated);
      if (user) replaceUser({ ...user, email: updated.email });
      setProfilePassword("");
      setNotice(updated.pending_email
        ? { tone: "success", title: "Confirm your new email", message: `We sent a confirmation link to ${updated.pending_email}. Your current email stays active until you confirm.` }
        : { tone: "success", title: "Email updated", message: "Your account email was updated." });
    } catch (error) {
      if (error instanceof ApiError) setFieldErrors(error.fieldErrorMap());
      setNotice({ tone: "error", title: "Could not update email", message: accountErrorMessage(error) });
    } finally {
      setPending(null);
    }
  }

  async function submitPassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken) return;
    const validation = validatePasswordChange(currentPassword, newPassword, confirmPassword);
    if (validation) {
      setNotice({ tone: "error", title: "Check the password", message: validation });
      return;
    }
    setPending("password");
    setNotice(null);
    try {
      const result = await changeAccountPassword(accessToken, currentPassword, newPassword);
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      try { await reloadSessions(accessToken); } catch { /* The password update is already confirmed by the server. */ }
      setNotice({ tone: "success", title: "Password updated", message: result.message });
    } catch (error) {
      if (error instanceof ApiError) setFieldErrors(error.fieldErrorMap());
      setNotice({ tone: "error", title: "Could not update password", message: accountErrorMessage(error) });
    } finally {
      setPending(null);
    }
  }

  async function revokeOne(session: AccountSession) {
    if (!accessToken || session.is_current) return;
    setPending(session.id);
    setNotice(null);
    try {
      await revokeAccountSession(accessToken, session.id);
      setSessions((current) => current.filter((item) => item.id !== session.id));
      setNotice({ tone: "success", title: "Session signed out", message: "That session can no longer refresh or use protected APIs." });
    } catch (error) {
      setNotice({ tone: "error", title: "Could not revoke session", message: accountErrorMessage(error) });
    } finally {
      setPending(null);
    }
  }

  async function revokeOthers() {
    if (!accessToken) return;
    setPending("revoke-others");
    setNotice(null);
    try {
      const result = await revokeOtherAccountSessions(accessToken);
      await reloadSessions(accessToken);
      setNotice({ tone: "success", title: "Other sessions signed out", message: `${result.revoked_count} session(s) were revoked. This session remains active.` });
    } catch (error) {
      setNotice({ tone: "error", title: "Could not revoke other sessions", message: accountErrorMessage(error) });
    } finally {
      setPending(null);
    }
  }

  async function exportData() {
    if (!accessToken) return;
    setPending("export");
    setNotice(null);
    try {
      const blob = await downloadAccountExport(accessToken);
      saveBlobAsDownload(blob, "melyron-account-data.json");
      setNotice({ tone: "success", title: "Export downloaded", message: "The JSON includes account, dataset, run, model, artifact, and provider-profile metadata. It does not contain dataset or artifact file contents." });
    } catch (error) {
      setNotice({ tone: "error", title: "Could not export account data", message: accountErrorMessage(error) });
    } finally {
      setPending(null);
    }
  }

  async function submitDeactivation(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken) return;
    if (confirmation !== "DEACTIVATE") {
      setNotice({ tone: "error", title: "Confirmation does not match", message: 'Type "DEACTIVATE" exactly to continue.' });
      return;
    }
    setPending("deactivate");
    setNotice(null);
    try {
      await deactivateAccount(accessToken, deactivationPassword, confirmation);
      confirmAccountDeactivated();
      router.replace("/login?deactivated=true");
    } catch (error) {
      setNotice({ tone: "error", title: "Could not deactivate account", message: accountErrorMessage(error) });
    } finally {
      setPending(null);
    }
  }

  // No flash on desktop: the route wrapper is hidden pre-hydration
  // (data-hide-on-desktop) and nothing renders here once hydrated.
  if (onDesktop) return null;
  return (
    <AppShell
      title="Account settings"
      eyebrow="ACCOUNT & SECURITY"
      description="Manage your account email, password, active sessions, and personal data."
      activeItem="Account & Security"
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Settings" }, { label: "Account" }]}
    >
      <div className={`account-settings-page ${styles.page}`} aria-busy={profile === null && !loadError}>
        <nav className="account-settings-nav" aria-label="Settings sections">
          <Link aria-current="page" href="/workspace/settings/account">Account & security</Link>
          <Link href="/workspace/settings/ai-providers">AI providers</Link>
        </nav>
        {notice && <Alert tone={notice.tone} title={notice.title}>{notice.message}</Alert>}
        {loadError && <Alert tone="error" title="Could not load account settings">{loadError}</Alert>}
        {loadError && <Button className={styles.retryButton} type="button" variant="outline" onClick={() => { setLoadError(""); setReloadKey((key) => key + 1); }}>Retry loading account settings</Button>}

        <Card>
          <CardHeader><CardTitle>Profile</CardTitle><CardDescription>Only the email address is editable in the current account model.</CardDescription></CardHeader>
          {profile ? (
            <>
              <p className="account-meta">Account reference <code title={profile.id}>{shortId(profile.id)}</code> · Created {dateLabel(profile.created_at)}</p>
              <form className="account-form" onSubmit={submitProfile}>
                <TextInput label="Email address" type="email" autoComplete="email" required value={email} error={fieldErrors.email ?? fieldErrors.new_email} onChange={(event) => setEmail(event.target.value)} />
                <PasswordInput label="Current password" autoComplete="current-password" required value={profilePassword} onChange={(event) => setProfilePassword(event.target.value)} hint="Required to confirm an email change. Google-linked email addresses cannot be changed here; Google-only accounts cannot re-authenticate with a password." />
                <Button type="submit" loading={pending === "profile"} disabled={!accessToken || Boolean(pending)}>Save email</Button>
              </form>
            </>
          ) : loadError ? (
            <p className={styles.unavailableMessage}>Profile details are unavailable until the account settings request succeeds.</p>
          ) : (
            <div className={styles.loadingState} role="status" aria-label="Loading account profile">
              <Skeleton /><Skeleton /><Skeleton />
            </div>
          )}
        </Card>

        <Card>
          <CardHeader><CardTitle>Password</CardTitle><CardDescription>Changing your password signs out every other active session. This session remains active.</CardDescription></CardHeader>
          <form className="account-form" onSubmit={submitPassword}>
            <PasswordInput label="Current password" autoComplete="current-password" required value={currentPassword} onChange={(event) => setCurrentPassword(event.target.value)} />
            <PasswordInput label="New password" autoComplete="new-password" minLength={8} required value={newPassword} error={fieldErrors.new_password} onChange={(event) => setNewPassword(event.target.value)} hint="At least 8 characters and at most 72 UTF-8 bytes." />
            <PasswordInput label="Confirm new password" autoComplete="new-password" required value={confirmPassword} onChange={(event) => setConfirmPassword(event.target.value)} />
            <Button type="submit" loading={pending === "password"} disabled={!accessToken || Boolean(pending)}>Update password</Button>
          </form>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Active sessions</CardTitle>
            <CardDescription>Review active sign-ins and revoke sessions you do not recognize. Raw tokens are never shown.</CardDescription>
          </CardHeader>
          <div className="account-session-list" aria-live="polite">
            {profile === null && !loadError ? (
              <div className={styles.loadingState} role="status" aria-label="Loading active sessions"><Skeleton /><Skeleton /></div>
            ) : sessions.map((session) => (
              <div className="account-session" key={session.id}>
                <div><strong>{session.is_current ? "This session" : "Active session"}</strong><span>Created {dateLabel(session.created_at)} · Last activity {dateLabel(session.last_activity_at)} · Expires {dateLabel(session.expires_at)}</span></div>
                {!session.is_current && <Button type="button" variant="outline" loading={pending === session.id} disabled={Boolean(pending)} onClick={() => void revokeOne(session)}>Sign out</Button>}
              </div>
            ))}
            {sessions.length === 0 && profile !== null && !loadError && <p>No active sessions found.</p>}
          </div>
          <Button type="button" variant="secondary" loading={pending === "revoke-others"} disabled={!accessToken || Boolean(pending) || sessions.filter((session) => !session.is_current).length === 0} onClick={() => void revokeOthers()}>Sign out other sessions</Button>
        </Card>

        <Card>
          <CardHeader><CardTitle>Export your data</CardTitle><CardDescription>Download a JSON export scoped to your account ownership.</CardDescription></CardHeader>
          <p className="account-scope-note">Includes account, dataset and source metadata, run statuses, registered model metadata, artifact availability, and AI provider profile metadata. It excludes raw datasets, model/report files, chat history, push tokens, credentials, and filesystem paths.</p>
          <Button type="button" variant="outline" loading={pending === "export"} disabled={!accessToken || Boolean(pending)} onClick={() => void exportData()}>Download metadata export</Button>
        </Card>

        <Card className="account-deactivation-card">
          <CardHeader><CardTitle>Deactivate account</CardTitle><CardDescription>This signs out all sessions, removes stored provider credentials and assignments, and prevents further sign-in.</CardDescription></CardHeader>
          <div className="account-retention-note"><strong>Your data is retained.</strong> Datasets, analysis history, registered models, reports, and stored files are not deleted or purged by deactivation. External provider keys remain active with their providers. Permanent deletion and storage cleanup are not currently supported.</div>
          <form className="account-form" onSubmit={submitDeactivation}>
            <PasswordInput label="Current password" autoComplete="current-password" value={deactivationPassword} onChange={(event) => setDeactivationPassword(event.target.value)} hint="Leave blank if you sign in with Google and have no password." />
            <TextInput label={'Type "DEACTIVATE" to confirm'} required value={confirmation} onChange={(event) => setConfirmation(event.target.value)} autoComplete="off" />
            <Button type="submit" variant="destructive" loading={pending === "deactivate"} disabled={!accessToken || Boolean(pending)}>Deactivate account</Button>
          </form>
        </Card>
      </div>
    </AppShell>
  );
}
