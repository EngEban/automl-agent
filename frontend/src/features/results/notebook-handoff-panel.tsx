"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { FormEvent } from "react";
import { ArrowUpRight, Download, KeyRound, Link2, ShieldCheck, Unlink } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { TextInput } from "@/components/ui/form-controls";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import {
  connectGoogleDrive,
  connectKaggle,
  disconnectGoogleDrive,
  disconnectKaggle,
  getNotebookHandoffStatus,
  openNotebookInProvider,
} from "@/features/results/notebook-handoff-api";
import {
  GOOGLE_CONNECT_EXPLANATION,
  KAGGLE_CONNECT_STEPS,
  KAGGLE_SETTINGS_URL,
  KAGGLE_TOKEN_WARNING,
  NOTEBOOK_DATASET_NOTICE,
  NOTEBOOK_HANDOFF_PROVIDERS,
  isSafeNotebookHandoffUrl,
  notebookHandoffCallbackMessage,
  notebookHandoffCallbackResult,
  notebookHandoffConnectedMessage,
  notebookHandoffDisconnectedMessage,
  notebookHandoffErrorCode,
  notebookHandoffErrorMessage,
  notebookHandoffOpenedMessage,
  notebookOpenAction,
  providerStatus,
  type NotebookHandoffErrorCode,
  type NotebookHandoffProvider,
  type NotebookHandoffStatus,
} from "@/features/results/notebook-handoff-state";
import { notebookExportLabel } from "@/features/results/notebook-export-state";
import { isDesktopRuntime, openExternalUrl } from "@/lib/runtime";

interface HandoffNotice {
  tone: "success" | "warning" | "error" | "info";
  title: string;
  message: string;
  link?: { href: string; label: string };
}

interface NotebookHandoffPanelProps {
  accessToken: string;
  sessionId: string;
  runId: string;
  /** Current download key from the results page ("" when idle). */
  downloadingArtifact: string;
  onUnauthorized: () => void;
  onDownloadNotebook: () => void;
  onManualUpload: (provider: NotebookHandoffProvider) => void;
}

const PROVIDERS: NotebookHandoffProvider[] = ["colab", "kaggle"];
// Direct Colab opening needs a Google OAuth round-trip that cannot
// return into the desktop WebView, so desktop hides the direct
// Colab action/connection and keeps manual download-and-upload
// (saved to Downloads) plus direct Kaggle, which needs no redirect.
const DESKTOP_DIRECT_PROVIDERS: NotebookHandoffProvider[] = ["kaggle"];

export function NotebookHandoffPanel({
  accessToken,
  sessionId,
  runId,
  downloadingArtifact,
  onUnauthorized,
  onDownloadNotebook,
  onManualUpload,
}: NotebookHandoffPanelProps) {
  const [status, setStatus] = useState<NotebookHandoffStatus | null>(null);
  const [statusState, setStatusState] = useState<"loading" | "ready" | "error">("loading");
  // The panel only mounts after results load on the client, so reading the
  // Google OAuth return flag (?notebook_handoff=) in the initializer is safe
  // and shows the outcome immediately.
  const [notice, setNotice] = useState<HandoffNotice | null>(() => {
    if (typeof window === "undefined") return null;
    const callback = notebookHandoffCallbackResult(window.location.search);
    if (!callback) return null;
    return {
      tone: callback === "google_connected" ? "success" : "error",
      title: callback === "google_connected" ? "Google Drive connected" : "Google Drive not connected",
      message: notebookHandoffCallbackMessage(callback),
    };
  });
  const [busyAction, setBusyAction] = useState("");
  const [openPhase, setOpenPhase] = useState<"preparing" | "opening" | "">("");
  const [connectPanel, setConnectPanel] = useState<NotebookHandoffProvider | null>(null);
  const [kaggleUsername, setKaggleUsername] = useState("");
  const [kaggleToken, setKaggleToken] = useState("");
  const [kaggleFieldError, setKaggleFieldError] = useState("");
  const busyRef = useRef(false);
  const connectHeadingRef = useRef<HTMLHeadingElement | null>(null);

  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  const directProviders = onDesktop ? DESKTOP_DIRECT_PROVIDERS : PROVIDERS;
  const downloadBusy = Boolean(downloadingArtifact);
  const busy = Boolean(busyAction);

  const refreshStatus = useCallback(async (
    signal?: AbortSignal,
  ): Promise<NotebookHandoffStatus | null> => {
    if (!accessToken) {
      setStatusState("error");
      return null;
    }
    try {
      const next = await getNotebookHandoffStatus(accessToken, signal);
      setStatus(next);
      setStatusState("ready");
      return next;
    } catch (error) {
      if (isApiCancelled(error)) return null;
      if (error instanceof ApiError && error.status === 401) {
        onUnauthorized();
        return null;
      }
      setStatusState("error");
      return null;
    }
  }, [accessToken, onUnauthorized]);

  // Initial status load; strip the one-time ?notebook_handoff= Google OAuth
  // return flag (already surfaced via the notice initializer above).
  useEffect(() => {
    const controller = new AbortController();
    if (notebookHandoffCallbackResult(window.location.search)) {
      const url = new URL(window.location.href);
      url.searchParams.delete("notebook_handoff");
      window.history.replaceState(
        window.history.state,
        "",
        `${url.pathname}${url.search}${url.hash}`,
      );
    }
    if (!accessToken) return () => controller.abort();
    getNotebookHandoffStatus(accessToken, controller.signal)
      .then((next) => {
        setStatus(next);
        setStatusState("ready");
      })
      .catch((error: unknown) => {
        if (isApiCancelled(error)) return;
        if (error instanceof ApiError && error.status === 401) {
          onUnauthorized();
          return;
        }
        setStatusState("error");
      });
    return () => controller.abort();
  }, [accessToken, onUnauthorized]);

  useEffect(() => {
    if (connectPanel) connectHeadingRef.current?.focus();
  }, [connectPanel]);

  const patchStatus = useCallback((
    provider: NotebookHandoffProvider,
    patch: Partial<{ configured: boolean; connected: boolean; account: string | null }>,
  ) => {
    setStatus((current) => {
      if (!current) return current;
      if (provider === "colab") {
        return {
          ...current,
          googleDrive: {
            configured: patch.configured ?? current.googleDrive.configured,
            connected: patch.connected ?? current.googleDrive.connected,
            accountHint: patch.account !== undefined ? patch.account : current.googleDrive.accountHint,
          },
        };
      }
      return {
        ...current,
        kaggle: {
          configured: patch.configured ?? current.kaggle.configured,
          connected: patch.connected ?? current.kaggle.connected,
          username: patch.account !== undefined ? patch.account : current.kaggle.username,
        },
      };
    });
    setStatusState("ready");
  }, []);

  const reportError = useCallback((
    error: unknown,
    provider: NotebookHandoffProvider,
    title: string,
  ): NotebookHandoffErrorCode | null => {
    if (isApiCancelled(error)) return null;
    if (error instanceof ApiError && error.status === 401) {
      onUnauthorized();
      return null;
    }
    const code = error instanceof ApiError ? notebookHandoffErrorCode(error.body) : null;
    if (code === "not_configured") {
      patchStatus(provider, { configured: false, connected: false, account: null });
      setConnectPanel(null);
    } else if (code === "not_connected" || code === "provider_auth_expired") {
      patchStatus(provider, { connected: false, account: null });
      setConnectPanel(provider);
    }
    setNotice({
      tone: code === "not_configured" || code === "not_connected" ? "warning" : "error",
      title,
      message: notebookHandoffErrorMessage(code, provider),
    });
    return code;
  }, [onUnauthorized, patchStatus]);

  /** Open via the backend; `tab` was pre-opened synchronously when possible. */
  const performOpen = useCallback(async (
    provider: NotebookHandoffProvider,
    tab: Window | null,
  ) => {
    const label = NOTEBOOK_HANDOFF_PROVIDERS[provider].label;
    setBusyAction(`open:${provider}`);
    setOpenPhase("preparing");
    setNotice({
      tone: "info",
      title: `Preparing notebook for ${label}`,
      message: `Preparing your notebook and sending it to ${label}…`,
    });
    try {
      const result = await openNotebookInProvider(accessToken, sessionId, runId, provider);
      if (!isSafeNotebookHandoffUrl(result.url, provider)) {
        throw new Error("Notebook handoff returned an unusable URL.");
      }
      setOpenPhase("opening");
      let opened: boolean;
      if (isDesktopRuntime()) {
        // No tabs inside the desktop WebView: hand the URL to the
        // user's real browser through the shell opener.
        opened = await openExternalUrl(result.url);
      } else if (tab && !tab.closed) {
        tab.location.replace(result.url);
        opened = true;
      } else {
        opened = await openExternalUrl(result.url);
      }
      setNotice({
        tone: "success",
        title: `Opened in ${label}`,
        message: opened
          ? notebookHandoffOpenedMessage(provider, result.reused)
          : `Your notebook is ready in ${label}, but it could not be opened automatically. Use the link below to open it. Your dataset was not transferred automatically — upload or attach it inside ${label}.`,
        link: { href: result.url, label: `Open your notebook in ${label}` },
      });
    } catch (error) {
      if (tab && !tab.closed) tab.close();
      setOpenPhase("");
      reportError(error, provider, `Could not open in ${label}`);
    } finally {
      setBusyAction("");
      setOpenPhase("");
    }
  }, [accessToken, reportError, runId, sessionId]);

  async function handleOpen(provider: NotebookHandoffProvider) {
    if (busyRef.current || downloadBusy) return;
    const label = NOTEBOOK_HANDOFF_PROVIDERS[provider].label;
    const action = notebookOpenAction(status, provider);
    if (action === "connect") {
      setNotice(null);
      setConnectPanel(provider);
      return;
    }
    if (action === "not_configured") {
      setConnectPanel(null);
      setNotice({
        tone: "warning",
        title: `Direct opening in ${label} unavailable`,
        message: notebookHandoffErrorMessage("not_configured", provider),
      });
      return;
    }
    busyRef.current = true;
    try {
      if (action === "open") {
        // Open the tab synchronously with the click so popup blockers allow
        // it, then point it at the provider URL once the backend responds.
        const tab = isDesktopRuntime() ? null : window.open("about:blank", "_blank");
        if (tab) tab.opener = null;
        await performOpen(provider, tab);
        return;
      }
      // Status unknown (still loading or the status check failed): re-check,
      // then follow the same decision. The tab cannot be pre-opened here, so
      // performOpen falls back to a link in the success notice if blocked.
      setBusyAction(`open:${provider}`);
      setOpenPhase("preparing");
      const fresh = await refreshStatus();
      setBusyAction("");
      setOpenPhase("");
      if (!fresh) {
        setNotice({
          tone: "error",
          title: `Could not open in ${label}`,
          message: `Your ${NOTEBOOK_HANDOFF_PROVIDERS[provider].accountLabel} connection could not be checked. Try again, or download the notebook and upload it manually.`,
        });
        return;
      }
      const nextAction = notebookOpenAction(fresh, provider);
      if (nextAction === "open") {
        await performOpen(provider, null);
      } else if (nextAction === "connect") {
        setNotice(null);
        setConnectPanel(provider);
      } else {
        setNotice({
          tone: "warning",
          title: `Direct opening in ${label} unavailable`,
          message: notebookHandoffErrorMessage("not_configured", provider),
        });
      }
    } finally {
      busyRef.current = false;
    }
  }

  async function handleConnectGoogle() {
    if (busyRef.current || downloadBusy) return;
    busyRef.current = true;
    setBusyAction("connect:colab");
    setNotice({
      tone: "info",
      title: "Connecting Google Drive",
      message: "Redirecting you to Google to approve the connection…",
    });
    let redirecting = false;
    try {
      const returnTo = `${window.location.pathname}${window.location.search}`;
      const { authorization_url: authorizationUrl } = await connectGoogleDrive(
        accessToken,
        returnTo,
      );
      if (!isSafeNotebookHandoffUrl(authorizationUrl, "google-auth")) {
        throw new Error("Google authorization URL was not usable.");
      }
      redirecting = true;
      window.location.assign(authorizationUrl);
    } catch (error) {
      reportError(error, "colab", "Could not connect Google Drive");
    } finally {
      if (!redirecting) {
        setBusyAction("");
        busyRef.current = false;
      }
    }
  }

  async function handleConnectKaggle(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busyRef.current || downloadBusy) return;
    const username = kaggleUsername.trim();
    const token = kaggleToken.trim();
    // The token leaves component state as soon as it is submitted; it is
    // never rendered again.
    setKaggleToken("");
    if (!username || !token) {
      setKaggleFieldError("Enter both your Kaggle username and the token Kaggle showed you.");
      return;
    }
    setKaggleFieldError("");
    busyRef.current = true;
    setBusyAction("connect:kaggle");
    setNotice({
      tone: "info",
      title: "Connecting Kaggle",
      message: "Checking your Kaggle username and token…",
    });
    try {
      const result = await connectKaggle(accessToken, username, token);
      patchStatus("kaggle", {
        configured: result.configured,
        connected: result.connected,
        account: result.username || username,
      });
      setKaggleUsername("");
      setConnectPanel(null);
      setNotice({
        tone: "success",
        title: "Kaggle connected",
        message: `${notebookHandoffConnectedMessage("kaggle", result.username || username)} Opening your notebook…`,
      });
      // The user arrived here by choosing Open in Kaggle, so finish that
      // action now that the one-time connection is done.
      await performOpen("kaggle", null);
    } catch (error) {
      const code = reportError(error, "kaggle", "Could not connect Kaggle");
      if (code === "invalid_kaggle_token") {
        setKaggleFieldError(notebookHandoffErrorMessage(code, "kaggle"));
      }
    } finally {
      setBusyAction("");
      busyRef.current = false;
    }
  }

  async function handleDisconnect(provider: NotebookHandoffProvider) {
    if (busyRef.current || downloadBusy) return;
    busyRef.current = true;
    setBusyAction(`disconnect:${provider}`);
    try {
      if (provider === "colab") await disconnectGoogleDrive(accessToken);
      else await disconnectKaggle(accessToken);
      patchStatus(provider, { connected: false, account: null });
      if (connectPanel === provider) setConnectPanel(null);
      setNotice({
        tone: "success",
        title: `${NOTEBOOK_HANDOFF_PROVIDERS[provider].accountLabel} disconnected`,
        message: notebookHandoffDisconnectedMessage(provider),
      });
    } catch (error) {
      reportError(
        error,
        provider,
        `Could not disconnect ${NOTEBOOK_HANDOFF_PROVIDERS[provider].accountLabel}`,
      );
    } finally {
      setBusyAction("");
      busyRef.current = false;
    }
  }

  function openButtonLabel(provider: NotebookHandoffProvider): string {
    if (busyAction === `open:${provider}`) {
      return openPhase === "opening"
        ? `Opening in ${NOTEBOOK_HANDOFF_PROVIDERS[provider].label}…`
        : "Preparing notebook…";
    }
    return notebookExportLabel(provider);
  }

  return (
    <div className="notebook-handoff">
      <div className="results-overview-actions notebook-handoff-actions">
        <Button
          type="button"
          variant="outline"
          loading={downloadingArtifact === "notebook-export:download"}
          disabled={downloadBusy || busy}
          leadingIcon={<Download size={14} aria-hidden="true" />}
          onClick={onDownloadNotebook}
        >
          {notebookExportLabel("download")}
        </Button>
        {directProviders.map((provider) => (
          <Button
            key={provider}
            type="button"
            variant="primary"
            loading={busyAction === `open:${provider}`}
            disabled={downloadBusy || busy}
            leadingIcon={<ArrowUpRight size={14} aria-hidden="true" />}
            onClick={() => { void handleOpen(provider); }}
          >
            {openButtonLabel(provider)}
          </Button>
        ))}
      </div>

      {onDesktop && (
        <p className="notebook-handoff-status" role="note">
          Direct Open in Colab is not available in the desktop app, because
          Google sign-in cannot return here. Download the notebook instead —
          it is saved to your Downloads folder — then upload it in Colab
          manually below. Direct Open in Kaggle still works.
        </p>
      )}

      <div aria-live="polite">
        {notice && (
          <Alert tone={notice.tone} title={notice.title}>
            <span>{notice.message}</span>
            {notice.link && (
              <>
                {" "}
                <a
                  href={notice.link.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  onClick={(event) => {
                    if (!isDesktopRuntime()) return;
                    event.preventDefault();
                    void openExternalUrl(notice.link!.href);
                  }}
                >
                  {notice.link.label}
                </a>
              </>
            )}
          </Alert>
        )}
      </div>

      {statusState === "loading" && (
        <p className="notebook-handoff-status" role="status">
          Checking direct-open connections…
        </p>
      )}
      {statusState === "error" && (
        <div className="notebook-handoff-status-row">
          <p className="notebook-handoff-status">
            Direct-open connection status could not be checked. Download Notebook and manual
            upload still work.
          </p>
          <Button
            type="button"
            variant="ghost"
            size="compact"
            disabled={busy}
            onClick={() => { void refreshStatus(); }}
          >
            Retry
          </Button>
        </div>
      )}
      {statusState === "ready" && status && (
        <ul className="notebook-handoff-connections">
          {directProviders.map((provider) => {
            const current = providerStatus(status, provider);
            const { label, accountLabel } = NOTEBOOK_HANDOFF_PROVIDERS[provider];
            return (
              <li key={provider}>
                <span className={current.connected ? "notebook-handoff-connected" : undefined}>
                  {current.connected
                    ? notebookHandoffConnectedMessage(provider, current.account)
                    : current.configured
                      ? `${accountLabel} not connected — ${notebookExportLabel(provider)} guides you through connecting once.`
                      : `Direct opening in ${label} is not enabled on this server yet.`}
                </span>
                {current.connected && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="compact"
                    loading={busyAction === `disconnect:${provider}`}
                    disabled={downloadBusy || busy}
                    leadingIcon={<Unlink size={13} aria-hidden="true" />}
                    aria-label={`Disconnect ${accountLabel}`}
                    onClick={() => { void handleDisconnect(provider); }}
                  >
                    Disconnect
                  </Button>
                )}
              </li>
            );
          })}
        </ul>
      )}

      {!onDesktop && connectPanel === "colab" && (
        <section className="notebook-handoff-connect" aria-labelledby="notebook-handoff-connect-colab">
          <h3 id="notebook-handoff-connect-colab" ref={connectHeadingRef} tabIndex={-1}>
            <ShieldCheck size={16} aria-hidden="true" /> Connect Google Drive once
          </h3>
          <p>{GOOGLE_CONNECT_EXPLANATION}</p>
          <div className="notebook-handoff-connect-actions">
            <Button
              type="button"
              variant="primary"
              loading={busyAction === "connect:colab"}
              disabled={downloadBusy || busy}
              leadingIcon={<Link2 size={14} aria-hidden="true" />}
              onClick={() => { void handleConnectGoogle(); }}
            >
              Connect Google Drive
            </Button>
            <Button
              type="button"
              variant="ghost"
              disabled={busy}
              onClick={() => setConnectPanel(null)}
            >
              Not now
            </Button>
          </div>
        </section>
      )}

      {connectPanel === "kaggle" && (
        <section className="notebook-handoff-connect" aria-labelledby="notebook-handoff-connect-kaggle">
          <h3 id="notebook-handoff-connect-kaggle" ref={connectHeadingRef} tabIndex={-1}>
            <KeyRound size={16} aria-hidden="true" /> Connect Kaggle once
          </h3>
          <ol className="notebook-handoff-steps">
            {KAGGLE_CONNECT_STEPS.map((step) => <li key={step}>{step}</li>)}
          </ol>
          <a
            className="button button-outline notebook-handoff-settings-link"
            href={KAGGLE_SETTINGS_URL}
            target="_blank"
            rel="noopener noreferrer"
            onClick={(event) => {
              if (!isDesktopRuntime()) return;
              event.preventDefault();
              void openExternalUrl(KAGGLE_SETTINGS_URL);
            }}
          >
            <span>Open Kaggle account settings</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </a>
          <form className="notebook-handoff-form" onSubmit={(event) => { void handleConnectKaggle(event); }}>
            <TextInput
              label="Kaggle username"
              value={kaggleUsername}
              autoComplete="off"
              autoCapitalize="none"
              spellCheck={false}
              disabled={busy}
              onChange={(event) => setKaggleUsername(event.target.value)}
            />
            <TextInput
              label="Kaggle API token"
              type="password"
              value={kaggleToken}
              autoComplete="off"
              autoCapitalize="none"
              spellCheck={false}
              disabled={busy}
              error={kaggleFieldError || undefined}
              hint="Paste the long token key from Kaggle. It is sent once, stored encrypted, and never shown again."
              onChange={(event) => setKaggleToken(event.target.value)}
            />
            <p className="notebook-handoff-warning" role="note">{KAGGLE_TOKEN_WARNING}</p>
            <div className="notebook-handoff-connect-actions">
              <Button
                type="submit"
                variant="primary"
                loading={busyAction === "connect:kaggle"}
                disabled={downloadBusy || busy}
                leadingIcon={<Link2 size={14} aria-hidden="true" />}
              >
                Connect Kaggle
              </Button>
              <Button
                type="button"
                variant="ghost"
                disabled={busy}
                onClick={() => { setKaggleToken(""); setConnectPanel(null); }}
              >
                Not now
              </Button>
            </div>
          </form>
        </section>
      )}

      <div className="notebook-handoff-manual">
        <span>Prefer not to connect an account?</span>
        {PROVIDERS.map((provider) => (
          <Button
            key={provider}
            type="button"
            variant="ghost"
            size="compact"
            loading={downloadingArtifact === `notebook-export:${provider}`}
            disabled={downloadBusy || busy}
            aria-label={`Download and upload manually to ${NOTEBOOK_HANDOFF_PROVIDERS[provider].label}`}
            onClick={() => onManualUpload(provider)}
          >
            Download and upload manually ({NOTEBOOK_HANDOFF_PROVIDERS[provider].label})
          </Button>
        ))}
      </div>
      <p className="notebook-handoff-dataset">{NOTEBOOK_DATASET_NOTICE}</p>
    </div>
  );
}
