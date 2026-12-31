"use client";

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { currentLocale, formatDate } from "../../i18n/locale.ts";
import type { FormEvent } from "react";
import Link from "next/link";
import {
  Check, Cloud, Cpu, KeyRound, Pencil, Plus, RefreshCw, ShieldCheck,
  Trash2, Unplug,
} from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { Modal } from "@/components/ui/modal";
import { useAuth } from "@/features/auth/auth-provider";
import { ApiError } from "@/lib/api/client";
import { providerErrorMessage } from "./provider-error-message";
import {
  createProviderProfile,
  deleteProviderProfile,
  getProviderCatalog,
  listProviderAssignments,
  listProviderProfiles,
  removeProviderCredential,
  replaceProviderCredential,
  setProviderAssignment,
  testProviderConnection,
  updateProviderProfile,
} from "./api";
import type {
  CapabilityState,
  ProviderAssignment,
  ProviderCatalogEntry,
  ProviderConnectionTest,
  ProviderProfile,
  ProviderProfileCreate,
  ProviderProfileUpdate,
  SettingsNotice,
} from "./types";
import styles from "./ai-provider-settings-page.module.css";
import { desktopAwareSessionMessage, isDesktopRuntime } from "@/lib/runtime";

interface SettingsData {
  catalog: ProviderCatalogEntry[];
  profiles: ProviderProfile[];
  assignments: ProviderAssignment[];
}

type ProfileDraft = ProviderProfileCreate;

type Confirmation =
  | { kind: "delete-profile"; profile: ProviderProfile }
  | { kind: "remove-credential"; profile: ProviderProfile };

const CAPABILITY_LABEL: Record<string, string> = {
  chat_completion: "Chat",
  tool_calling: "Tool calling",
  structured_output: "Structured output",
  json_schema: "JSON schema",
  streaming: "Streaming",
};

const CONFIGURATION_LABEL: Record<string, string> = {
  temperature: "Temperature",
  max_tokens: "Maximum tokens",
  top_p: "Top P",
  frequency_penalty: "Frequency penalty",
  presence_penalty: "Presence penalty",
};

function capabilityText(value: CapabilityState | undefined): string {
  if (value === "supported") return "Supported";
  if (value === "unsupported") return "Unsupported";
  return "Unknown · not tested";
}

function capabilityTone(value: CapabilityState | undefined): "green" | "red" | "amber" {
  if (value === "supported") return "green";
  if (value === "unsupported") return "red";
  return "amber";
}

function sameConfiguration(left: Record<string, number | boolean>, right: Record<string, number | boolean>): boolean {
  const stableEntries = (value: Record<string, number | boolean>) =>
    Object.entries(value).sort(([leftKey], [rightKey]) => leftKey.localeCompare(rightKey));
  return JSON.stringify(stableEntries(left)) === JSON.stringify(stableEntries(right));
}

function noticeForError(error: unknown): SettingsNotice {
  const expired = error instanceof Error && "status" in error && error.status === 401;
  return {
    tone: "error",
    title: expired ? (isDesktopRuntime() ? "Local session unavailable" : "Sign-in required") : "Could not complete the request",
    message: providerErrorMessage(error),
    sessionExpired: expired,
  };
}

function displayDate(value: string | null): string {
  if (!value) return "Not tested yet";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Not available";
  return formatDate(currentLocale(), date, { dateStyle: "medium", timeStyle: "short" });
}

function SessionNotice({ notice }: { notice: SettingsNotice }) {
  return (
    <div className="provider-notice">
      <Alert tone={notice.tone} title={notice.title}>{notice.message}</Alert>
      {notice.sessionExpired && !isDesktopRuntime() && <Link className="provider-signin-link" href="/login">Go to sign in</Link>}
    </div>
  );
}

async function loadSettingsData(token: string, signal?: AbortSignal): Promise<SettingsData> {
  const [catalog, profiles, assignments] = await Promise.all([
    getProviderCatalog(token, signal),
    listProviderProfiles(token, signal),
    listProviderAssignments(token, signal),
  ]);
  return { catalog: catalog.providers, profiles, assignments };
}

export function AIProviderSettingsPage() {
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  const { accessToken } = useAuth();
  // CR4-22: mutations capture the token identity; a late result for a
  // previous user/session is dropped instead of written over the new
  // context. (Identity token is stable across routine refresh.)
  const tokenRef = useRef(accessToken);
  useEffect(() => { tokenRef.current = accessToken; }, [accessToken]);
  const isCurrentToken = (token: string) => tokenRef.current === token;
  const [data, setData] = useState<SettingsData | null>(null);
  const [loadNotice, setLoadNotice] = useState<SettingsNotice | null>(null);
  const [notice, setNotice] = useState<SettingsNotice | null>(null);
  const [loading, setLoading] = useState(true);
  const [reloadKey, setReloadKey] = useState(0);
  const [editor, setEditor] = useState<ProviderProfile | null | undefined>(undefined);
  const [confirmation, setConfirmation] = useState<Confirmation | null>(null);
  const [pendingAction, setPendingAction] = useState<string | null>(null);
  const [providerStateStale, setProviderStateStale] = useState(false);
  const [testResults, setTestResults] = useState<Record<string, ProviderConnectionTest>>({});

  useEffect(() => {
    const controller = new AbortController();
    if (!accessToken) return () => controller.abort();
    loadSettingsData(accessToken, controller.signal)
      .then((nextData) => {
        setData(nextData);
        setProviderStateStale(false);
        setLoadNotice(null);
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setLoadNotice(noticeForError(error));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [accessToken, reloadKey]);

  const activeProfileId = useMemo(
    () => data?.assignments.find((assignment) => assignment.agent_role === "pipeline_agent")?.profile_id ?? null,
    [data?.assignments],
  );

  function mergeProfile(profile: ProviderProfile) {
    setData((current) => {
      if (!current) return current;
      const exists = current.profiles.some((item) => item.id === profile.id);
      const profiles = exists
        ? current.profiles.map((item) => item.id === profile.id ? profile : item)
        : [...current.profiles, profile];
      return { ...current, profiles };
    });
  }

  function markProviderStateStale() {
    setProviderStateStale(true);
  }

  async function refreshProviderState(token: string): Promise<boolean> {
    markProviderStateStale();
    try {
      const [profiles, assignments] = await Promise.all([
        listProviderProfiles(token),
        listProviderAssignments(token),
      ]);
      if (!isCurrentToken(token)) return false;
      setData((current) => current ? { ...current, profiles, assignments } : current);
      setProviderStateStale(false);
      return true;
    } catch {
      return false;
    }
  }

  function providerSyncNotice(): SettingsNotice {
    return {
      tone: "warning",
      title: "Active provider could not be verified",
      message: "The latest provider request could not be fully confirmed. Refresh provider settings to verify which profile is active for analysis.",
    };
  }

  async function retryProviderRefresh() {
    if (!accessToken) return;
    const token = accessToken;
    setPendingAction("refresh-providers");
    setNotice(null);
    try {
      const refreshed = await refreshProviderState(token);
      if (!isCurrentToken(token)) return;
      setNotice(refreshed
        ? { tone: "success", title: "Provider settings refreshed", message: "The active provider and saved profiles now match the backend." }
        : providerSyncNotice());
    } finally {
      setPendingAction(null);
    }
  }

  async function saveProfile(draft: ProfileDraft, existingProfile: ProviderProfile | null) {
    if (!accessToken) throw new Error(desktopAwareSessionMessage("Sign in again to manage AI providers."));
    const token = accessToken;
    const { credential, ...profileFields } = draft;
    const needsRetest = Boolean(existingProfile && (
      credential
      || existingProfile.model_identifier !== profileFields.model_identifier
      || existingProfile.endpoint_url !== profileFields.endpoint_url
      || !sameConfiguration(existingProfile.configuration, profileFields.configuration)
    ));
    try {
      if (existingProfile) {
        const updates: ProviderProfileUpdate = {
          display_name: profileFields.display_name,
          model_identifier: profileFields.model_identifier,
          endpoint_url: profileFields.endpoint_url,
          configuration: profileFields.configuration,
        };
        const updated = await updateProviderProfile(token, existingProfile.id, updates);
        markProviderStateStale();
        mergeProfile(updated);
        if (credential) {
          const credentialUpdated = await replaceProviderCredential(token, existingProfile.id, credential);
          markProviderStateStale();
          mergeProfile(credentialUpdated);
        }
      } else {
        const created = await createProviderProfile(token, draft);
        markProviderStateStale();
        mergeProfile(created);
      }
      const refreshed = await refreshProviderState(token);
      if (!isCurrentToken(token)) return;
      setNotice({
        ...(refreshed
          ? {
            tone: "success" as const,
            title: existingProfile ? "Provider profile saved" : "Provider added",
            message: existingProfile
              ? needsRetest
                ? "The profile was saved. Pass a new connection test before using it for analysis."
                : "The provider profile was saved."
              : "Test the new provider connection to make it active for analysis.",
          }
          : providerSyncNotice()),
      });
      if (isCurrentToken(token)) setEditor(undefined);
    } catch (error) {
      const refreshed = await refreshProviderState(token);
      if (!refreshed && isCurrentToken(token)) setNotice(providerSyncNotice());
      throw error;
    }
  }

  async function runConnectionTest(profile: ProviderProfile) {
    if (!accessToken) return;
    const token = accessToken;
    setPendingAction("test:" + profile.id);
    setNotice(null);
    try {
      const result = await testProviderConnection(token, profile.id);
      if (!isCurrentToken(token)) return;
      setTestResults((current) => ({ ...current, [profile.id]: result }));
      markProviderStateStale();
      const testedProfile = {
        ...profile,
        connection_status: result.status,
        connection_error_code: result.status === "failed" ? result.category : null,
        capability_status: result.capabilities,
        last_connection_checked_at: result.checked_at,
      } satisfies ProviderProfile;
      mergeProfile(testedProfile);
      const refreshed = await refreshProviderState(token);
      const pipelineCompatible = ["chat_completion", "tool_calling"].every(
        (capability) => result.capabilities[capability] !== "unsupported",
      );
      setNotice(!refreshed
        ? providerSyncNotice()
        : {
          tone: result.status === "connected" && pipelineCompatible ? "success" : "error",
          title: result.status !== "connected"
            ? "Connection test failed"
            : pipelineCompatible
              ? "Connection test passed"
              : "Provider is not compatible",
          message: result.status !== "connected"
            ? result.message
            : pipelineCompatible
              ? "The test did not change the Pipeline provider assignment. Activate this profile explicitly if you want to use it."
              : "The connection works, but this model does not support all capabilities required for analysis.",
        });
    } catch (error) {
      await refreshProviderState(token);
      if (isCurrentToken(token)) setNotice(noticeForError(error));
    } finally {
      if (isCurrentToken(token)) setPendingAction(null);
    }
  }

  async function activateProviderProfile(profile: ProviderProfile) {
    if (!accessToken) return;
    const token = accessToken;
    setPendingAction("activate:" + profile.id);
    setNotice(null);
    try {
      await setProviderAssignment(token, "pipeline_agent", profile.id);
      const refreshed = await refreshProviderState(token);
      setNotice(refreshed
        ? {
          tone: "success",
          title: "Pipeline provider activated",
          message: `${profile.display_name} · ${profile.model_identifier} is assigned to Pipeline runs.`,
        }
        : providerSyncNotice());
    } catch (error) {
      await refreshProviderState(token);
      if (isCurrentToken(token)) setNotice(noticeForError(error));
    } finally {
      if (isCurrentToken(token)) setPendingAction(null);
    }
  }

  async function confirmAction() {
    if (!accessToken || !confirmation) return;
    const token = accessToken;
    const action = confirmation;
    setPendingAction("confirm");
    setNotice(null);
    try {
      if (action.kind === "delete-profile") {
        await deleteProviderProfile(token, action.profile.id);
        markProviderStateStale();
        setData((current) => current ? {
          ...current,
          profiles: current.profiles.filter((profile) => profile.id !== action.profile.id),
        } : current);
        const refreshed = await refreshProviderState(token);
        setNotice(refreshed
          ? { tone: "success", title: "Provider removed", message: "The provider profile was removed." }
          : providerSyncNotice());
      } else if (action.kind === "remove-credential") {
        const updated = await removeProviderCredential(token, action.profile.id);
        markProviderStateStale();
        mergeProfile(updated);
        const refreshed = await refreshProviderState(token);
        setNotice(refreshed
          ? { tone: "success", title: "Credential removed", message: "Add a valid credential and pass a new connection test before using this profile for analysis." }
          : providerSyncNotice());
      }
      if (isCurrentToken(token)) setConfirmation(null);
    } catch (error) {
      await refreshProviderState(token);
      if (isCurrentToken(token)) setNotice(noticeForError(error));
    } finally {
      if (isCurrentToken(token)) setPendingAction(null);
    }
  }

  const confirmationTitle = confirmation?.kind === "delete-profile"
    ? "Remove provider profile?"
    : "Remove saved credential?";

  return (
    <AppShell
      title="AI provider settings"
      eyebrow="SETTINGS"
      description="Connect a provider to power AI-assisted analysis."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Settings" }, { label: "AI providers" }]}
      activeItem="AI Providers"
      homeHref="/workspace"
      actions={<Button onClick={() => { setNotice(null); setEditor(null); }} leadingIcon={<Plus size={16} />} disabled={!data}>Add provider</Button>}
    >
      <div className={`provider-settings-page ${styles.page}`}>
        <nav className="account-settings-nav" aria-label="Settings sections">
          {!onDesktop && <Link href="/workspace/settings/account">Account &amp; security</Link>}
          <Link aria-current="page" href="/workspace/settings/ai-providers">AI providers</Link>
        </nav>
        {notice && <SessionNotice notice={notice} />}
        {loadNotice && <SessionNotice notice={loadNotice} />}
        {loadNotice && (
          <Button variant="outline" onClick={() => { setLoading(true); setReloadKey((key) => key + 1); }} leadingIcon={<RefreshCw size={15} />}>
            Retry loading
          </Button>
        )}
        {providerStateStale && (
          <div className="provider-notice">
            <Alert tone="warning" title="Active provider could not be verified">
              Refresh provider settings to confirm which profile is active for analysis.
            </Alert>
            <Button
              variant="outline"
              onClick={() => void retryProviderRefresh()}
              loading={pendingAction === "refresh-providers"}
              disabled={pendingAction !== null && pendingAction !== "refresh-providers"}
              leadingIcon={<RefreshCw size={14} />}
            >
              Refresh provider settings
            </Button>
          </div>
        )}
        {loading && !data ? (
          <div className="provider-loading-list" aria-label="Loading AI provider settings">
            <Card><Skeleton /><Skeleton /><Skeleton /></Card>
            <Card><Skeleton /><Skeleton /></Card>
          </div>
        ) : data && (
          <>
            <section className="provider-section" aria-labelledby="provider-profiles-title">
              <div className="provider-section-heading">
                <div>
                  <p className="section-overline">YOUR CONFIGURATION</p>
                  <h2 id="provider-profiles-title">Provider profiles</h2>
                  <p>Connection tests verify profiles without changing the Pipeline assignment. Activate a tested compatible profile to switch providers.</p>
                  <p role="note">
                    Privacy: when you run an analysis or chat, your messages,
                    dataset column names and summary statistics are sent to
                    the provider you connect here, under that provider&apos;s
                    own privacy policy. Raw dataset rows are not sent for
                    planning, but column names and statistics can still be
                    sensitive — connect only providers you trust with them.
                  </p>
                </div>
                <span className="provider-count">{data.profiles.length} {data.profiles.length === 1 ? "profile" : "profiles"}</span>
              </div>
              {!data.profiles.length ? (
                <Card className="provider-empty-card">
                  <div className="provider-empty-icon"><KeyRound size={21} /></div>
                  <div>
                    <h3>Connect an AI provider to get started</h3>
                    <p>Add your first profile to establish the default assignment, then test it. Testing another profile will not change the active Pipeline provider.</p>
                    <Button onClick={() => { setNotice(null); setEditor(null); }} leadingIcon={<Plus size={15} />}>Add your first provider</Button>
                  </div>
                </Card>
              ) : (
                <div className="provider-profile-list">
                  {data.profiles.map((profile) => {
                    const provider = data.catalog.find((item) => item.provider_id === profile.provider_id);
                    const capabilities = Object.keys(provider?.capabilities ?? profile.capability_status);
                    const testResult = testResults[profile.id];
                    const testing = pendingAction === "test:" + profile.id;
                    const isDefault = !providerStateStale && activeProfileId === profile.id;
                    const pipelineCompatible = ["chat_completion", "tool_calling"].every(
                      (capability) => profile.capability_status[capability] !== "unsupported",
                    );
                    return (
                      <Card className="provider-profile-card" key={profile.id}>
                        <div className="provider-profile-head">
                          <span className="provider-kind-icon" aria-hidden="true">
                            {provider?.category === "cloud" ? <Cloud size={18} /> : <Cpu size={18} />}
                          </span>
                          <div className="provider-profile-title">
                            <div className="provider-name-line">
                              <h3>{profile.display_name}</h3>
                              <Badge tone={provider?.category === "cloud" ? "blue" : "purple"}>
                                {provider?.display_name ?? profile.provider_id}
                              </Badge>
                              {provider && <Badge tone="neutral">{provider.category.replace("_", " ")}</Badge>}
                              {isDefault && (
                                <Badge tone={profile.connection_status === "connected" ? "green" : "amber"}>
                                  {profile.connection_status === "connected" ? "Active for Pipeline" : "Assigned · test required"}
                                </Badge>
                              )}
                            </div>
                            <p><span>Model</span><code>{profile.model_identifier}</code></p>
                            {provider?.endpoint_requirement === "required" && profile.endpoint_url && (
                              <p><span>Endpoint</span><code className="provider-endpoint">{profile.endpoint_url}</code></p>
                            )}
                          </div>
                          <div className="provider-profile-status">
                            <Badge tone={profile.credential_configured ? "green" : provider?.api_key_requirement === "not_used" ? "neutral" : "amber"}>
                              {provider?.api_key_requirement === "not_used"
                                ? "Credential not required"
                                : profile.credential_configured ? "Credential configured" : "Credential not configured"}
                            </Badge>
                            <Badge tone={profile.connection_status === "connected" ? "green" : profile.connection_status === "failed" ? "red" : "amber"}>
                              {profile.connection_status === "connected" ? "Connected" : profile.connection_status === "failed" ? "Connection failed" : "Not tested"}
                            </Badge>
                          </div>
                        </div>
                        {capabilities.length > 0 && (
                          <div className="provider-capability-block">
                            <div className="provider-subheading"><strong>Model capabilities</strong><span>Last checked: {displayDate(profile.last_connection_checked_at)}</span></div>
                            <ul className="provider-capability-list">
                              {capabilities.map((name) => {
                                const value = profile.capability_status[name] ?? "unknown";
                                return <li key={name}><span>{CAPABILITY_LABEL[name] ?? name.replaceAll("_", " ")}</span><Badge tone={capabilityTone(value)}>{capabilityText(value)}</Badge></li>;
                              })}
                            </ul>
                          </div>
                        )}
                        {testResult && (
                          <div className={`provider-test-result ${testResult.status === "connected" ? styles.testSuccess : styles.testFailure}`} role="status">
                            <strong>{testResult.status === "connected" ? "Connection test passed" : "Connection test did not pass"}</strong>
                            <p>{testResult.message}</p>
                            <small>Category: {testResult.category} · Checked {displayDate(testResult.checked_at)}</small>
                          </div>
                        )}
                        {isDefault && profile.connection_status !== "connected" && (
                          <p className="provider-unverified-note" role="status">
                            This profile cannot power analysis until it passes a new connection test.
                          </p>
                        )}
                        <div className="provider-profile-actions">
                          <Button variant="outline" onClick={() => { setNotice(null); setEditor(profile); }} leadingIcon={<Pencil size={14} />} disabled={pendingAction !== null}>Edit</Button>
                          <Button variant="outline" onClick={() => void runConnectionTest(profile)} leadingIcon={<RefreshCw size={14} />} loading={testing} disabled={pendingAction !== null && !testing}>Test connection</Button>
                          {!isDefault && (
                            <Button
                              variant="outline"
                              onClick={() => void activateProviderProfile(profile)}
                              loading={pendingAction === "activate:" + profile.id}
                              disabled={pendingAction !== null || profile.connection_status !== "connected" || !pipelineCompatible}
                            >
                              Activate for Pipeline
                            </Button>
                          )}
                          {profile.credential_configured && <Button variant="ghost" onClick={() => setConfirmation({ kind: "remove-credential", profile })} leadingIcon={<Unplug size={14} />} disabled={pendingAction !== null}>Remove credential</Button>}
                          <Button variant="destructive" onClick={() => setConfirmation({ kind: "delete-profile", profile })} leadingIcon={<Trash2 size={14} />} disabled={pendingAction !== null}>Remove profile</Button>
                        </div>
                      </Card>
                    );
                  })}
                </div>
              )}
            </section>

          </>
        )}
      </div>

      {editor !== undefined && data && (
        <ProviderProfileForm
          key={editor?.id ?? "new-profile"}
          catalog={data.catalog}
          profile={editor}
          busy={pendingAction === "save-profile"}
          onClose={() => setEditor(undefined)}
          onSave={async (draft) => {
            setPendingAction("save-profile");
            try {
              await saveProfile(draft, editor);
            } finally {
              setPendingAction(null);
            }
          }}
        />
      )}

      <Modal open={confirmation !== null} onClose={() => { if (pendingAction !== "confirm") setConfirmation(null); }} title={confirmationTitle ?? "Confirm action"}>
        <div className={`provider-confirmation ${styles.confirmation}`}>
          <p>
            {confirmation?.kind === "delete-profile" && "This removes the provider profile and its saved credential. Any active selection will be cleared. This action cannot be undone."}
            {confirmation?.kind === "remove-credential" && "The saved credential will be deleted. Add a valid credential and pass a new connection test before using this profile for analysis."}
          </p>
          <div className="provider-modal-actions">
            <Button variant="outline" onClick={() => setConfirmation(null)} disabled={pendingAction === "confirm"}>Cancel</Button>
            <Button
              variant="destructive"
              onClick={() => void confirmAction()}
              loading={pendingAction === "confirm"}
            >Confirm</Button>
          </div>
        </div>
      </Modal>
    </AppShell>
  );
}

function ProviderProfileForm({
  catalog,
  profile,
  busy,
  onClose,
  onSave,
}: {
  catalog: ProviderCatalogEntry[];
  profile: ProviderProfile | null;
  busy: boolean;
  onClose: () => void;
  onSave: (draft: ProfileDraft) => Promise<void>;
}) {
  const [providerId, setProviderId] = useState(profile?.provider_id ?? catalog[0]?.provider_id ?? "");
  const [displayName, setDisplayName] = useState(profile?.display_name ?? "");
  const [modelIdentifier, setModelIdentifier] = useState(profile?.model_identifier ?? "");
  const [endpointUrl, setEndpointUrl] = useState(profile?.endpoint_url ?? "");
  const [ngrokSkipWarning, setNgrokSkipWarning] = useState(
    profile?.provider_id === "ollama"
      && profile.configuration["ngrok_skip_browser_warning"] === true,
  );
  const [configuration, setConfiguration] = useState<Record<string, string>>(() => Object.fromEntries(
    Object.entries(profile?.configuration ?? {}).map(([key, value]) => [key, String(value)]),
  ));
  const [formNotice, setFormNotice] = useState<SettingsNotice | null>(null);
  const credentialRef = useRef<HTMLInputElement>(null);
  const provider = catalog.find((item) => item.provider_id === providerId);
  const editId = profile?.id ?? "create";

  useEffect(() => () => {
    if (credentialRef.current) credentialRef.current.value = "";
  }, []);

  function parseConfiguration(): Record<string, number | boolean> {
    const result: Record<string, number | boolean> = {};
    if (provider?.provider_id === "ollama") {
      result.ngrok_skip_browser_warning = ngrokSkipWarning;
    }
    for (const name of provider?.supported_configuration ?? []) {
      if (name === "ngrok_skip_browser_warning") continue;
      const value = configuration[name]?.trim();
      if (!value) continue;
      const parsed = Number(value);
      if (!Number.isFinite(parsed)) throw new Error((CONFIGURATION_LABEL[name] ?? name) + " must be a number.");
      if (name === "temperature" && (parsed < 0 || parsed > 2)) throw new Error("Temperature must be between 0 and 2.");
      if (name === "top_p" && (parsed <= 0 || parsed > 1)) throw new Error("Top P must be greater than 0 and at most 1.");
      if (name === "max_tokens" && (!Number.isInteger(parsed) || parsed < 1 || parsed > 131072)) throw new Error("Maximum tokens must be an integer from 1 to 131072.");
      if ((name === "frequency_penalty" || name === "presence_penalty") && (parsed < -2 || parsed > 2)) {
        throw new Error((CONFIGURATION_LABEL[name] ?? name) + " must be between -2 and 2.");
      }
      result[name] = parsed;
    }
    return result;
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFormNotice(null);
    const rawCredential = credentialRef.current?.value ?? "";
    const credential = rawCredential.trim();
    try {
      if (!provider) throw new Error("Select a supported provider.");
      if (provider.endpoint_requirement === "required" && !endpointUrl.trim()) {
        throw new Error("Enter the endpoint URL required by this provider.");
      }
      if (!profile && provider.api_key_requirement === "required" && !credential) {
        throw new Error("Enter a provider credential to create this profile.");
      }
      const draft: ProfileDraft = {
        display_name: displayName.trim(),
        provider_id: provider.provider_id,
        model_identifier: modelIdentifier.trim(),
        endpoint_url: provider.endpoint_requirement === "required" ? endpointUrl.trim() : null,
        configuration: parseConfiguration(),
        ...(credential ? { credential } : {}),
      };
      await onSave(draft);
    } catch (error) {
      const expired = error instanceof ApiError && error.status === 401;
      setFormNotice({
        tone: "error",
        title: expired ? "Sign-in required" : "Provider could not be saved",
        message: providerErrorMessage(error, credential),
        sessionExpired: expired,
      });
    } finally {
      if (credentialRef.current) credentialRef.current.value = "";
    }
  }

  return (
    <Modal open onClose={onClose} title={profile ? "Edit provider profile" : "Add provider profile"}>
      <form className={`provider-form ${styles.providerForm}`} onSubmit={submit}>
        {formNotice && <SessionNotice notice={formNotice} />}
        <div className="provider-form-intro">
          <p>{profile ? "Update the model settings or enter a new credential to replace the saved one." : "Add a provider profile, then test its connection. Testing does not change the Pipeline assignment; activate a different compatible profile explicitly. Model IDs are entered manually because available models vary by account."}</p>
        </div>
        {!profile && (
          <label className="field">
            <span className="field-label">Provider</span>
            <div className="select-wrap">
              <select className="input select-input" value={providerId} onChange={(event) => {
                setProviderId(event.target.value);
                setEndpointUrl("");
                setNgrokSkipWarning(false);
                setConfiguration({});
              }} required>
                {catalog.map((item) => <option key={item.provider_id} value={item.provider_id}>{item.display_name}</option>)}
              </select>
            </div>
          </label>
        )}
        {provider && (
          <div className="provider-metadata-note">
            <div><Badge tone={provider.category === "cloud" ? "blue" : "purple"}>{provider.category.replace("_", " ")}</Badge><span>{provider.description}</span></div>
            <small>Model format: {provider.model_identifier_format}</small>
          </div>
        )}
        <TextInput label="Profile name" value={displayName} onChange={(event) => setDisplayName(event.target.value)} maxLength={120} autoComplete="off" required />
        <TextInput
          label="Model ID"
          value={modelIdentifier}
          onChange={(event) => setModelIdentifier(event.target.value)}
          hint="Enter the exact model identifier accepted by your provider."
          maxLength={255}
          autoComplete="off"
          required
        />
        {provider?.endpoint_requirement === "required" && (
          <TextInput
            label="Base URL"
            type="url"
            value={endpointUrl}
            onChange={(event) => setEndpointUrl(event.target.value)}
            hint={provider.description}
            maxLength={2048}
            autoComplete="url"
            required
          />
        )}
        {provider?.provider_id === "ollama" && (
          <div className="field">
            <label className="provider-checkbox">
              <input
                type="checkbox"
                checked={ngrokSkipWarning}
                onChange={(event) => setNgrokSkipWarning(event.target.checked)}
              />
              <span>Send ngrok browser warning header</span>
            </label>
            <span className="field-hint">
              Adds ngrok-skip-browser-warning: true for ngrok-hosted Ollama endpoints. Disabled by default.
            </span>
          </div>
        )}
        {provider && provider.api_key_requirement !== "not_used" && (
          <div className="field">
            <label className="field-label" htmlFor={"provider-credential-" + editId}>
              {provider.api_key_requirement === "required" ? "API key or credential" : "API key or credential (optional)"}
            </label>
            <input
              ref={credentialRef}
              className="input"
              id={"provider-credential-" + editId}
              type="password"
              autoComplete="new-password"
              placeholder={profile?.credential_configured ? "Enter a new value to replace the saved credential" : "Enter provider credential"}
              required={!profile && provider.api_key_requirement === "required"}
              maxLength={8192}
            />
            <span className="field-hint">
              {profile?.credential_configured
                ? "The saved value is never displayed. Leave this field empty to keep it unchanged; use Remove credential to delete it."
                : provider.api_key_requirement === "required"
                  ? "This provider requires a credential. It is sent securely to the backend and is never returned."
                  : "Optional for this provider. A value is never returned after it is saved."}
            </span>
          </div>
        )}
        {!!provider?.supported_configuration.length && (
          <fieldset className="provider-config-fields">
            <legend>Model parameters <span>Optional</span></legend>
            {provider.supported_configuration.filter((name) => name !== "ngrok_skip_browser_warning").map((name) => {
              const bounds: Record<string, { min?: number; max?: number; step?: number }> = {
                temperature: { min: 0, max: 2, step: 0.1 },
                max_tokens: { min: 1, max: 131072, step: 1 },
                top_p: { min: 0.00001, max: 1, step: 0.01 },
                frequency_penalty: { min: -2, max: 2, step: 0.1 },
                presence_penalty: { min: -2, max: 2, step: 0.1 },
              };
              return (
                <TextInput
                  key={name}
                  label={CONFIGURATION_LABEL[name] ?? name.replaceAll("_", " ")}
                  type="number"
                  value={configuration[name] ?? ""}
                  onChange={(event) => setConfiguration((current) => ({ ...current, [name]: event.target.value }))}
                  min={bounds[name]?.min}
                  max={bounds[name]?.max}
                  step={bounds[name]?.step}
                  placeholder={name === "temperature" ? "0.2" : name === "max_tokens" ? "2048" : ""}
                  autoComplete="off"
                />
              );
            })}
          </fieldset>
        )}
        <div className="provider-security-note"><ShieldCheck size={15} /><span>Credentials are managed by the backend. They are not saved in browser storage or shown after saving.</span></div>
        <div className="provider-modal-actions">
          <Button type="button" variant="outline" onClick={onClose} disabled={busy}>Cancel</Button>
          <Button type="submit" loading={busy} leadingIcon={<Check size={15} />}>{profile ? "Save changes" : "Add provider"}</Button>
        </div>
      </form>
    </Modal>
  );
}
