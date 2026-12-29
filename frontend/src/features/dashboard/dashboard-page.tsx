"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert } from "@/components/ui/feedback";
import { ErrorSupportDetails } from "@/components/ui/error-support";
import { Button } from "@/components/ui/button";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import { useAuth } from "@/features/auth/auth-provider";
import { loadDashboard, uploadDatasetSession, type DashboardData } from "@/features/dashboard/dashboard-api";
import { createImageSample } from "@/features/image/image-api";
import { onboardingProgress, sampleTabularFile, SAMPLE_IMAGE_NAME, SAMPLE_TABULAR_NAME, SAMPLE_TABULAR_TARGET } from "@/features/onboarding/sample-data";
import { createIntentKey } from "@/lib/idempotency";
import { dashboardFailureState, isCurrentDashboardRequest } from "@/features/dashboard/dashboard-state";
import { DatasetImportDialog } from "@/features/datasets/dataset-import-dialog";
import {
  DashboardMetrics,
  DashboardHero,
  DashboardOnboarding,
  RecentActivity,
  RecentAnalyses,
  RecentDatasets,
  RunsByStatus,
} from "@/features/dashboard/dashboard-sections";
import type { DashboardLoadState } from "@/features/dashboard/dashboard-sections";
import { UploadDatasetDialog } from "@/features/dashboard/upload-dataset-dialog";
import type { DashboardSession, DashboardSummary } from "@/types/api";

function dashboardErrorMessage(error: unknown): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return "The request took too long. Check your connection and try again.";
  if (error instanceof ApiError && error.status >= 500) return "The service is temporarily unavailable. Please try again shortly.";
  if (error instanceof ApiError && error.status === 422) return "The dashboard request was rejected. Please try again.";
  if (error instanceof ApiNetworkError) return error.message;
  return "Your dataset sessions could not be loaded. Please try again.";
}

function DashboardPageContent() {
  const { accessToken, logout } = useAuth();
  const [sessions, setSessions] = useState<DashboardSession[]>([]);
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [loadState, setLoadState] = useState<DashboardLoadState>("loading");
  const [dashboardReload, setDashboardReload] = useState(0);
  const [loadError, setLoadError] = useState("");
  const [loadErrorRaw, setLoadErrorRaw] = useState<unknown>(null);
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadNotice, setUploadNotice] = useState("");
  const [sampleBusy, setSampleBusy] = useState("");
  const sampleIntent = useRef(createIntentKey());
  const dashboardRequest = useRef<{ token: string; promise: Promise<DashboardData> } | null>(null);
  const dashboardLoadLock = useRef(false);
  const dashboardRevision = useRef(0);

  useEffect(() => {
    if (!accessToken) return;
    let active = true;
    const requestRevision = dashboardRevision.current;
    let request = dashboardRequest.current;
    if (!request || request.token !== accessToken) {
      request = { token: accessToken, promise: loadDashboard(accessToken) };
      dashboardRequest.current = request;
    }
    dashboardLoadLock.current = true;
    request.promise
      .then((result) => {
        if (!isCurrentDashboardRequest(active, requestRevision, dashboardRevision.current)) return;
        // FRESH-F12: render whichever half loaded; a partial
        // failure is surfaced without blanking the rest.
        if (result.sessions) setSessions(result.sessions);
        setSummary(result.summary);
        setLoadState("ready");
        if (result.partialError) {
          if (result.partialError instanceof ApiError && result.partialError.status === 401) {
            logout();
            return;
          }
          setLoadError("Some dashboard data could not be loaded. Showing what is available — try again to refresh the rest.");
          setLoadErrorRaw(result.partialError);
        } else {
          setLoadError("");
          setLoadErrorRaw(null);
        }
      })
      .catch((error: unknown) => {
        if (!isCurrentDashboardRequest(active, requestRevision, dashboardRevision.current)) return;
        if (dashboardRequest.current === request) dashboardRequest.current = null;
        if (error instanceof ApiError && (error.status === 401)) {
          logout();
          return;
        }
        const failure = dashboardFailureState(error, isApiCancelled, dashboardErrorMessage);
        setLoadError(failure.message);
        setLoadErrorRaw(error);
        setLoadState(failure.state);
      })
      .finally(() => {
        if (isCurrentDashboardRequest(active, requestRevision, dashboardRevision.current)) dashboardLoadLock.current = false;
      });
    return () => { active = false; };
  }, [accessToken, dashboardReload, logout]);

  const retryDashboard = useCallback(() => {
    if (dashboardLoadLock.current) return;
    dashboardRevision.current += 1;
    dashboardRequest.current = null;
    setLoadState("loading");
    setLoadError("");
    setDashboardReload((current) => current + 1);
  }, []);

  const handleSessionCreated = useCallback((created: DashboardSession) => {
    dashboardRevision.current += 1;
    dashboardRequest.current = null;
    dashboardLoadLock.current = false;
    setSessions((current) => [created, ...current.filter((session) => session.id !== created.id)].slice(0, 50));
    setLoadState("loading");
    setLoadError("");
    setDashboardReload((current) => current + 1);
  }, []);

  const openImport = () => { setUploadNotice(""); setImportDialogOpen(true); };

  // PUX-05: one-click samples so the first model needs no own data.
  const createSample = async (kind: "tabular" | "image") => {
    if (!accessToken || sampleBusy) return;
    setSampleBusy(kind);
    setUploadNotice("");
    try {
      const created = kind === "tabular"
        ? await uploadDatasetSession(accessToken, {
            name: SAMPLE_TABULAR_NAME,
            file: sampleTabularFile(),
            targetColumn: SAMPLE_TABULAR_TARGET,
            idempotencyKey: sampleIntent.current.keyFor("sample-tabular"),
          })
        : await createImageSample(accessToken, { name: SAMPLE_IMAGE_NAME });
      sampleIntent.current.confirm();
      handleSessionCreated(created);
      setUploadNotice(
        kind === "tabular"
          ? "Sample table created with target “churned”. Open training and start Standard AutoML — no AI key needed."
          : "Sample image dataset created. Open it from Datasets to train an image classifier — no AI key needed.",
      );
    } catch {
      setLoadError("The sample could not be created. Check your connection and dataset quota, then try again.");
    } finally {
      setSampleBusy("");
    }
  };
  const progress = onboardingProgress(summary);
  const firstRun = loadState === "ready" && progress.isFirstRun;

  return (
    <>
      <AppShell
        hidePageHeader
        breadcrumbs={[{ label: "Workspace" }, { label: "Overview" }]}
        activeItem="Overview"
        homeHref="/workspace"
      >
        <div className="dashboard-stack" onPointerMove={(event) => {
          const card = (event.target as Element).closest<HTMLElement>(".card");
          if (!card || !event.currentTarget.contains(card)) return;
          const bounds = card.getBoundingClientRect();
          card.style.setProperty("--mx", (event.clientX - bounds.left) + "px");
          card.style.setProperty("--my", (event.clientY - bounds.top) + "px");
        }}>
          <DashboardHero onImport={openImport} />
          {uploadNotice && <Alert tone="success" title="Dataset ready">{uploadNotice}</Alert>}
          {loadError && (
            <div className="dashboard-error-row">
              <Alert tone="error" title="Dashboard data unavailable">{loadError}<ErrorSupportDetails error={loadErrorRaw} /></Alert>
              <Button variant="outline" onClick={retryDashboard}>Try again</Button>
            </div>
          )}

          {firstRun ? (
            <DashboardOnboarding summary={summary} onImport={openImport} sampleBusy={sampleBusy}
              onSampleTabular={() => void createSample("tabular")} onSampleImage={() => void createSample("image")} />
          ) : (
            <DashboardMetrics summary={summary} state={loadState} />
          )}
          <div className="dashboard-analysis-grid">
            <RecentAnalyses runs={summary?.recent_runs ?? []} state={loadState} />
            <RunsByStatus counts={summary?.run_status_counts ?? null} state={loadState} />
          </div>
          <div className="dashboard-two-column">
            <RecentActivity
              activity={summary?.activity ?? []}
              state={loadState}
              onImport={openImport}
            />
            {progress.isComplete || firstRun ? null : (
              <DashboardOnboarding summary={summary} onImport={openImport} sampleBusy={sampleBusy}
                onSampleTabular={() => void createSample("tabular")} onSampleImage={() => void createSample("image")} />
            )}
          </div>

          <RecentDatasets
            sessions={sessions}
            state={loadState}
            onImport={openImport}
          />
          <p className="dashboard-data-note"><ArrowUpRight size={13} aria-hidden="true" /> Only data available for your account is shown.</p>
        </div>
      </AppShell>

      {accessToken && (
        <DatasetImportDialog
          open={importDialogOpen}
          token={accessToken}
          onClose={() => setImportDialogOpen(false)}
          onUpload={() => setUploadOpen(true)}
          onCreated={handleSessionCreated}
          onUnauthorized={logout}
        />
      )}

      {accessToken && (
        <UploadDatasetDialog
          open={uploadOpen}
          token={accessToken}
          onClose={() => setUploadOpen(false)}
          onCreated={handleSessionCreated}
        />
      )}
    </>
  );
}

export function DashboardPage() {
  return <DashboardPageContent />;
}
