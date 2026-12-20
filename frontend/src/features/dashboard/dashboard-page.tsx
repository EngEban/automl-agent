"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import { useAuth } from "@/features/auth/auth-provider";
import { loadDashboard, type DashboardData } from "@/features/dashboard/dashboard-api";
import { dashboardFailureState, isCurrentDashboardRequest } from "@/features/dashboard/dashboard-state";
import { DatasetImportDialog } from "@/features/datasets/dataset-import-dialog";
import {
  DashboardMetrics,
  DashboardHero,
  DashboardQuickActions,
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
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadNotice, setUploadNotice] = useState("");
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
        setSessions(result.sessions);
        setSummary(result.summary);
        setLoadState("ready");
        setLoadError("");
      })
      .catch((error: unknown) => {
        if (!isCurrentDashboardRequest(active, requestRevision, dashboardRevision.current)) return;
        if (dashboardRequest.current === request) dashboardRequest.current = null;
        if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
          logout();
          return;
        }
        const failure = dashboardFailureState(error, isApiCancelled, dashboardErrorMessage);
        setLoadError(failure.message);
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

  return (
    <>
      <AppShell
        hidePageHeader
        breadcrumbs={[{ label: "Workspace" }, { label: "Overview" }]}
        activeItem="Overview"
        homeHref="/workspace"
        statusLabel="Signed in"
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
              <Alert tone="error" title="Dashboard data unavailable">{loadError}</Alert>
              <Button variant="outline" onClick={retryDashboard}>Try again</Button>
            </div>
          )}

          <DashboardMetrics summary={summary} state={loadState} />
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
            <DashboardQuickActions onImport={openImport} />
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
