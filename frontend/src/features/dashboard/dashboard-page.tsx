"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { ArrowUpRight, Database, Plus } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import { useAuth } from "@/features/auth/auth-provider";
import { loadDashboard, type DashboardData } from "@/features/dashboard/dashboard-api";
import { dashboardFailureState, dashboardGreeting, isCurrentDashboardRequest } from "@/features/dashboard/dashboard-state";
import { DatasetImportDialog } from "@/features/datasets/dataset-import-dialog";
import {
  DashboardMetrics,
  DashboardQuickActions,
  RecentActivity,
  RecentAnalyses,
  RecentDatasets,
  WeeklyActivityHistogram,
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
  const { accessToken, user, logout } = useAuth();
  const [sessions, setSessions] = useState<DashboardSession[]>([]);
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [loadState, setLoadState] = useState<DashboardLoadState>("loading");
  const [dashboardReload, setDashboardReload] = useState(0);
  const [loadError, setLoadError] = useState("");
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadNotice, setUploadNotice] = useState("");
  const [greeting, setGreeting] = useState("Welcome back");
  const [dashboardNow, setDashboardNow] = useState<Date | null>(null);
  const dashboardRequest = useRef<{ token: string; promise: Promise<DashboardData> } | null>(null);
  const dashboardLoadLock = useRef(false);
  const dashboardRevision = useRef(0);

  const refreshGreeting = useCallback(() => {
    const now = new Date();
    setGreeting(dashboardGreeting(now.getHours()));
    setDashboardNow(now);
  }, []);

  useEffect(() => {
    const initialRefresh = window.requestAnimationFrame(refreshGreeting);
    const handleVisibilityChange = () => {
      if (document.visibilityState === "visible") refreshGreeting();
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);
    window.addEventListener("focus", refreshGreeting);
    return () => {
      window.cancelAnimationFrame(initialRefresh);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
      window.removeEventListener("focus", refreshGreeting);
    };
  }, [refreshGreeting]);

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

  const welcomeDescription = user?.email
    ? `Signed in as ${user.email}. Review your recent dataset sessions and prepare your next analysis.`
    : "Review your recent dataset sessions and prepare your next analysis.";

  return (
    <>
      <AppShell
        title={greeting}
        eyebrow="YOUR WORKSPACE"
        description={welcomeDescription}
        breadcrumbs={[{ label: "Workspace" }, { label: "Overview" }]}
        activeItem="Overview"
        homeHref="/workspace"
        statusLabel="Signed in"
        actions={(
          <div className="dashboard-header-actions">
            <Image
              className="dashboard-header-illustration"
              src="/images/automl-agent-illustrations/01-hero-ai-agent.png"
              width={815}
              height={306}
              alt=""
              aria-hidden="true"
              priority
            />
            <Button onClick={() => { setUploadNotice(""); setImportDialogOpen(true); }} leadingIcon={<Plus size={15} aria-hidden="true" />}>New Analysis</Button>
            <Link className="button button-outline" href="#recent-datasets"><Database size={14} aria-hidden="true" /> View datasets</Link>
          </div>
        )}
      >
        <div className="dashboard-stack">
          {uploadNotice && <Alert tone="success" title="Dataset ready">{uploadNotice}</Alert>}
          {loadError && (
            <div className="dashboard-error-row">
              <Alert tone="error" title="Dashboard data unavailable">{loadError}</Alert>
              <Button variant="outline" onClick={retryDashboard}>Try again</Button>
            </div>
          )}

          <DashboardMetrics summary={summary} state={loadState} />
          <DashboardQuickActions onImport={() => { setUploadNotice(""); setImportDialogOpen(true); }} />
          <WeeklyActivityHistogram activity={summary?.activity ?? []} referenceDate={dashboardNow} />

          <div className="dashboard-two-column">
            <RecentActivity
              activity={summary?.activity ?? []}
              state={loadState}
              onImport={() => { setUploadNotice(""); setImportDialogOpen(true); }}
            />
            <RecentAnalyses runs={summary?.recent_runs ?? []} state={loadState} />
          </div>

          <RecentDatasets
            sessions={sessions}
            state={loadState}
            onImport={() => { setUploadNotice(""); setImportDialogOpen(true); }}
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
