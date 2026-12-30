"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { dateTimeLabel } from "../../lib/shared.ts";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowUpRight,
  Download,
  Eye,
  FileBarChart,
  FileText,
  RefreshCw,
} from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { Modal } from "@/components/ui/modal";
import { useAuth } from "@/features/auth/auth-provider";
import {
  getAgentRun,
  getAgentRunEventPage,
  getAgentSession,
  listAgentSessions,
} from "@/features/agent-workspace/agent-api";
import { DatasetPicker } from "@/features/datasets/dataset-picker";
import { isTerminalRunStatus } from "@/features/agent-workspace/run-state";
import {
  downloadSessionReport,
  generateSessionReport,
  getLatestSessionReport,
  getLatestSessionReports,
  isHtmlFile,
  isPdfFile,
} from "@/features/reports/reports-api";
import type {
  ReportRecord,
  ReportFormat,
} from "@/features/reports/reports-api";
import { reportGenerationState } from "@/features/reports/report-state";
import type { ReportGenerationState } from "@/features/reports/report-state";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import { createPollLoop } from "@/lib/polling";
import type { SessionListItem } from "@/types/api";
import styles from "./reports-page.module.css";

const SESSION_PAGE_SIZE = 20;
const REPORT_IMAGE = "/images/identity/reports.webp";

interface PageRequest {
  offset: number;
  generation: number;
  sessionId: string | null;
}

interface SessionInspection {
  reports: ReportRecord[];
  failures: number;
  authorizationError: unknown | null;
}

function isAuthorizationError(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 401);
}

function safeLoadError(error: unknown, directSession: boolean): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return "The request took too long. Check your connection and try again.";
  if (error instanceof ApiError) {
    if (error.status === 404) return directSession
      ? "This session is unavailable to your account."
      : "Some report records could not be loaded. Refresh to try again.";
    if (error.status >= 500) return "The report service is temporarily unavailable. Please try again shortly.";
  }
  if (error instanceof ApiNetworkError) return error.message;
  return "Reports could not be loaded. Please try again.";
}

function safeDownloadError(error: unknown, format: ReportFormat): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return `The ${format.toUpperCase()} request took too long. Please try again.`;
  if (error instanceof ApiError) {
    if (error.status === 401) return "Your sign-in has expired. Sign in again to access this report.";
    if (error.status === 403) return "You do not have permission to access this report.";
    if (error.status === 404) return "The report file is no longer available. Ask the Pipeline Agent to generate it again.";
    if (error.status >= 500) return "The report service is temporarily unavailable. Please try again shortly.";
  }
  if (error instanceof ApiNetworkError) return error.message;
  return `The report could not be retrieved as a ${format.toUpperCase()} file.`;
}

function safeGenerationError(error: unknown): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return "Report generation took too long. Your analysis results are unchanged; try again.";
  if (error instanceof ApiError) {
    if (error.status === 401) return "Your sign-in has expired. Sign in again to generate this report.";
    if (error.status === 403) return "You do not have permission to generate a report for this session.";
    if (error.status === 404) return "The selected session or run is unavailable to your account.";
    if (error.status === 422) {
      const details = error.body && typeof error.body === "object" && "detail" in error.body
        ? error.body.detail
        : null;
      if (
        Array.isArray(details)
        && details.some((detail) =>
          detail
          && typeof detail === "object"
          && "msg" in detail
          && detail.msg === "Only standard report generation is supported.")
      ) {
        return "Only standard reports are supported.";
      }
      return "The report request is invalid. Review the selected session and try again.";
    }
    if (error.status === 409) {
      return error.code === "report_generation_in_progress"
        ? "A report is already being generated for this session. Wait for it to finish, then refresh."
        : "The analysis is not ready for a report yet. Wait for the run to finish, then try again.";
    }
    if (error.status === 429) {
      return error.code === "storage_quota_reached"
        ? "Your storage quota is full. Delete an existing dataset before generating another report."
        : error.message;
    }
    if (error.status >= 500) return "Report generation is temporarily unavailable. Your analysis results remain available.";
  }
  if (error instanceof ApiNetworkError) return error.message;
  return "The report could not be generated. Your analysis results remain available.";
}

function reportTitle(generator: string | null): string {
  return generator === "standard_report_generator" ? "Standard Report" : "Report";
}

const dateLabel = dateTimeLabel;

async function inspectSessionPage(
  token: string,
  sessions: Awaited<ReturnType<typeof listAgentSessions>>,
  signal: AbortSignal,
): Promise<SessionInspection> {
  // CR4-15: a single aggregated latest-reports request per page.
  try {
    const reports = await getLatestSessionReports(token, sessions, signal);
    return { reports, failures: 0, authorizationError: null };
  } catch (error) {
    if (isApiCancelled(error) || signal.aborted) {
      return { reports: [], failures: 0, authorizationError: null };
    }
    if (isAuthorizationError(error)) {
      return { reports: [], failures: 0, authorizationError: error };
    }
    return { reports: [], failures: sessions.length, authorizationError: null };
  }
}

function mergeReportPages(current: ReportRecord[], incoming: ReportRecord[]): ReportRecord[] {
  const bySession = new Map(current.map((record) => [record.sessionId, record]));
  for (const record of incoming) bySession.set(record.sessionId, record);
  return [...bySession.values()];
}

function ReportDetails({ report }: { report: ReportRecord }) {
  const formats = report.formats.map((format) => format.toUpperCase()).join(", ") || "Unavailable";
  return (
    <div className="reports-detail-content">
      <div className="reports-detail-heading">
        <span className="reports-file-icon"><FileText size={18} aria-hidden="true" /></span>
        <div><span className="section-overline">SESSION ARTIFACT</span><h3>Analysis report</h3></div>
        <Badge tone={report.formats.length > 0 ? "blue" : "amber"}>{report.formats.length > 0 ? "Available" : "File unavailable"}</Badge>
      </div>
      <dl className="reports-detail-list">
        <div><dt>Dataset / session</dt><dd>{report.sessionName}</dd></div>
        <div><dt>Session ID</dt><dd><code>{report.sessionId}</code></dd></div>
        <div><dt>Artifact ID</dt><dd><code>{report.artifactId}</code></dd></div>
        <div><dt>Available formats</dt><dd>{formats}</dd></div>
        <div><dt>Generation status</dt><dd>{report.generationStatus?.replaceAll("_", " ") ?? "Unavailable"}</dd></div>
        <div><dt>Report type</dt><dd>{report.reportType?.replaceAll("_", " ") ?? "Unavailable"}</dd></div>
        <div><dt>Generator</dt><dd>{report.generator === "standard_report_generator" ? "Standard Report Generator" : "Not available"}</dd></div>
        <div><dt>Report created</dt><dd>{report.createdAt ? dateLabel(report.createdAt) : "Unavailable"}</dd></div>
        <div><dt>Associated run</dt><dd>{report.runId ? <code>{report.runId}</code> : "Not associated with a run"}</dd></div>
        <div><dt>Dataset session created</dt><dd>{dateLabel(report.sessionCreatedAt)}</dd></div>
        <div><dt>Dataset session status</dt><dd>{report.sessionStatus.replaceAll("_", " ")}</dd></div>
      </dl>
      <p className="reports-detail-note">The backend serves the latest report registered for this session. Report generation uses saved analysis results and does not start model training.</p>
    </div>
  );
}

function ReportsPageContent({ initialSessionId, contextRunId, selectionError, onContextChange, embedded }: {
  initialSessionId: string | null;
  contextRunId: string | null;
  selectionError: string;
  onContextChange: (sessionId: string | null, runId: string | null) => void;
  embedded: boolean;
}) {
  const { accessToken, logout } = useAuth();
  const [reports, setReports] = useState<ReportRecord[]>([]);
  const [pageRequest, setPageRequest] = useState<PageRequest>({ offset: 0, generation: 0, sessionId: initialSessionId });
  const [pageStatus, setPageStatus] = useState<"loading" | "ready" | "error">("loading");
  const [pageError, setPageError] = useState("");
  const [artifactFailuresByOffset, setArtifactFailuresByOffset] = useState<Record<number, number>>({});
  const [loadingMore, setLoadingMore] = useState(false);
  const [hasMore, setHasMore] = useState(!initialSessionId);
  const [nextOffset, setNextOffset] = useState(0);
  const [sessionsScanned, setSessionsScanned] = useState(0);
  const [search, setSearch] = useState("");
  const [sessionFilter, setSessionFilter] = useState(initialSessionId ?? "");
  const [generationSessionState, setGenerationSessionState] = useState<{
    accessToken: string | null;
    initialSessionId: string | null;
    session: SessionListItem | null;
  }>({ accessToken: null, initialSessionId: null, session: null });
  const generationSession = generationSessionState.accessToken === accessToken
    && generationSessionState.initialSessionId === initialSessionId
    ? generationSessionState.session
    : null;
  const [generationSessionId, setGenerationSessionId] = useState(initialSessionId ?? "");
  const [generationState, setGenerationState] = useState<"idle" | "generating" | "success" | "failed">("idle");
  const [generationError, setGenerationError] = useState("");
  const [generatedReport, setGeneratedReport] = useState<ReportRecord | null>(null);
  const [selectedReport, setSelectedReport] = useState<ReportRecord | null>(null);
  const [previewFile, setPreviewFile] = useState<{ artifactId: string; format: ReportFormat; url: string; blob: Blob; filename: string | null } | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [downloadingId, setDownloadingId] = useState("");
  const [downloadError, setDownloadError] = useState("");
  const [downloadNotice, setDownloadNotice] = useState("");
  const [reportProgress, setReportProgress] = useState<{ state: ReportGenerationState; message: string }>(
    contextRunId
      ? { state: "checking", message: "Checking persisted report-generation events…" }
      : { state: "not_requested", message: "No report-generation run was selected." },
  );
  const previewUrlRef = useRef<string | null>(null);
  const previewControllerRef = useRef<AbortController | null>(null);
  const downloadControllerRef = useRef<AbortController | null>(null);
  const generationControllerRef = useRef<AbortController | null>(null);
  const downloadResourcesRef = useRef<Array<{ url: string; timer: number }>>([]);
  const artifactFailureCount = Object.values(artifactFailuresByOffset).reduce((total, count) => total + count, 0);

  const revokePreview = useCallback(() => {
    previewControllerRef.current?.abort();
    previewControllerRef.current = null;
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = null;
    setPreviewFile(null);
    setPreviewLoading(false);
  }, []);

  useEffect(() => () => {
    previewControllerRef.current?.abort();
    downloadControllerRef.current?.abort();
    generationControllerRef.current?.abort();
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    for (const resource of downloadResourcesRef.current) {
      window.clearTimeout(resource.timer);
      URL.revokeObjectURL(resource.url);
    }
  }, []);

  useEffect(() => {
    if (!accessToken || !initialSessionId) return;
    const controller = new AbortController();
    getAgentSession(accessToken, initialSessionId, controller.signal)
      .then((session) => {
        if (!controller.signal.aborted) {
          setGenerationSessionState({ accessToken, initialSessionId, session });
        }
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted || isApiCancelled(error)) return;
        if (isAuthorizationError(error)) logout();
        setGenerationSessionState({ accessToken, initialSessionId, session: null });
      });
    return () => controller.abort();
  }, [accessToken, initialSessionId, logout]);

  useEffect(() => {
    if (!accessToken) return;
    const controller = new AbortController();
    const { offset, sessionId } = pageRequest;

    async function loadReports() {
      try {
        if (sessionId) {
          const session = await getAgentSession(accessToken!, sessionId, controller.signal);
          const report = await getLatestSessionReport(
            accessToken!,
            session,
            controller.signal,
            sessionId === initialSessionId ? contextRunId : null,
          );
          if (controller.signal.aborted) return;
          setReports(report ? [report] : []);
          setSessionsScanned(1);
          setNextOffset(1);
          setHasMore(false);
          setArtifactFailuresByOffset({});
        } else {
          const sessions = await listAgentSessions(accessToken!, SESSION_PAGE_SIZE, offset, controller.signal);
          if (controller.signal.aborted) return;
          const result = await inspectSessionPage(accessToken!, sessions, controller.signal);
          if (controller.signal.aborted) return;
          if (result.authorizationError) {
            setPageError(safeLoadError(result.authorizationError, false));
            setPageStatus("error");
            logout();
            return;
          }
          setReports((current) => offset === 0 ? result.reports : mergeReportPages(current, result.reports));
          setSessionsScanned(offset + sessions.length);
          setNextOffset(offset + sessions.length);
          setHasMore(sessions.length === SESSION_PAGE_SIZE);
          setArtifactFailuresByOffset((current) => {
            const next = { ...current };
            if (result.failures > 0) next[offset] = result.failures;
            else delete next[offset];
            return next;
          });
        }
        setPageError("");
        setPageStatus("ready");
      } catch (error) {
        if (controller.signal.aborted) return;
        if (isApiCancelled(error)) {
          setPageError("");
          setPageStatus("ready");
          return;
        }
        if (isAuthorizationError(error)) {
          logout();
          setPageError(error instanceof ApiError && error.status === 401
            ? "Your sign-in has expired. Sign in again to access your reports."
            : "You do not have permission to access these reports.");
        } else {
          setPageError(safeLoadError(error, Boolean(sessionId)));
        }
        setPageStatus("error");
      } finally {
        if (!controller.signal.aborted) setLoadingMore(false);
      }
    }

    void loadReports();
    return () => controller.abort();
  }, [accessToken, contextRunId, initialSessionId, logout, pageRequest]);

  useEffect(() => {
    if (!accessToken || !contextRunId) return;
    const token = accessToken;
    const runId = contextRunId;
    const controller = new AbortController();
    let cursor: string | undefined;
    let events: Array<{ event_type: string; sequence: number }> = [];
    let latestState: ReturnType<typeof reportGenerationState> = null;

    async function pollReportProgress() {
      try {
        const run = await getAgentRun(token, runId, controller.signal);
        if (controller.signal.aborted) return false;
        const expectedSessionId = pageRequest.sessionId ?? initialSessionId ?? sessionFilter;
        if (expectedSessionId && run.session_id !== expectedSessionId) {
          setReportProgress({ state: "unavailable", message: "The selected run does not belong to this dataset session." });
          return false;
        }

        let hasMore = true;
        let pagesRead = 0;
        while (hasMore && pagesRead < 5) {
          const page = await getAgentRunEventPage(token, runId, cursor, controller.signal);
          if (controller.signal.aborted) return false;
          events = [...events, ...page.items.map(({ event_type, sequence }) => ({ event_type, sequence }))];
          cursor = page.items.at(-1)?.id ?? cursor;
          hasMore = page.has_more;
          pagesRead += 1;
          if (page.items.length === 0) break;
        }
        latestState = reportGenerationState(events) ?? latestState;
        if (latestState) {
          const messages = {
            running: "Report generation is in progress for this dataset session.",
            completed: "The report was generated and registered for this dataset session. Refresh reports to load its file.",
            failed: "Report generation or artifact registration failed. The analysis results remain available.",
          };
          setReportProgress({ state: latestState, message: messages[latestState] });
        } else if (run.current_step === "report" && !isTerminalRunStatus(run.status)) {
          setReportProgress({ state: "running", message: "Report generation is in progress for this dataset session." });
        } else if (isTerminalRunStatus(run.status) && !hasMore) {
          setReportProgress({ state: "not_requested", message: "This run did not record a report-generation request." });
        } else {
          setReportProgress({ state: "checking", message: "Waiting for a report-generation event on this run." });
        }

        return !isTerminalRunStatus(run.status) || hasMore;
      } catch (error) {
        if (controller.signal.aborted || isApiCancelled(error)) return false;
        if (isAuthorizationError(error)) {
          logout();
          setReportProgress({
            state: "unavailable",
            message: "Report-generation progress could not be loaded. Open the Agent Workspace to inspect the run.",
          });
          return false;
        }
        // CR4-06: transient errors retry with backoff via the loop.
        throw error;
      }
    }

    const loop = createPollLoop({
      intervalMs: 3000,
      run: pollReportProgress,
      onError: () => {
        setReportProgress({
          state: "unavailable",
          message: "Report-generation progress could not be loaded. Retrying…",
        });
      },
      onGiveUp: () => {
        setReportProgress({
          state: "unavailable",
          message: "Report-generation progress could not be loaded. Open the Agent Workspace to inspect the run.",
        });
      },
    });
    void pollReportProgress().then((keepGoing) => {
      if (keepGoing) loop.start();
    }).catch(() => loop.start());
    return () => {
      controller.abort();
      loop.stop();
    };
  }, [accessToken, contextRunId, initialSessionId, logout, pageRequest.sessionId, sessionFilter]);

  const visibleReports = useMemo(() => {
    const query = search.trim().toLocaleLowerCase();
    return reports.filter((report) => {
      if (sessionFilter && report.sessionId !== sessionFilter) return false;
      if (!query) return true;
      return report.sessionName.toLocaleLowerCase().includes(query)
        || report.sessionId.toLocaleLowerCase().includes(query)
        || report.artifactId.toLocaleLowerCase().includes(query);
    });
  }, [reports, search, sessionFilter]);

  const sessionOptions = useMemo(() => {
    const options = [{ label: "All loaded reports", value: "" }];
    if (sessionFilter && !reports.some((report) => report.sessionId === sessionFilter)) {
      options.push({ label: "Selected dataset session", value: sessionFilter });
    }
    for (const report of reports) {
      if (!options.some((option) => option.value === report.sessionId)) {
        options.push({ label: report.sessionName, value: report.sessionId });
      }
    }
    return options;
  }, [reports, sessionFilter]);

  function retryPage() {
    setPageError("");
    setLoadingMore(pageRequest.offset > 0);
    if (pageRequest.offset === 0) setPageStatus("loading");
    setPageRequest((current) => ({ ...current, generation: current.generation + 1 }));
  }

  function refreshReports() {
    setReports([]);
    setPageError("");
    setArtifactFailuresByOffset({});
    setSessionsScanned(0);
    setNextOffset(0);
    setHasMore(!pageRequest.sessionId);
    setPageStatus("loading");
    setPageRequest((current) => ({ ...current, offset: 0, generation: current.generation + 1 }));
  }

  function loadMoreSessions() {
    if (loadingMore || !hasMore || pageStatus === "error") return;
    setLoadingMore(true);
    setPageRequest((current) => ({ ...current, offset: nextOffset, generation: current.generation + 1 }));
  }

  function handleSessionFilter(value: string) {
    if (pageRequest.sessionId && !value) {
      setSessionFilter("");
      setReports([]);
      setSessionsScanned(0);
      setNextOffset(0);
      setHasMore(true);
      setPageError("");
      setPageStatus("loading");
      setPageRequest((current) => ({ offset: 0, generation: current.generation + 1, sessionId: null }));
      return;
    }
    setSessionFilter(value);
  }

  function clearFilters() {
    setSearch("");
    handleSessionFilter("");
  }

  function generateAnotherReport(report: ReportRecord) {
    setGenerationSessionId(report.sessionId);
    setGenerationState("idle");
    setGenerationError("");
    window.location.hash = "report-generator";
    onContextChange(report.sessionId, report.runId);
  }

  function openDetails(report: ReportRecord) {
    revokePreview();
    setPreviewError("");
    setSelectedReport(report);
  }

  function closeDetails() {
    revokePreview();
    setSelectedReport(null);
    setPreviewError("");
  }

  async function previewReport(report: ReportRecord, format: ReportFormat) {
    if (!accessToken || !report.formats.includes(format) || previewLoading || previewControllerRef.current) return;
    openDetails(report);
    setPreviewLoading(true);
    setPreviewError("");
    const controller = new AbortController();
    previewControllerRef.current = controller;
    try {
      const file = await downloadSessionReport(accessToken, report.sessionId, format, controller.signal, report.runId);
      if (controller.signal.aborted) return;
      const validFile = format === "pdf" ? await isPdfFile(file.blob) : await isHtmlFile(file.blob);
      if (!validFile) throw new Error("invalid_report_file");
      if (controller.signal.aborted) return;
      const reportBlob = new Blob([file.blob], { type: format === "pdf" ? "application/pdf" : "text/html" });
      const url = URL.createObjectURL(reportBlob);
      previewUrlRef.current = url;
      setPreviewFile({ artifactId: report.artifactId, format, url, blob: reportBlob, filename: file.filename });
    } catch (error) {
      if (controller.signal.aborted) return;
      if (isApiCancelled(error)) {
        setPreviewError("");
        return;
      }
      if (isAuthorizationError(error)) {
        logout();
        setPreviewError(error instanceof ApiError && error.status === 401
          ? "Your sign-in has expired. Sign in again to preview this report."
          : "You do not have permission to preview this report.");
      } else if (error instanceof Error && error.message === "invalid_report_file") {
        setPreviewError(`The report endpoint did not return a valid ${format.toUpperCase()} file.`);
      } else {
        setPreviewError(safeDownloadError(error, format));
      }
    } finally {
      if (!controller.signal.aborted) setPreviewLoading(false);
      if (previewControllerRef.current === controller) previewControllerRef.current = null;
    }
  }

  async function downloadReport(report: ReportRecord, format: ReportFormat) {
    if (!accessToken || downloadingId || downloadControllerRef.current) return;
    if (!report.formats.includes(format)) return;
    setDownloadingId(`${report.artifactId}:${format}`);
    setDownloadError("");
    setDownloadNotice("");
    const controller = new AbortController();
    downloadControllerRef.current = controller;
    try {
      const file = previewFile?.artifactId === report.artifactId && previewFile.format === format
        ? { blob: previewFile.blob, filename: previewFile.filename }
        : await downloadSessionReport(accessToken, report.sessionId, format, controller.signal, report.runId);
      if (controller.signal.aborted) return;
      const validFile = format === "pdf" ? await isPdfFile(file.blob) : await isHtmlFile(file.blob);
      if (!validFile) throw new Error("invalid_report_file");
      if (controller.signal.aborted) return;
      const reportBlob = new Blob([file.blob], { type: format === "pdf" ? "application/pdf" : "text/html" });
      const url = URL.createObjectURL(reportBlob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = file.filename
        || report.downloadFilenames[format]
        || `dataset_report.${format}`;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      const timer = window.setTimeout(() => {
        URL.revokeObjectURL(url);
        downloadResourcesRef.current = downloadResourcesRef.current.filter((item) => item.url !== url);
      }, 1000);
      downloadResourcesRef.current.push({ url, timer });
      setDownloadNotice(`The ${format.toUpperCase()} download for “${report.sessionName}” has started.`);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (isApiCancelled(error)) {
        setDownloadError("");
        return;
      }
      if (isAuthorizationError(error)) {
        logout();
        setDownloadError(error instanceof ApiError && error.status === 401
          ? "Your sign-in has expired. Sign in again to download this report."
          : "You do not have permission to download this report.");
      } else if (error instanceof Error && error.message === "invalid_report_file") {
        setDownloadError(`The report endpoint did not return a valid ${format.toUpperCase()} file.`);
      } else {
        setDownloadError(safeDownloadError(error, format));
      }
    } finally {
      if (!controller.signal.aborted) setDownloadingId("");
      if (downloadControllerRef.current === controller) downloadControllerRef.current = null;
    }
  }

  async function generateSelectedReport() {
    if (!accessToken || !generationSessionId || generationState === "generating") return;

    generationControllerRef.current?.abort();
    const controller = new AbortController();
    generationControllerRef.current = controller;
    setGenerationState("generating");
    setGenerationError("");
    setGeneratedReport(null);

    const selectedRunId = generationSessionId === initialSessionId ? contextRunId : null;
    try {
      const result = await generateSessionReport(
        accessToken,
        generationSessionId,
        selectedRunId,
        controller.signal,
      );
      if (controller.signal.aborted) return;
      const formats = result.formats;
      if (result.status === "failed" || formats.length === 0) {
        setGenerationState("failed");
        setGenerationError(result.message || "The report could not be generated. Your analysis results remain available.");
        return;
      }

      const created: ReportRecord = {
        artifactId: result.artifact_id || result.report_id,
        sessionId: generationSessionId,
        sessionName: generationSession?.name ?? "Selected dataset session",
        sessionStatus: "reported",
        sessionCreatedAt: "",
        formats,
        downloadFilenames: result.download_filenames,
        reportType: null,
        generator: "standard_report_generator",
        generationStatus: result.status,
        runId: result.run_id ?? selectedRunId,
        createdAt: result.generated_at ?? new Date().toISOString(),
      };
      setGeneratedReport(created);
      setGenerationState("success");
      setSessionFilter(generationSessionId);
      setReports([]);
      setPageError("");
      setPageStatus("loading");
      setPageRequest((current) => ({
        offset: 0,
        generation: current.generation + 1,
        sessionId: generationSessionId,
      }));
    } catch (error) {
      if (controller.signal.aborted || isApiCancelled(error)) return;
      if (isAuthorizationError(error)) logout();
      setGenerationState("failed");
      setGenerationError(safeGenerationError(error));
    } finally {
      if (!controller.signal.aborted) setGenerationState((current) => current === "generating" ? "idle" : current);
      if (generationControllerRef.current === controller) generationControllerRef.current = null;
    }
  }

  const canShowEmptyState = pageStatus === "ready" && reports.length === 0;

  return (
    <>
      <AppShell
        title="Reports and Exports"
        eyebrow="ANALYSIS LIBRARY"
        description="Browse and securely retrieve the PDF and HTML reports registered for your dataset sessions."
        breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Results" }]}
        activeItem="Results & reports"
        homeHref="/workspace"
                embedded={embedded}
      >
        <div className={`reports-page ${styles.page}`}>
          {selectionError && <Alert tone="warning" title="Invalid report link">{selectionError}</Alert>}
          <Card className="reports-intro-card">
            <span className="reports-intro-icon"><FileBarChart size={18} aria-hidden="true" /></span>
            <div>
              <span className="section-overline">REPORT WORKFLOW</span>
              <h2>Generate from saved analysis results</h2>
              <p>Generate a Standard Report from this session&apos;s saved results. Report generation never retrains models.</p>
              {contextRunId && <small className="reports-run-context">Opened from run <code>{contextRunId}</code>. This run will be used to generate the report.</small>}
            </div>
          </Card>

          <Card className="reports-create-card" id="report-generator">
            <div className="reports-create-heading">
              <div><span className="section-overline">CREATE REPORT</span><h2>Standard Report</h2></div>
            </div>
            <div className="reports-create-controls">
              <DatasetPicker
                accessToken={accessToken ?? ""}
                value={generationSessionId}
                selectedSession={generationSession}
                disabled={!accessToken || generationState === "generating"}
                onChange={(nextSession) => {
                  setGenerationSessionId(nextSession.id);
                  setGenerationSessionState({ accessToken, initialSessionId, session: nextSession });
                  setGenerationState("idle");
                  setGenerationError("");
                  if (nextSession.id !== initialSessionId) {
                    onContextChange(nextSession.id, null);
                  }
                }}
                hint="Choose an existing session for the saved-results report. Selecting it reuses the stored analysis data."
              />
            </div>
            <div className="reports-create-actions">
              <Button
                type="button"
                variant="primary"
                loading={generationState === "generating"}
                disabled={!generationSessionId || generationState === "generating"}
                leadingIcon={<FileBarChart size={14} aria-hidden="true" />}
                onClick={() => { void generateSelectedReport(); }}
              >
                Generate Standard Report
              </Button>
            </div>
            {generationError && (
              <div className="reports-generation-error" role="alert">
                <Alert tone="error" title="Report generation failed">{generationError}</Alert>
              </div>
            )}
            {generationState === "success" && generatedReport && (
              <Alert tone="success" title="Standard Report generated">
                <div className="reports-generation-success">
                  <span>Created {generatedReport.createdAt ? dateLabel(generatedReport.createdAt) : "just now"} for {generatedReport.sessionName}.</span>
                  {generatedReport.formats.map((format) => (
                    <Button key={format} type="button" variant="outline" leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void downloadReport(generatedReport, format); }}>
                      Download {format.toUpperCase()} Report
                    </Button>
                  ))}
                </div>
              </Alert>
            )}
          </Card>

          {contextRunId && (
            <Alert
              tone={reportProgress.state === "failed" || reportProgress.state === "unavailable" ? "warning" : reportProgress.state === "completed" ? "success" : "info"}
              title={reportProgress.state === "running" ? "Report generation in progress"
                : reportProgress.state === "completed" ? "Report generation complete"
                  : reportProgress.state === "failed" ? "Report generation failed"
                    : reportProgress.state === "not_requested" ? "No report request recorded"
                      : "Report generation status"}
            >
              {reportProgress.message}
            </Alert>
          )}

          {pageError && (
            <div className="reports-error-row">
              <Alert tone="error" title="Reports unavailable">{pageError}</Alert>
              <Button type="button" variant="outline" onClick={retryPage}>Retry</Button>
            </div>
          )}
          {artifactFailureCount > 0 && (
            <Alert tone="warning" title="Some sessions could not be checked">
              Report availability may be incomplete for {artifactFailureCount.toLocaleString(intlLocale(currentLocale()))} session artifact request{artifactFailureCount === 1 ? "" : "s"}. Refresh to restart the paginated scan.
            </Alert>
          )}
          {downloadError && <Alert tone="error" title="Report file unavailable">{downloadError}</Alert>}
          {downloadNotice && <Alert tone="success" title="Download started">{downloadNotice}</Alert>}

          <Card className="reports-toolbar-card">
            <div className="reports-toolbar-heading">
              <div><span className="section-overline">YOUR SESSION REPORTS</span><h2>Registered reports</h2></div>
              <div className="reports-toolbar-actions">
                {pageStatus === "ready" && <span className="reports-count">{visibleReports.length.toLocaleString(intlLocale(currentLocale()))} shown · {reports.length.toLocaleString(intlLocale(currentLocale()))} loaded</span>}
                <Button type="button" variant="outline" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} onClick={refreshReports}>Refresh reports</Button>
              </div>
            </div>
            <div className="reports-filters">
              <TextInput
                label="Search loaded reports"
                type="search"
                value={search}
                onChange={(event) => setSearch(event.currentTarget.value)}
                placeholder="Dataset, session, or artifact ID"
                hint="The API does not return report titles; search uses the associated session and artifact IDs."
              />
              <SelectField
                label="Filter by dataset session"
                value={sessionFilter}
                options={sessionOptions}
                disabled={Boolean(initialSessionId)}
                onChange={(event) => handleSessionFilter(event.currentTarget.value)}
              />
            </div>
            <p className="reports-data-note">
              {pageRequest.sessionId
                ? "Showing the selected session. Report status, creation date, and associated run are shown when recorded by the backend."
                : `${sessionsScanned.toLocaleString(intlLocale(currentLocale()))} dataset sessions scanned. The API is paginated; older sessions are checked only when you load more.`}
            </p>
          </Card>

          {pageStatus === "loading" && reports.length === 0 ? (
            <div className="reports-loading-list" role="status" aria-label="Loading reports">
              <Card><Skeleton /><Skeleton /><Skeleton /></Card>
              <Card><Skeleton /><Skeleton /><Skeleton /></Card>
            </div>
          ) : visibleReports.length > 0 ? (
            <section className="reports-list" aria-label="Session report files">
              {visibleReports.map((report) => (
                <Card className="reports-report-card" key={report.artifactId}>
                  <span className="reports-file-icon"><FileText size={19} aria-hidden="true" /></span>
                  <div className="reports-record-copy">
                    <div className="reports-record-title"><h3>Session analysis report</h3><Badge tone={report.formats.length > 0 ? "blue" : "amber"}>{report.formats.length > 0 ? "Available" : "File unavailable"}</Badge></div>
                    <p>{report.sessionName}</p>
                    <small>{reportTitle(report.generator)} · {report.generationStatus?.replaceAll("_", " ") ?? "status unavailable"} · {report.createdAt ? dateLabel(report.createdAt) : "creation date unavailable"} · {report.formats.length > 0 ? report.formats.map((format) => report.downloadFilenames[format] ?? `${format.toUpperCase()} report`).join(" and ") : "No downloadable format"}</small>
                    <code title={report.artifactId}>Artifact · {report.artifactId}</code>
                    <small>{report.runId ? `Run · ${report.runId}` : "Session-level report"}</small>
                  </div>
                  <div className="reports-record-actions">
                    {report.formats.map((format) => <span className="reports-format-actions" key={format}>
                      <Button type="button" variant="ghost" leadingIcon={<Eye size={14} aria-hidden="true" />} onClick={() => { void previewReport(report, format); }} disabled={previewLoading || Boolean(downloadingId)}>Preview {format.toUpperCase()}</Button>
                      <Button type="button" variant="primary" loading={downloadingId === `${report.artifactId}:${format}`} disabled={Boolean(downloadingId) || previewLoading} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void downloadReport(report, format); }}>Download {format.toUpperCase()}</Button>
                    </span>)}
                    <Button type="button" variant="outline" leadingIcon={<FileText size={14} aria-hidden="true" />} onClick={() => openDetails(report)} disabled={previewLoading}>Details</Button>
                    <Button type="button" variant="ghost" leadingIcon={<ArrowUpRight size={14} aria-hidden="true" />} onClick={() => generateAnotherReport(report)}>Generate another report</Button>
                  </div>
                </Card>
              ))}
            </section>
          ) : canShowEmptyState ? (
            <Card className="reports-empty-card">
              <EmptyState
                illustration={REPORT_IMAGE}
                title={reports.length === 0 ? "No report artifacts found" : "No reports match these filters"}
                description={reports.length === 0
                  ? pageRequest.sessionId
                    ? "This dataset session has no registered report yet. Generate a Standard Report from its saved analysis results."
                    : hasMore
                      ? "No registered report was found in the sessions scanned so far. Load older sessions to continue searching."
                      : "No report artifacts are registered for the sessions returned by the backend."
                  : "Try another search or choose a different loaded dataset session."}
                action={reports.length === 0
                  ? <Link className="button button-outline" href="#report-generator">Generate a report</Link>
                  : <Button type="button" variant="outline" onClick={clearFilters}>Clear filters</Button>}
              />
            </Card>
          ) : null}

          {!pageRequest.sessionId && pageStatus === "ready" && hasMore && (
            <div className="reports-pagination">
              <p>{sessionsScanned.toLocaleString(intlLocale(currentLocale()))} sessions checked. The backend does not return a report total.</p>
              <Button type="button" variant="outline" loading={loadingMore} disabled={loadingMore} onClick={loadMoreSessions}>Load older sessions</Button>
            </div>
          )}
          {!pageRequest.sessionId && pageStatus === "ready" && !hasMore && sessionsScanned > 0 && (
            <p className="reports-pagination-note">All {sessionsScanned.toLocaleString(intlLocale(currentLocale()))} sessions returned by the API have been checked.</p>
          )}
        </div>
      </AppShell>

      <Modal open={Boolean(selectedReport)} onClose={closeDetails} title="Report details">
        {selectedReport && (
          <div className="reports-modal-content">
            <ReportDetails report={selectedReport} />
            <div className="reports-modal-actions">
              {selectedReport.formats.map((format) => <span className="reports-format-actions" key={format}>
                {!(previewFile?.artifactId === selectedReport.artifactId && previewFile.format === format) && <Button type="button" variant="primary" loading={previewLoading} disabled={Boolean(downloadingId)} leadingIcon={<Eye size={14} aria-hidden="true" />} onClick={() => { void previewReport(selectedReport, format); }}>Preview {format.toUpperCase()}</Button>}
                <Button type="button" variant="outline" loading={downloadingId === `${selectedReport.artifactId}:${format}`} disabled={Boolean(downloadingId) || previewLoading} leadingIcon={<Download size={14} aria-hidden="true" />} onClick={() => { void downloadReport(selectedReport, format); }}>Download {format.toUpperCase()}</Button>
              </span>)}
              <Link className="button button-ghost" href={`/workspace/agent?session_id=${encodeURIComponent(selectedReport.sessionId)}`}>Open session <ArrowUpRight size={14} aria-hidden="true" /></Link>
            </div>
            {previewError && <Alert tone="error" title="Preview unavailable">{previewError}</Alert>}
            {previewLoading && <div className="reports-preview-loading" role="status"><Skeleton /><Skeleton /></div>}
            {previewFile && <iframe
              className="reports-pdf-frame"
              src={previewFile.url}
              title={`${previewFile.format.toUpperCase()} report for ${selectedReport.sessionName}`}
              {...(previewFile.format === "html" ? { sandbox: "" } : {})}
            />}
          </div>
        )}
      </Modal>
    </>
  );
}

export function ReportsPage({ initialSessionId, contextRunId, selectionError, onContextChange, embedded = false }: {
  initialSessionId: string | null;
  contextRunId: string | null;
  selectionError: string;
  onContextChange: (sessionId: string | null, runId: string | null) => void;
  embedded?: boolean;
}) {
  return <ReportsPageContent key={`${initialSessionId ?? ""}:${contextRunId ?? ""}`} initialSessionId={initialSessionId} contextRunId={contextRunId} selectionError={selectionError} onContextChange={onContextChange} embedded={embedded} />;
}
