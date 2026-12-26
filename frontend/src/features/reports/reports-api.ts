import { apiDownloadFile, apiRequest } from "@/lib/api/client";
import { assertArray, assertRecord } from "@/lib/api/response-validation";
import { availableReportFormats, hasHtmlSignature, hasPdfSignature } from "@/features/reports/report-state";
import type { ReportFormat } from "@/features/reports/report-state";
import type { SessionArtifact, SessionDetails, SessionListItem } from "@/types/api";

export type { ReportFormat } from "@/features/reports/report-state";

export interface ReportRecord {
  artifactId: string;
  sessionId: string;
  sessionName: string;
  sessionStatus: string;
  sessionCreatedAt: string;
  formats: ReportFormat[];
  downloadFilenames: Record<string, string>;
  reportType: string | null;
  generator: string | null;
  generationStatus: string | null;
  runId: string | null;
  createdAt: string | null;
}

export type ReportMode = "standard";

export interface ReportGenerationResult {
  report_id: string;
  run_id: string | null;
  artifact_id: string | null;
  report_mode: ReportMode;
  status: "success" | "html_only" | "failed";
  formats: ReportFormat[];
  download_filenames: Record<string, string>;
  generated_at: string | null;
  error_code: string | null;
  message: string | null;
}

/**
 * The artifacts endpoint returns rows in creation order, while its download
 * route resolves only the latest report for a session. Keep that same latest
 * report row as the one actionable item for each session.
 */
function toReportRecord(
  session: SessionListItem | SessionDetails,
  report: SessionArtifact,
): ReportRecord {
  return {
    artifactId: report.id,
    sessionId: session.id,
    sessionName: session.name,
    sessionStatus: session.status,
    sessionCreatedAt: session.created_at,
    formats: availableReportFormats(report.formats),
    downloadFilenames: report.download_filenames ?? {},
    reportType: report.report_type ?? null,
    generator: report.generator ?? null,
    generationStatus: report.generation_status ?? null,
    runId: report.run_id ?? null,
    createdAt: report.created_at ?? null,
  };
}

export async function getLatestSessionReport(
  token: string,
  session: SessionListItem | SessionDetails,
  signal?: AbortSignal,
  runId?: string | null,
): Promise<ReportRecord | null> {
  const artifacts = await apiRequest<SessionArtifact[]>(
    `/artifacts/${encodeURIComponent(session.id)}?artifact_type=report`,
    { token, signal, validateResponse: (value) => assertArray(value) },
  );
  const report = artifacts
    .filter((artifact) => artifact.artifact_type === "report")
    .filter((artifact) => !runId || artifact.run_id === runId)
    .at(-1);
  return report ? toReportRecord(session, report) : null;
}

/**
 * CR4-15: one aggregated request for a page of sessions instead of
 * one artifacts request per session.
 */
export async function getLatestSessionReports(
  token: string,
  sessions: Array<SessionListItem | SessionDetails>,
  signal?: AbortSignal,
): Promise<ReportRecord[]> {
  if (sessions.length === 0) return [];
  const query = new URLSearchParams();
  for (const session of sessions.slice(0, 20)) query.append("session_ids", session.id);
  const response = await apiRequest<{
    items: Array<{ session_id: string; report: SessionArtifact | null }>;
  }>(`/artifacts/reports/latest?${query.toString()}`, {
    token,
    signal,
    validateResponse: (value) => assertRecord(value),
  });
  if (!Array.isArray(response.items)) return [];
  const byId = new Map(sessions.map((session) => [session.id, session]));
  const records: ReportRecord[] = [];
  for (const item of response.items) {
    const session = byId.get(item.session_id);
    if (session && item.report) records.push(toReportRecord(session, item.report));
  }
  return records;
}

export function generateSessionReport(
  token: string,
  sessionId: string,
  runId?: string | null,
  signal?: AbortSignal,
) {
  return apiRequest<ReportGenerationResult, { report_mode: ReportMode; run_id?: string }>(
    `/artifacts/${encodeURIComponent(sessionId)}/report`,
    {
      method: "POST",
      body: { report_mode: "standard", ...(runId ? { run_id: runId } : {}) },
      token,
      signal,
      timeoutMs: 120_000,
    },
  );
}

export function downloadSessionReport(
  token: string,
  sessionId: string,
  format: ReportFormat,
  signal?: AbortSignal,
  runId?: string | null,
) {
  const query = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return apiDownloadFile(
    `/artifacts/${encodeURIComponent(sessionId)}/${format === "pdf" ? "report" : "report-html"}${query}`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export async function isPdfFile(blob: Blob): Promise<boolean> {
  return hasPdfSignature(blob);
}

export async function isHtmlFile(blob: Blob): Promise<boolean> {
  return hasHtmlSignature(blob);
}
