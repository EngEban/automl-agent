import { apiDownloadFile, apiRequest } from "@/lib/api/client";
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
}

/**
 * The artifacts endpoint returns rows in creation order, while its download
 * route resolves only the latest report for a session. Keep that same latest
 * report row as the one actionable item for each session.
 */
export async function getLatestSessionReport(
  token: string,
  session: SessionListItem | SessionDetails,
  signal?: AbortSignal,
): Promise<ReportRecord | null> {
  const artifacts = await apiRequest<SessionArtifact[]>(
    `/artifacts/${encodeURIComponent(session.id)}`,
    { token, signal },
  );
  const report = artifacts.filter((artifact) => artifact.artifact_type === "report").at(-1);
  if (!report) return null;

  return {
    artifactId: report.id,
    sessionId: session.id,
    sessionName: session.name,
    sessionStatus: session.status,
    sessionCreatedAt: session.created_at,
    formats: availableReportFormats(report.formats),
  };
}

export function downloadSessionReport(
  token: string,
  sessionId: string,
  format: ReportFormat,
  signal?: AbortSignal,
) {
  return apiDownloadFile(
    `/artifacts/${encodeURIComponent(sessionId)}/${format === "pdf" ? "report" : "report-html"}`,
    { token, signal, timeoutMs: 60_000 },
  );
}

export async function isPdfFile(blob: Blob): Promise<boolean> {
  return hasPdfSignature(blob);
}

export async function isHtmlFile(blob: Blob): Promise<boolean> {
  return hasHtmlSignature(blob);
}
