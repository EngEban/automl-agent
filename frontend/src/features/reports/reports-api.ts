import { apiDownloadFile, apiRequest, ApiError } from "@/lib/api/client";
import { ApiResponseError } from "@/lib/api/errors";
import { assertArray, assertRecord } from "@/lib/api/response-validation";
import { payloadFingerprint, withIntentKey } from "@/lib/idempotency";
import { isRecord } from "@/lib/shared";
import { availableReportFormats, hasHtmlSignature, hasPdfSignature } from "@/features/reports/report-state";
import type { ReportFormat } from "@/features/reports/report-state";
import type { SessionArtifact, SessionDetails, SessionListItem } from "@/types/api";

export type { ReportFormat } from "@/features/reports/report-state";

export type ReportGenerationStatus = "success" | "html_only" | "failed";

/** Filenames are keyed by report format, plus the notebook when produced. */
export type ReportDownloadFilenames = Partial<
  Record<ReportFormat | "notebook", string>
>;

export interface ReportRecord {
  artifactId: string;
  sessionId: string;
  sessionName: string;
  sessionStatus: string;
  sessionCreatedAt: string;
  formats: ReportFormat[];
  downloadFilenames: ReportDownloadFilenames;
  reportType: string | null;
  generator: string | null;
  generationStatus: ReportGenerationStatus | null;
  runId: string | null;
  createdAt: string | null;
}

export type ReportMode = "standard";

export interface ReportGenerationResult {
  report_id: string;
  run_id: string | null;
  artifact_id: string | null;
  report_mode: ReportMode;
  status: ReportGenerationStatus;
  formats: ReportFormat[];
  download_filenames: ReportDownloadFilenames;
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

function assertSessionArtifact(value: unknown): SessionArtifact {
  if (
    !isRecord(value)
    || typeof value.id !== "string"
    || typeof value.session_id !== "string"
    || typeof value.artifact_type !== "string"
  ) {
    throw new ApiResponseError();
  }
  return value as unknown as SessionArtifact;
}

export async function getLatestSessionReport(
  token: string,
  session: SessionListItem | SessionDetails,
  signal?: AbortSignal,
  runId?: string | null,
): Promise<ReportRecord | null> {
  if (!runId) {
    // The aggregated latest endpoint resolves the true newest report;
    // the creation-ordered artifact list is page-bounded, so its last
    // row can be stale for sessions with many reports (Gate 5).
    const records = await getLatestSessionReports(token, [session], signal);
    return records[0] ?? null;
  }
  const artifacts = await apiRequest<SessionArtifact[]>(
    `/artifacts/${encodeURIComponent(session.id)}?artifact_type=report&limit=1000`,
    {
      token,
      signal,
      validateResponse: (value) => assertArray(value).map(assertSessionArtifact),
    },
  );
  const report = artifacts
    .filter((artifact) => artifact.artifact_type === "report")
    .filter((artifact) => artifact.run_id === runId)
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
    validateResponse: (value) => {
      // Shape drift must surface as a recoverable response error, not
      // as a silently empty report list (Gate 5).
      const record = assertRecord<Record<string, unknown>>(value);
      if (!Array.isArray(record.items)) throw new ApiResponseError();
      for (const item of record.items) {
        if (!isRecord(item) || typeof item.session_id !== "string") {
          throw new ApiResponseError();
        }
        if (item.report !== null) assertSessionArtifact(item.report);
      }
      return record;
    },
  });
  const byId = new Map(sessions.map((session) => [session.id, session]));
  const records: ReportRecord[] = [];
  for (const item of response.items) {
    const session = byId.get(item.session_id);
    if (session && item.report) records.push(toReportRecord(session, item.report));
  }
  return records;
}

function assertReportGenerationResult(value: unknown): ReportGenerationResult {
  const record = assertRecord<Record<string, unknown>>(value);
  const formats = availableReportFormats(record.formats);
  const status = record.status;
  const coherent = (
    (status === "success" && formats.includes("pdf"))
    || (status === "html_only" && formats.length === 1 && formats[0] === "html")
    || (status === "failed" && formats.length === 0)
  );
  const downloadFilenames = record.download_filenames;
  if (
    typeof record.report_id !== "string"
    || record.report_mode !== "standard"
    || !coherent
    || !Array.isArray(record.formats)
    || formats.length !== record.formats.length
    || !isRecord(downloadFilenames)
    || formats.some((format) => typeof downloadFilenames[format] !== "string")
  ) {
    throw new ApiResponseError();
  }
  return record as unknown as ReportGenerationResult;
}

export async function generateSessionReport(
  token: string,
  sessionId: string,
  runId?: string | null,
  signal?: AbortSignal,
): Promise<ReportGenerationResult> {
  // One intent key per (session, run) generation: a manual retry after
  // a timeout replays the registered report instead of generating a
  // duplicate, matching the backend Idempotency-Key contract (Gate 5).
  return withIntentKey(
    "report-generation",
    payloadFingerprint({ sessionId, runId: runId ?? null }),
    async (idempotencyKey) => {
      try {
        return await apiRequest<ReportGenerationResult, { report_mode: ReportMode; run_id?: string }>(
          `/artifacts/${encodeURIComponent(sessionId)}/report`,
          {
            method: "POST",
            body: { report_mode: "standard", ...(runId ? { run_id: runId } : {}) },
            token,
            signal,
            timeoutMs: 120_000,
            headers: { "Idempotency-Key": idempotencyKey },
            validateResponse: assertReportGenerationResult,
          },
        );
      } catch (error) {
        // The backend answers a generation failure as HTTP 502 with a
        // ReportGenerationResponse body (status "failed"). The shared
        // API client surfaces non-2xx as ApiError and does not retain
        // that body, so map the 502 back to the typed failed result
        // callers already branch on instead of losing the outcome.
        if (error instanceof ApiError && error.status === 502) {
          return {
            report_id: sessionId,
            run_id: runId ?? null,
            artifact_id: null,
            report_mode: "standard",
            status: "failed",
            formats: [],
            download_filenames: {},
            generated_at: null,
            error_code: "report_generation_failed",
            message: null,
          };
        }
        throw error;
      }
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
