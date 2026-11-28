export type ReportFormat = "pdf" | "html";
export type ReportGenerationState = "checking" | "not_requested" | "running" | "completed" | "failed" | "unavailable";
export type ReportGenerationEventState = "running" | "completed" | "failed";

export function availableReportFormats(value: unknown): ReportFormat[] {
  if (!Array.isArray(value)) return [];
  const formats = new Set<ReportFormat>();
  for (const format of value) {
    if (format === "pdf" || format === "html") formats.add(format);
  }
  return [...formats];
}

export function reportGenerationState(
  events: Array<{ event_type: string; sequence: number }>,
): ReportGenerationEventState | null {
  const reportEvents = events
    .filter(({ event_type }) => ["report.started", "report.completed", "report.failed"].includes(event_type))
    .sort((left, right) => left.sequence - right.sequence);
  const latest = reportEvents.at(-1)?.event_type;
  if (latest === "report.started") return "running";
  if (latest === "report.completed") return "completed";
  if (latest === "report.failed") return "failed";
  return null;
}

export const GENERATE_REPORT_PROMPT = "Generate a report from the existing analysis results for this dataset session.";

export async function hasPdfSignature(blob: Blob): Promise<boolean> {
  return (await blob.slice(0, 5).text()) === "%PDF-";
}

export async function hasHtmlSignature(blob: Blob): Promise<boolean> {
  const prefix = (await blob.slice(0, 512).text()).replace(/^\uFEFF/, "").trimStart().toLowerCase();
  return prefix.startsWith("<!doctype html") || prefix.startsWith("<html");
}
