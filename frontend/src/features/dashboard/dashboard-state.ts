import { currentLocale, formatDate, formatNumber } from "../i18n/locale.ts";
export type DashboardLoadState = "loading" | "ready" | "error";
export type DashboardContentState = DashboardLoadState | "empty";

export type DashboardGreeting = "Good morning" | "Good afternoon" | "Good evening";

export interface DashboardWeeklyActivityBucket {
  key: string;
  label: string;
  value: number;
}

export function dashboardGreeting(hour: number): DashboardGreeting {
  if (hour >= 5 && hour < 12) return "Good morning";
  if (hour >= 12 && hour < 18) return "Good afternoon";
  return "Good evening";
}

function localDayKey(date: Date): string {
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${date.getFullYear()}-${month}-${day}`;
}

export function dashboardWeeklyActivity(
  activity: Array<{ created_at: string }>,
  referenceDate: Date,
): DashboardWeeklyActivityBucket[] {
  const today = new Date(referenceDate.getFullYear(), referenceDate.getMonth(), referenceDate.getDate());
  const counts = new Map<string, number>();

  for (const item of activity) {
    const createdAt = new Date(item.created_at);
    if (Number.isNaN(createdAt.getTime())) continue;
    const key = localDayKey(createdAt);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }

  return Array.from({ length: 7 }, (_, index) => {
    const date = new Date(today.getFullYear(), today.getMonth(), today.getDate() - (6 - index));
    const key = localDayKey(date);
    return { key, label: formatDate(currentLocale(), date, { weekday: "short" }), value: counts.get(key) ?? 0 };
  });
}

export function isCurrentDashboardRequest(
  active: boolean,
  requestRevision: number,
  currentRevision: number,
): boolean {
  return active && requestRevision === currentRevision;
}

export function dashboardFailureState(
  error: unknown,
  isCancelled: (error: unknown) => boolean,
  formatError: (error: unknown) => string,
): { state: "ready" | "error"; message: string } {
  if (isCancelled(error)) return { state: "ready", message: "" };
  return { state: "error", message: formatError(error) };
}

export function dashboardContentState(
  state: DashboardLoadState,
  hasContent: boolean,
): DashboardContentState {
  if (state === "loading" || state === "error") return state;
  return hasContent ? "ready" : "empty";
}

export function dashboardMetricValues(
  summary: Partial<Record<"datasets_total" | "runs_total" | "runs_completed" | "runs_failed" | "runs_active" | "models_total", number | null>> | null,
  state: DashboardLoadState,
): { datasets: string; runs: string; completed: string; failed: string; active: string; models: string } {
  const format = (value: number | null | undefined) => state === "loading" ? "—"
    : state === "error" || summary === null ? "Unavailable"
    : typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? formatNumber(currentLocale(), value) : "—";
  return {
    datasets: format(summary?.datasets_total),
    runs: format(summary?.runs_total),
    completed: format(summary?.runs_completed),
    failed: format(summary?.runs_failed),
    active: format(summary?.runs_active),
    models: format(summary?.models_total),
  };
}

export type DashboardStatusTone = "success" | "running" | "awaiting" | "partial" | "failed" | "neutral";

export function dashboardRunStatus(status: string): { label: string; tone: DashboardStatusTone } {
  const known: Record<string, { label: string; tone: DashboardStatusTone }> = {
    queued: { label: "Queued", tone: "neutral" },
    running: { label: "Running", tone: "running" },
    cancelling: { label: "Cancelling", tone: "neutral" },
    cancelled: { label: "Cancelled", tone: "neutral" },
    awaiting_input: { label: "Awaiting input", tone: "awaiting" },
    awaiting_approval: { label: "Awaiting approval", tone: "awaiting" },
    succeeded: { label: "Succeeded", tone: "success" },
    partially_completed: { label: "Partially completed", tone: "partial" },
    failed: { label: "Failed", tone: "failed" },
  };
  const key = typeof status === "string" ? status.trim().toLowerCase() : "";
  return Object.hasOwn(known, key) ? known[key] : { label: key ? key.replaceAll("_", " ") : "Status unavailable", tone: "neutral" };
}

export function dashboardStatusDistribution(counts: Record<string, number> | null | undefined) {
  const entries = Object.entries(counts ?? {}).map(([key, value]) => ({
    key, ...dashboardRunStatus(key), count: Number.isSafeInteger(value) && value >= 0 ? value : null,
  }));
  const total = entries.reduce((sum, entry) => sum + (entry.count ?? 0), 0);
  let offset = 0;
  return { total, entries: entries.map((entry) => {
    const percent = total > 0 ? ((entry.count ?? 0) / total) * 100 : 0;
    const segment = { ...entry, percent, offset };
    offset += percent;
    return segment;
  }) };
}

export function dashboardProgress(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? Math.min(100, Math.max(0, value)) : null;
}
