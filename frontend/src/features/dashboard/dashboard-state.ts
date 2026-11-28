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

  const weekday = new Intl.DateTimeFormat(undefined, { weekday: "short" });
  return Array.from({ length: 7 }, (_, index) => {
    const date = new Date(today.getFullYear(), today.getMonth(), today.getDate() - (6 - index));
    const key = localDayKey(date);
    return { key, label: weekday.format(date), value: counts.get(key) ?? 0 };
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
  summary: {
    datasets_total: number;
    runs_total: number;
    runs_completed: number;
    models_total: number;
  } | null,
  state: DashboardLoadState,
): { datasets: string; runs: string; completed: string; models: string } {
  if (state === "loading") return { datasets: "—", runs: "—", completed: "—", models: "—" };
  if (state === "error" || summary === null) {
    return { datasets: "Unavailable", runs: "Unavailable", completed: "Unavailable", models: "Unavailable" };
  }
  const format = (value: number) => new Intl.NumberFormat().format(value);
  return {
    datasets: format(summary.datasets_total),
    runs: format(summary.runs_total),
    completed: format(summary.runs_completed),
    models: format(summary.models_total),
  };
}
