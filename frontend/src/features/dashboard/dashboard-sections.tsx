import Link from "next/link";
import { Activity, ArrowRight, Boxes, CheckCircle2, Clock3, Database, FolderKanban } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState, Skeleton } from "@/components/ui/feedback";
import { Badge, Card, MetricCard } from "@/components/ui/surfaces";
import type { DashboardActivityItem, DashboardRecentRun, DashboardSession, DashboardSummary } from "@/types/api";
import { dashboardContentState, dashboardMetricValues, dashboardWeeklyActivity, type DashboardLoadState } from "@/features/dashboard/dashboard-state";

export type { DashboardLoadState } from "@/features/dashboard/dashboard-state";

export function DashboardMetrics({ summary, state }: { summary: DashboardSummary | null; state: DashboardLoadState }) {
  const metrics = dashboardMetricValues(summary, state);
  const sessionDetail = state === "loading"
    ? "Loading your account totals"
    : state === "error" || !summary
      ? "Dashboard statistics could not be loaded"
      : "Total dataset sessions in your account";
  const runDetail = state === "loading"
    ? "Loading run history"
    : state === "error" || !summary
      ? "Run totals could not be loaded"
      : `${summary.runs_active} active · ${summary.runs_failed} failed`;
  const completedDetail = state === "loading"
    ? "Loading completed runs"
    : state === "error" || !summary
      ? "Run totals could not be loaded"
      : "Succeeded or partially completed";

  return (
    <section className="dashboard-metrics" aria-label="Workspace overview">
      <MetricCard label="Dataset sessions" value={metrics.datasets} detail={sessionDetail} icon={<FolderKanban size={16} aria-hidden="true" />} />
      <MetricCard label="Analysis runs" value={metrics.runs} detail={runDetail} icon={<Activity size={16} aria-hidden="true" />} />
      <MetricCard label="Completed runs" value={metrics.completed} detail={completedDetail} icon={<CheckCircle2 size={16} aria-hidden="true" />} />
      <MetricCard label="Registered model versions" value={metrics.models} detail={state === "ready" ? "Saved model versions from your runs" : sessionDetail} icon={<Boxes size={16} aria-hidden="true" />} />
    </section>
  );
}

export function DashboardQuickActions({ onImport }: { onImport: () => void }) {
  return (
    <section className="dashboard-quick-actions" aria-labelledby="quick-actions-title">
      <div className="dashboard-section-heading">
        <div><span className="section-overline">GET STARTED</span><h2 id="quick-actions-title">Quick actions</h2></div>
      </div>
      <div className="dashboard-action-grid">
        <Card className="dashboard-action-card">
          <span className="dashboard-action-icon"><Database size={17} aria-hidden="true" /></span>
          <div><h3>Import a dataset</h3><p>Create a dataset session from a file, URL, Kaggle, or UCI.</p></div>
          <Button variant="outline" onClick={onImport}>Import dataset</Button>
        </Card>
        <Card className="dashboard-action-card">
          <span className="dashboard-action-icon"><Activity size={17} aria-hidden="true" /></span>
          <div><h3>Analysis workspace</h3><p>Open the Agent and choose a dataset session to continue.</p></div>
          <Link className="button button-ghost" href="/workspace/agent">Open Agent Workspace <ArrowRight size={14} aria-hidden="true" /></Link>
        </Card>
        <Card className="dashboard-action-card">
          <span className="dashboard-action-icon"><FolderKanban size={17} aria-hidden="true" /></span>
          <div><h3>Recent datasets</h3><p>Review your latest dataset sessions.</p></div>
          <Link className="button button-ghost" href="#recent-datasets">View datasets <ArrowRight size={14} aria-hidden="true" /></Link>
        </Card>
      </div>
    </section>
  );
}

export function WeeklyActivityHistogram({
  activity,
  referenceDate,
}: {
  activity: DashboardActivityItem[];
  referenceDate: Date | null;
}) {
  const buckets = referenceDate
    ? dashboardWeeklyActivity(activity, referenceDate)
    : Array.from({ length: 7 }, (_, index) => ({ key: `pending-${index}`, label: "", value: 0 }));
  const maximum = Math.max(1, ...buckets.map((bucket) => bucket.value));

  return (
    <Card className="dashboard-panel dashboard-weekly-panel">
      <div className="dashboard-panel-heading">
        <div><span className="section-overline">ACTIVITY RHYTHM</span><h2>Weekly activity</h2></div>
        <span className="dashboard-count-note">Last 7 days</span>
      </div>
      <div className="dashboard-weekly-chart" role="img" aria-label="Activity events for the last seven days">
        {buckets.map((bucket) => {
          const height = bucket.value === 0 ? 0 : Math.max(8, Math.round((bucket.value / maximum) * 100));
          return (
            <div className="dashboard-weekly-day" key={bucket.key}>
              <div className="dashboard-weekly-plot">
                <span className="dashboard-weekly-value">{referenceDate ? bucket.value : "—"}</span>
                <span className="dashboard-weekly-track" aria-hidden="true">
                  <span className="dashboard-weekly-bar" style={{ height: `${height}%` }} />
                </span>
              </div>
              <span className="dashboard-weekly-label">{bucket.label || "—"}</span>
            </div>
          );
        })}
      </div>
      <p className="dashboard-weekly-note">Counts reflect the recent activity events returned for this workspace.</p>
    </Card>
  );
}

export function RecentActivity({ activity, state, onImport }: {
  activity: DashboardActivityItem[];
  state: DashboardLoadState;
  onImport: () => void;
}) {
  const contentState = dashboardContentState(state, activity.length > 0);
  return (
    <Card className="dashboard-panel">
      <div className="dashboard-panel-heading"><div><span className="section-overline">LATEST EVENTS</span><h2>Recent activity</h2></div></div>
      {contentState === "loading" ? <ActivitySkeleton /> : contentState === "error" ? (
        <EmptyState title="Activity is unavailable" description="Use the dashboard retry action to check your recent sessions again." />
      ) : contentState === "empty" ? (
        <EmptyState title="No activity yet" description="Create a dataset session to see activity here." action={<Button onClick={onImport}>Import dataset</Button>} />
      ) : (
        <ol className="dashboard-activity-list">
          {activity.slice(0, 10).map((item) => (
            <li key={`${item.kind}-${item.id}`}>
              <span className="dashboard-activity-marker">
                {item.kind === "run" ? <Activity size={14} aria-hidden="true" /> : item.kind === "model" ? <Boxes size={14} aria-hidden="true" /> : <Clock3 size={14} aria-hidden="true" />}
              </span>
              <div className="dashboard-activity-copy"><strong>{item.title}</strong><span>{item.detail}</span></div>
              <time dateTime={item.created_at}>{formatTimestamp(item.created_at)}</time>
            </li>
          ))}
        </ol>
      )}
    </Card>
  );
}

export function RecentAnalyses({ runs, state }: { runs: DashboardRecentRun[]; state: DashboardLoadState }) {
  const contentState = dashboardContentState(state, runs.length > 0);
  return (
    <Card className="dashboard-panel">
      <div className="dashboard-panel-heading"><div><span className="section-overline">RUN HISTORY</span><h2>Recent analyses</h2></div></div>
      {contentState === "loading" ? <ActivitySkeleton /> : contentState === "error" ? (
        <EmptyState title="Run history is unavailable" description="Use the dashboard retry action to check your recent runs again." />
      ) : contentState === "empty" ? (
        <EmptyState title="No analyses yet" description="Start an analysis from a dataset session to see it here." illustration="/assets/illustrations/workflow.svg" />
      ) : (
        <ol className="dashboard-activity-list">
          {runs.slice(0, 5).map((run) => {
            const status = runStatus(run.status);
            return (
              <li key={run.id}>
                <span className="dashboard-activity-marker"><Activity size={14} aria-hidden="true" /></span>
                <div className="dashboard-activity-copy"><strong>{run.session_name}</strong><span><Badge tone={status.tone}>{status.label}</Badge></span></div>
                <time dateTime={run.updated_at}>{formatTimestamp(run.updated_at)}</time>
              </li>
            );
          })}
        </ol>
      )}
    </Card>
  );
}

export function RecentDatasets({ sessions, state, onImport }: {
  sessions: DashboardSession[];
  state: DashboardLoadState;
  onImport: () => void;
}) {
  const contentState = dashboardContentState(state, sessions.length > 0);
  return (
    <section id="recent-datasets" className="dashboard-datasets" aria-labelledby="recent-datasets-title">
      <div className="dashboard-section-heading">
        <div><span className="section-overline">YOUR DATA</span><h2 id="recent-datasets-title">Recent dataset sessions</h2></div>
        {contentState === "ready" && sessions.length > 0 && <span className="dashboard-count-note">Showing {Math.min(sessions.length, 5)} latest sessions</span>}
      </div>
      <Card className="dashboard-table-card">
        {contentState === "loading" ? <DatasetSkeleton /> : contentState === "error" ? (
          <EmptyState title="Datasets are unavailable" description="Use the dashboard retry action to check your sessions again." />
        ) : contentState === "empty" ? (
          <EmptyState title="No datasets yet" description="Import a dataset from a file, public URL, Kaggle, or the UCI Repository." action={<Button onClick={onImport}>Import dataset</Button>} />
        ) : (
          <div className="dashboard-table-scroll">
            <table className="dashboard-table">
              <thead><tr><th scope="col">Dataset</th><th scope="col">Status</th><th scope="col">Target</th><th scope="col">Task type</th><th scope="col">Last updated / created</th></tr></thead>
              <tbody>
                {sessions.slice(0, 5).map((session) => <SessionRow key={session.id} session={session} />)}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </section>
  );
}

function SessionRow({ session }: { session: DashboardSession }) {
  const status = sessionStatus(session.status);
  const rowCount = metadataCount(session.dataset_meta, "n_rows");
  const columnCount = metadataCount(session.dataset_meta, "n_columns");
  const sourceRowCount = metadataCount(nestedMetadata(session.dataset_meta, "loading_metadata"), "original_row_count");
  const timestamp = session.updated_at ?? session.created_at;
  const rowSummary = rowCount === null
    ? "Row count unavailable"
    : sourceRowCount !== null && sourceRowCount > rowCount
      ? `${new Intl.NumberFormat().format(rowCount)} loaded of ${new Intl.NumberFormat().format(sourceRowCount)} source rows`
      : `${new Intl.NumberFormat().format(rowCount)} loaded rows`;
  return (
    <tr>
      <th scope="row">
        <span className="dashboard-dataset-name">{session.name}</span>
        <span className="dashboard-dataset-meta">{rowSummary}{columnCount !== null && ` · ${columnCount} columns`}</span>
      </th>
      <td><Badge tone={status.tone}>{status.label}</Badge></td>
      <td>{session.target_column || "—"}</td>
      <td>{session.task_type || "—"}</td>
      <td><time dateTime={timestamp}>{formatTimestamp(timestamp)}</time><span className="dashboard-date-kind">{session.updated_at ? "Updated" : "Created"}</span></td>
    </tr>
  );
}

function metadataCount(metadata: Record<string, unknown> | undefined, key: string): number | null {
  const value = metadata?.[key];
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function nestedMetadata(metadata: Record<string, unknown> | undefined, key: string): Record<string, unknown> | undefined {
  const value = metadata?.[key];
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}

function sessionStatus(raw: string): { label: string; tone: "neutral" | "blue" | "green" | "amber" | "red" } {
  const value = raw.toLowerCase();
  if (value === "created" || value === "ready" || value === "completed") {
    return { label: value === "created" ? "Ready" : value[0].toUpperCase() + value.slice(1), tone: "green" };
  }
  if (value === "failed" || value === "error") return { label: "Failed", tone: "red" };
  if (value === "pending" || value === "processing" || value === "running") {
    return { label: value[0].toUpperCase() + value.slice(1), tone: "blue" };
  }
  return { label: "Status unknown", tone: "neutral" };
}

function runStatus(raw: string): { label: string; tone: "neutral" | "blue" | "green" | "amber" | "red" } {
  const labels: Record<string, { label: string; tone: "neutral" | "blue" | "green" | "amber" | "red" }> = {
    queued: { label: "Queued", tone: "blue" },
    running: { label: "Running", tone: "blue" },
    cancelling: { label: "Cancelling", tone: "amber" },
    awaiting_input: { label: "Awaiting input", tone: "amber" },
    awaiting_approval: { label: "Awaiting approval", tone: "amber" },
    succeeded: { label: "Succeeded", tone: "green" },
    partially_completed: { label: "Partially completed", tone: "amber" },
    failed: { label: "Failed", tone: "red" },
    cancelled: { label: "Cancelled", tone: "neutral" },
  };
  return labels[raw.toLowerCase()] ?? { label: "Status unknown", tone: "neutral" };
}

function formatTimestamp(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Date unavailable";
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function ActivitySkeleton() {
  return <div className="dashboard-skeleton-list" role="status" aria-label="Loading recent activity"><Skeleton /><Skeleton /><Skeleton /></div>;
}

function DatasetSkeleton() {
  return <div className="dashboard-dataset-skeleton" role="status" aria-label="Loading dataset sessions"><Skeleton /><Skeleton /><Skeleton /><Skeleton /></div>;
}
