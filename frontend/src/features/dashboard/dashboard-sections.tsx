import Link from "next/link";
import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { Activity, ArrowRight, Boxes, CheckCircle2, CircleX, Clock3, Database, FlaskConical, ImagePlus, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EmptyState, Skeleton } from "@/components/ui/feedback";
import { Badge, Card } from "@/components/ui/surfaces";
import type { DashboardActivityItem, DashboardRecentRun, DashboardSession, DashboardSummary } from "@/types/api";
import { useLocale } from "@/features/i18n/locale-provider";
import { onboardingProgress } from "@/features/onboarding/sample-data";
import { shortId } from "@/lib/shared";
import { dashboardContentState, dashboardGreeting, dashboardMetricValues, dashboardProgress, dashboardRunStatus, dashboardStatusDistribution, dashboardWeeklyActivity, type DashboardLoadState } from "@/features/dashboard/dashboard-state";
import { currentLocale, formatNumber, formatDate } from "../i18n/locale.ts";

export type { DashboardLoadState } from "@/features/dashboard/dashboard-state";

export function DashboardHero({ onImport }: { onImport: () => void }) {
  const { t } = useLocale();
  return (
    <section className="card dashboard-hero" aria-labelledby="dashboard-title">
      <div>
        <p className="dashboard-eyebrow">{dashboardGreeting(new Date().getHours())} · {t("hero.eyebrow")}</p>
        <h1 id="dashboard-title">{t("hero.titleA")} <em>{t("hero.titleB")}</em></h1>
        <p className="dashboard-hero-description">{t("hero.description")}</p>
        <div className="dashboard-hero-actions">
          <Link className="button button-primary" href="/workspace/agent">{t("hero.trainFree")}</Link>
          <Button variant="outline" leadingIcon={<Database size={16} aria-hidden="true" />} onClick={onImport}>{t("hero.importTabular")}</Button>
          <Link className="button button-outline" href="/workspace/datasets?add=image"><ImagePlus size={16} aria-hidden="true" /> {t("hero.importImage")}</Link>
          <Link className="button button-ghost" href="/workspace/agent"><Sparkles size={16} aria-hidden="true" /> {t("hero.askAgent")}</Link>
        </div>
      </div>
    </section>
  );
}

export function DashboardOnboarding({ summary, onImport, onSampleTabular, onSampleImage, sampleBusy }: {
  summary: DashboardSummary | null;
  onImport: () => void;
  onSampleTabular: () => void;
  onSampleImage: () => void;
  sampleBusy: string;
}) {
  const { t } = useLocale();
  const progress = onboardingProgress(summary);
  const steps = [
    { done: progress.hasDataset, label: t("onboarding.step1") },
    { done: progress.hasRun, label: t("onboarding.step2") },
    { done: progress.hasModel, label: t("onboarding.step3") },
  ];
  return (
    <Card className="dashboard-panel dashboard-onboarding">
      <div className="dashboard-panel-heading">
        <div><h2>{t("onboarding.title")}</h2><p>{progress.completedSteps} / 3 · {t("onboarding.done")}</p></div>
      </div>
      <ol className="dashboard-start-list">
        {steps.map((step, index) => (
          <li key={step.label} aria-current={!step.done && steps.slice(0, index).every((s) => s.done) ? "step" : undefined}>
            <span className="dashboard-step" aria-hidden="true">{step.done ? <CheckCircle2 size={16} /> : index + 1}</span>
            <div><strong>{step.label}</strong>{step.done && <p>{t("onboarding.done")}</p>}</div>
            {index === 0 && !step.done && (
              <span className="dashboard-onboarding-actions">
                <Button size="compact" onClick={onImport}>{t("hero.importTabular")}</Button>
                <Button size="compact" variant="outline" loading={sampleBusy === "tabular"} disabled={Boolean(sampleBusy)} onClick={onSampleTabular}>{t("onboarding.sampleTabular")}</Button>
                <Button size="compact" variant="outline" loading={sampleBusy === "image"} disabled={Boolean(sampleBusy)} onClick={onSampleImage}>{t("onboarding.sampleImage")}</Button>
              </span>
            )}
            {index === 1 && progress.hasDataset && !step.done && (
              <Link className="button button-primary button-size-compact" href="/workspace/agent">{t("onboarding.openAgent")}</Link>
            )}
            {index === 2 && progress.hasModel && (
              <Link className="button button-outline button-size-compact" href="/workspace/playground"><FlaskConical size={14} aria-hidden="true" /> {t("onboarding.openPlayground")}</Link>
            )}
          </li>
        ))}
      </ol>
    </Card>
  );
}

export function DashboardMetrics({ summary, state }: { summary: DashboardSummary | null; state: DashboardLoadState }) {
  const metrics = dashboardMetricValues(summary, state);
  const cards = [
    { label: "Datasets", value: metrics.datasets, number: summary?.datasets_total, icon: <Database size={16} /> },
    { label: "Total runs", value: metrics.runs, number: summary?.runs_total, icon: <Activity size={16} /> },
    { label: "Completed", value: metrics.completed, number: summary?.runs_completed, icon: <CheckCircle2 size={16} /> },
    { label: "Failed", value: metrics.failed, number: summary?.runs_failed, icon: <CircleX size={16} /> },
    { label: "Active", value: metrics.active, number: summary?.runs_active, icon: <Clock3 size={16} /> },
    { label: "Models", value: metrics.models, number: summary?.models_total, icon: <Boxes size={16} /> },
  ];
  return <section className="dashboard-metrics" aria-label="Workspace overview" aria-busy={state === "loading"}>
    {cards.map((card) => <DashboardMetric key={card.label} {...card} animate={state === "ready"} />)}
  </section>;
}

function DashboardMetric({ label, value, number, icon, animate }: { label: string; value: string; number?: number; icon: React.ReactNode; animate: boolean }) {
  const [display, setDisplay] = useState<number | null>(null);
  useEffect(() => {
    if (!animate || number === undefined || !Number.isSafeInteger(number) || number < 0) return;
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / 1100);
      setDisplay(Math.round(number * (1 - (1 - progress) ** 3)));
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    const finish = () => { cancelAnimationFrame(frame); setDisplay(number); };
    if (motion.matches) finish();
    else frame = requestAnimationFrame(tick);
    const onMotion = () => { if (motion.matches) finish(); };
    motion.addEventListener("change", onMotion);
    return () => { cancelAnimationFrame(frame); motion.removeEventListener("change", onMotion); };
  }, [number, animate]);
  return <Card className="metric-card dashboard-metric">
    <div className="metric-topline"><span>{icon}{label}</span></div>
    <strong className="metric-value" aria-hidden="true">{animate && value !== "—" && display !== null ? formatNumber(currentLocale(), display) : value}</strong>
    <span className="sr-only">{value}</span>
  </Card>;
}

export function RecentAnalyses({ runs, state }: { runs: DashboardRecentRun[]; state: DashboardLoadState }) {
  const content = dashboardContentState(state, runs.length > 0);
  return <Card className="dashboard-panel dashboard-runs">
    <div className="dashboard-panel-heading">
      <div><h2>Recent runs</h2><p>Latest workspace runs</p></div>
      <Link className="button button-ghost button-size-compact" href="/workspace/runs">View all <ArrowRight size={14} aria-hidden="true" /></Link>
    </div>
    {content === "loading" ? <ActivitySkeleton /> : content === "error" ? <EmptyState title="Run history unavailable" description="Retry the dashboard request to load recent runs." /> :
      content === "empty" ? <EmptyState title="No runs yet" description="Start an analysis to see runs here." /> :
      <div className="dashboard-table-scroll" role="region" aria-label="Recent runs table" tabIndex={0}>
        <table className="dashboard-table">
          <thead><tr><th scope="col">Dataset / run</th><th scope="col">Status</th><th scope="col">Progress</th><th scope="col">Time</th></tr></thead>
          <tbody>{runs.map((run) => {
            const status = dashboardRunStatus(run.status);
            const progress = dashboardProgress(run.progress_percent);
            return <tr key={run.id}>
              <th scope="row"><span className="dashboard-dataset-name">{run.session_name || "Dataset unavailable"} {run.modality === "image" && <Badge tone="blue">Image</Badge>}</span>
                <Link className="dashboard-run-id" href={"/workspace/results?session_id=" + encodeURIComponent(run.session_id) + "&run_id=" + encodeURIComponent(run.id)} title={run.id}>Run {shortId(run.id)}</Link></th>
              <td data-label="Status"><StatusChip status={run.status} /></td>
              <td data-label="Progress"><div className={"dashboard-progress" + (status.tone === "running" ? " is-live" : "")}>
                <span className="dashboard-progress-track" aria-hidden="true"><span style={{ width: (progress ?? 0) + "%" }} /></span>
                <span>{progress === null ? "—" : Math.round(progress) + "%"}</span>
              </div></td>
              <td data-label="Time"><time dateTime={validDate(run.created_at)}>{formatTimestamp(run.created_at)}</time>
                <small>Updated {formatTimestamp(run.updated_at)}</small></td>
            </tr>;
          })}</tbody>
        </table>
      </div>}
  </Card>;
}

function StatusChip({ status }: { status: string }) {
  const presentation = dashboardRunStatus(status);
  return <span data-status={status} className={"dashboard-status dashboard-status-" + presentation.tone + (status === "running" ? " is-running" : "")}>
    <i aria-hidden="true" />{presentation.label}
  </span>;
}

export function RunsByStatus({ counts, state }: { counts: Record<string, number> | null; state: DashboardLoadState }) {
  const { total, entries } = dashboardStatusDistribution(counts);
  const [highlight, setHighlight] = useState<string | null>(null);
  const [tooltip, setTooltip] = useState<{ text: string; x: number; y: number } | null>(null);
  function showTooltip(entry: typeof entries[number], x: number, y: number) {
    setHighlight(entry.key);
    setTooltip({ text: entry.label + ": " + (entry.count ?? "Unavailable"), x, y });
  }
  function clearTooltip() { setHighlight(null); setTooltip(null); }
  return <Card className="dashboard-panel dashboard-distribution">
    <div className="dashboard-panel-heading"><div><h2>Runs by status</h2><p>{state === "ready" ? formatNumber(currentLocale(), total) + " runs in total" : "Run distribution"}</p></div></div>
    {state === "loading" ? <ActivitySkeleton /> : state === "error" ? <EmptyState title="Distribution unavailable" description="Retry the dashboard request to load statuses." /> :
      <div className="dashboard-donut-layout">
        <svg className="dashboard-donut" viewBox="0 0 140 140" role="img" aria-label={"Run status distribution, " + total + " runs. Counts are listed beside the chart."}>
          <circle cx="70" cy="70" r="54" className="dashboard-donut-track" fill="none" strokeWidth="16" />
          {entries.filter((entry) => entry.percent > 0).map((entry) => <circle key={entry.key} cx="70" cy="70" r="54" pathLength="100"
            className={"dashboard-donut-segment dashboard-status-" + entry.tone} fill="none" strokeWidth="16"
            strokeDasharray={entry.percent + " " + (100 - entry.percent)} strokeDashoffset={-entry.offset}
            transform="rotate(-90 70 70)" opacity={highlight && highlight !== entry.key ? 0.3 : 1}
            onMouseMove={(event) => showTooltip(entry, event.clientX, event.clientY)} onMouseLeave={clearTooltip} />)}
          <text x="70" y="69" textAnchor="middle" className="dashboard-donut-total">{formatNumber(currentLocale(), total)}</text>
          <text x="70" y="86" textAnchor="middle" className="dashboard-donut-label">RUNS</text>
        </svg>
        {entries.length ? <ul className="dashboard-legend">{entries.map((entry) => <li key={entry.key}>
          {/* FE-23: legend entries are not filters, so they are not
              buttons.  Hover still highlights the donut segment; the
              label and count are plain text for every input mode. */}
          <span className="dashboard-legend-item" onMouseEnter={(event) => showTooltip(entry, event.clientX, event.clientY)}
            onMouseMove={(event) => showTooltip(entry, event.clientX, event.clientY)} onMouseLeave={clearTooltip}>
            <span className={"dashboard-legend-dot dashboard-status-" + entry.tone} aria-hidden="true" />
            <span>{entry.label}</span><b>{entry.count === null ? "—" : formatNumber(currentLocale(), entry.count)}</b>
          </span>
        </li>)}</ul> : <p className="dashboard-muted">No run statuses yet.</p>}
      </div>}
    {tooltip && createPortal(<div className="dashboard-chart-tooltip" role="tooltip"
      style={{ left: Math.max(8, Math.min(tooltip.x + 14, window.innerWidth - 180)), top: Math.max(8, Math.min(tooltip.y + 14, window.innerHeight - 42)) }}>
      {tooltip.text}
    </div>, document.body)}
  </Card>;
}

export function RecentActivity({ activity, state, onImport }: { activity: DashboardActivityItem[]; state: DashboardLoadState; onImport: () => void }) {
  const content = dashboardContentState(state, activity.length > 0);
  const weekly = dashboardWeeklyActivity(activity, new Date());
  const weeklyMax = Math.max(1, ...weekly.map((bucket) => bucket.value));
  return <Card className="dashboard-panel">
    <div className="dashboard-panel-heading"><div><h2>Activity</h2><p>Datasets, runs and models</p></div></div>
    {content === "loading" ? <ActivitySkeleton /> : content === "error" ? <EmptyState title="Activity unavailable" description="Retry the dashboard request to load activity." /> :
      content === "empty" ? <EmptyState title="No activity yet" description="Import a dataset to get started." action={<Button onClick={onImport}>Import dataset</Button>} /> :
      <ol className="dashboard-activity-list">{activity.slice(0, 10).map((item) => <li key={item.kind + "-" + item.id}>
        <span className="dashboard-activity-marker" aria-hidden="true">{item.kind === "run" ? <Activity size={16} /> : item.kind === "model" ? <Boxes size={16} /> : <Database size={16} />}</span>
        <div className="dashboard-activity-copy"><strong>{item.title}</strong><span>{item.detail}</span></div>
        <time dateTime={validDate(item.created_at)}>{formatTimestamp(item.created_at)}</time>
      </li>)}</ol>}
    {content === "ready" && (
      <div className="dashboard-weekly" aria-label="Activity in the last seven days">
        {weekly.map((bucket) => (
          <span key={bucket.key} title={`${bucket.label}: ${bucket.value} events`}>
            <span className="dashboard-weekly-bar" style={{ height: `${Math.max(8, (bucket.value / weeklyMax) * 100)}%` }} />
            <small>{bucket.label}</small>
          </span>
        ))}
      </div>
    )}
  </Card>;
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
  const rowCount = session.row_count ?? metadataCount(session.dataset_meta, "n_rows");
  const columnCount = session.column_count ?? metadataCount(session.dataset_meta, "n_columns");
  const sourceRowCount = metadataCount(nestedMetadata(session.dataset_meta, "loading_metadata"), "original_row_count");
  const timestamp = session.updated_at ?? session.created_at;
  const isImage = session.modality === "image";
  const imageCount = session.total_images ?? metadataCount(session.dataset_meta, "total_images");
  const classCount = session.class_count ?? (Array.isArray(session.dataset_meta?.classes) ? session.dataset_meta.classes.length : null);
  const rowSummary = isImage
    ? `${imageCount === null ? "Image count unavailable" : `${formatNumber(currentLocale(), imageCount)} images`}${classCount !== null ? ` · ${classCount} classes` : ""}`
    : rowCount === null
    ? "Row count unavailable"
    : sourceRowCount !== null && sourceRowCount > rowCount
      ? `${formatNumber(currentLocale(), rowCount)} loaded of ${formatNumber(currentLocale(), sourceRowCount)} source rows`
      : `${formatNumber(currentLocale(), rowCount)} loaded rows`;
  return (
    <tr>
      <th scope="row">
        <span className="dashboard-dataset-name bidi-isolate" dir="auto">{session.name}</span>
        <span className="dashboard-dataset-meta">{rowSummary}{!isImage && columnCount !== null && ` · ${columnCount} columns`}</span>
      </th>
      <td data-label="Status"><Badge tone={status.tone}>{status.label}</Badge></td>
      <td data-label="Target">{isImage ? "Class folders" : session.target_column || "—"}</td>
      <td data-label="Task type">{isImage ? "Image classification" : session.task_type || "—"}</td>
      <td data-label="Last updated / created"><time dateTime={timestamp}>{formatTimestamp(timestamp)}</time><span className="dashboard-date-kind">{session.updated_at ? "Updated" : "Created"}</span></td>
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

function validDate(value: string | null | undefined): string | undefined {
  return value && !Number.isNaN(new Date(value).getTime()) ? value : undefined;
}

function formatTimestamp(value: string | null | undefined): string {
  if (!value) return "Date unavailable";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Date unavailable";
  return formatDate(currentLocale(), date, { dateStyle: "medium", timeStyle: "short" });
}

function ActivitySkeleton() {
  return <div className="dashboard-skeleton-list" role="status" aria-label="Loading recent activity"><Skeleton /><Skeleton /><Skeleton /></div>;
}

function DatasetSkeleton() {
  return <div className="dashboard-dataset-skeleton" role="status" aria-label="Loading dataset sessions"><Skeleton /><Skeleton /><Skeleton /><Skeleton /></div>;
}
