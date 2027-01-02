"use client";
import { intlLocale } from "@/features/i18n/locale";

import { memo, useEffect, useRef, useState, useSyncExternalStore } from "react";
import Link from "next/link";
import { Activity, Check, CircleAlert, Clock3, Radio, RotateCw, X } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Card, StatusIndicator } from "@/components/ui/surfaces";
import { Modal } from "@/components/ui/modal";
import { formatRunDuration, observedRunStages, runDurationMilliseconds, runStatusPresentation, type RunStatusTone } from "@/features/agent-workspace/run-monitoring";
import type { AnalysisRunStatus, ExecutionProvenance, RunEventRead } from "@/types/api";
import type { RunStreamState } from "@/features/agent-workspace/use-run-monitor";
import { effectiveConfigurationRows, executionOriginLabel } from "@/features/agent-workspace/execution-provenance-view";
import { dimensionalityReductionNavigation } from "@/features/runs/runs-history-state";
import { compositeHistoryNavigation } from "@/features/runs/runs-history-state";
import { ApiError, apiRequest } from "@/lib/api/client";
import { CompositionStages } from "@/features/results/composite-run-results";
import { estimatedRemainingMilliseconds, shortId } from "@/lib/shared";
import { currentLocale, formatDate } from "../i18n/locale.ts";

type Tone = RunStatusTone;

function ExecutionProvenanceDetails({ provenance }: { provenance: ExecutionProvenance }) {
  const targetlessExecution = provenance.effective_configurations.some(
    (snapshot) => "operation_kind" in snapshot.configuration,
  );
  const anomalyExecution = provenance.effective_configurations.some(
    (snapshot) => "task_type" in snapshot.configuration && snapshot.configuration.task_type === "anomaly_detection",
  );
  const reductionExecution = provenance.effective_configurations.some(
    (snapshot) => "task_type" in snapshot.configuration && snapshot.configuration.task_type === "dimensionality_reduction",
  );
  const targetlessLabel = reductionExecution ? "Dimensionality reduction" : anomalyExecution ? "Anomaly detection" : "Clustering";
  const parentHref = provenance.rerun_of
    ? `/workspace/results?session_id=${encodeURIComponent(provenance.session_id)}&run_id=${encodeURIComponent(provenance.rerun_of)}`
    : null;
  const resultsHref = `/workspace/results?session_id=${encodeURIComponent(provenance.session_id)}&run_id=${encodeURIComponent(provenance.run_id)}`;
  const reportsHref = `/workspace/reports?session_id=${encodeURIComponent(provenance.session_id)}&run_id=${encodeURIComponent(provenance.run_id)}`;

  return (
    <section className="run-execution-provenance" aria-labelledby="run-execution-provenance-title">
      <div className="run-provenance-heading">
        <div><span className="section-overline">EXECUTION TRACEABILITY</span><h3 id="run-execution-provenance-title">Execution provenance</h3></div>
        <span>Schema v{provenance.schema_version}</span>
      </div>
      <dl className="run-provenance-summary">
        <div><dt>Origin</dt><dd>{executionOriginLabel(provenance.origin)}</dd></div>
        <div><dt>Training provider</dt><dd>{provenance.execution_provider_required ? "Required for Agent execution" : "Not required for training"}</dd></div>
        <div><dt>Run</dt><dd><Link href={resultsHref}>{targetlessExecution ? `View ${targetlessLabel.toLowerCase()} results` : "View run results"}</Link></dd></div>
        {provenance.experiment_ids.length > 0 && <div><dt>Experiments</dt><dd>{provenance.experiment_ids.map((id) => <span key={id}><Link href={resultsHref}>Open results</Link> · <code>{id}</code></span>)}</dd></div>}
        {parentHref && <div><dt>Rerun parent</dt><dd><Link href={parentHref}>{provenance.rerun_of}</Link></dd></div>}
        {provenance.planning && <div><dt>Planning provider</dt><dd>{provenance.planning.provider.provider_name} · {provenance.planning.provider.model_identifier} · Plan <code>{provenance.planning.plan_id}</code></dd></div>}
      </dl>
      {provenance.effective_configurations.map((snapshot, index) => (
        <article className="run-provenance-snapshot" key={snapshot.execution_id}>
          <div className="run-provenance-snapshot-heading">
            <strong>{provenance.effective_configurations.length > 1 ? `Effective configuration ${index + 1}` : "Effective configuration"}</strong>
            <span>Validated {formatTimestamp(snapshot.validated_at)} · <code>{snapshot.execution_id}</code></span>
          </div>
          <dl className="run-provenance-settings">
            {effectiveConfigurationRows(snapshot.configuration).map((row) => <div key={row.label}><dt>{row.label}</dt><dd>{row.value}</dd></div>)}
          </dl>
          {snapshot.execution_provider && <p className="run-provenance-provider">Execution provider · {snapshot.execution_provider.provider_name} · {snapshot.execution_provider.model_identifier}</p>}
        </article>
      ))}
      <div className="run-provenance-links"><Link href={resultsHref}>{targetlessExecution ? `${targetlessLabel} results and artifacts` : "Results and models"}</Link><Link href={reportsHref}>Reports</Link></div>
      <p className="run-provenance-limit">These records describe the validated execution settings and provider attribution. They support traceability and do not guarantee bit-for-bit reproduction across environments.</p>
    </section>
  );
}

function connectionLabel(state: RunStreamState, terminal: boolean): { label: string; tone: Tone } {
  if (terminal || state === "closed") return { label: "Activity complete", tone: "neutral" };
  switch (state) {
    case "loading": return { label: "Loading activity", tone: "neutral" };
    case "connecting": return { label: "Connecting", tone: "info" };
    case "connected": return { label: "Live events", tone: "success" };
    case "reconnecting": return { label: "Reconnecting", tone: "warning" };
    case "disconnected": return { label: "Disconnected", tone: "warning" };
    case "error": return { label: "Monitoring unavailable", tone: "error" };
    default: return { label: "Waiting for events", tone: "neutral" };
  }
}

function eventTitle(eventType: string): string {
  const labels: Record<string, string> = {
    "run.created": "Run created",
    "run.queued": "Run queued",
    "run.started": "Analysis started",
    "run.awaiting_input": "Input needed",
    "run.awaiting_approval": "Approval needed",
    "run.cancellation_requested": "Cancellation requested",
    "run.succeeded": "Run completed",
    "run.partially_completed": "Run partially completed",
    "run.failed": "Run failed",
    "run.cancelled": "Run cancelled",
  };
  return labels[eventType] ?? (eventType.endsWith(".completed") ? "Step completed" : eventType.endsWith(".started") ? "Step started" : "Run activity");
}

function stageLabel(value: string): string {
  return value
    .split(/[._-]/)
    .filter(Boolean)
    .map((word) => `${word.slice(0, 1).toUpperCase()}${word.slice(1)}`)
    .join(" ");
}

function eventTone(event: RunEventRead): Tone {
  if (event.event_type.includes("failed") || event.payload.success === false) return "error";
  if (event.event_type.includes("cancelled") || event.event_type === "run.cancellation_requested" || event.event_type === "run.partially_completed" || event.event_type === "run.awaiting_input" || event.event_type === "run.awaiting_approval") return "warning";
  if (event.event_type.includes("succeeded") || event.event_type.endsWith(".completed")) return "success";
  if (event.event_type.endsWith(".started") || event.event_type === "run.queued" || event.event_type === "run.created") return "info";
  return "neutral";
}

function formatTimestamp(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Time unavailable"
    : formatDate(currentLocale(), date, { dateStyle: "medium", timeStyle: "short" });
}

function safeMetadata(event: RunEventRead): string[] {
  const items: string[] = [];
  if (event.payload.success === true) items.push("Step completed");
  else if (event.payload.success === false) items.push("Step did not complete");
  if (typeof event.payload.agent_status === "string") items.push(`Agent status: ${stageLabel(event.payload.agent_status)}`);
  if (typeof event.payload.analysis_status === "string") items.push(`Analysis: ${stageLabel(event.payload.analysis_status)}`);
  if (event.payload.operation_still_running === true) items.push("Operation continues in the backend");
  if (typeof event.payload.error_code === "string") items.push("The backend reported an execution error");
  return items;
}

function RunStageSummary({ run, events }: { run: AnalysisRunStatus | null; events: RunEventRead[] }) {
  const stages = observedRunStages(run, events);
  if (stages.length === 0) return null;
  return (
    <section className="run-stage-summary" aria-labelledby="run-stage-summary-title">
      <div className="run-stage-summary-heading"><span className="section-overline">OBSERVED STAGES</span><h3 id="run-stage-summary-title">Execution progress</h3></div>
      <ol className="run-stage-list">
        {stages.map((stage) => (
          <li className={`run-stage run-stage-${stage.state}`} key={stage.key}>
            <span className="run-stage-marker" aria-hidden="true" />
            <div className="run-stage-copy"><strong>{stageLabel(stage.key)}</strong><span>{stage.state === "active" ? "In progress" : stage.state === "completed" ? "Completed" : stage.state === "failed" ? "Failed" : stage.state === "cancelled" ? "Cancelled" : "Waiting"}</span></div>
            {stage.progressPercent !== null && <span className="run-stage-progress">{stage.progressPercent}%</span>}
          </li>
        ))}
      </ol>
    </section>
  );
}

const EVENT_DISPLAY_CAP = 200;

const ActivityTimeline = memo(function ActivityTimeline({ events }: { events: RunEventRead[] }) {
  const scrollRef = useRef<HTMLOListElement>(null);
  const nearBottomRef = useRef(true);
  const [visibleCount, setVisibleCount] = useState(EVENT_DISPLAY_CAP);
  // CR4-16: render only the latest events by default; older ones
  // load on demand instead of mounting up to 10,000 DOM rows.
  const visibleEvents = events.length > visibleCount
    ? events.slice(events.length - visibleCount)
    : events;
  const hiddenCount = events.length - visibleEvents.length;

  useEffect(() => {
    const list = scrollRef.current;
    if (list && nearBottomRef.current) list.scrollTop = list.scrollHeight;
  }, [events]);

  return (
    <ol
      className="run-event-timeline"
      ref={scrollRef}
      aria-label="Run activity events"
      onScroll={(event) => {
        const list = event.currentTarget;
        nearBottomRef.current = list.scrollHeight - list.scrollTop - list.clientHeight < 72;
      }}
    >
      {hiddenCount > 0 && (
        <li className="run-event run-event-more">
          <Button type="button" variant="outline" onClick={() => setVisibleCount((count) => count + EVENT_DISPLAY_CAP)}>
            Show {Math.min(hiddenCount, EVENT_DISPLAY_CAP)} earlier events ({hiddenCount} hidden)
          </Button>
        </li>
      )}
      {visibleEvents.map((event) => {
        const tone = eventTone(event);
        const metadata = safeMetadata(event);
        const hasProgress = Number.isFinite(event.progress_percent) && event.progress_percent > 0 && event.progress_percent <= 100;
        return (
          <li className={`run-event run-event-${tone}`} key={event.id}>
            <span className="run-event-marker" aria-hidden="true">
              {tone === "success" ? <Check size={13} /> : tone === "error" ? <CircleAlert size={13} /> : tone === "warning" ? <Clock3 size={13} /> : <Activity size={13} />}
            </span>
            <article className="run-event-card">
              <div className="run-event-heading">
                <strong>{eventTitle(event.event_type)}</strong>
                <span>#{event.sequence}</span>
              </div>
              {event.step && <span className="run-event-step">Stage · {stageLabel(event.step)}</span>}
              {event.message && <p>{event.message}</p>}
              {metadata.length > 0 && <div className="run-event-metadata">{metadata.map((item) => <span key={item}>{item}</span>)}</div>}
              <footer>
                <time dateTime={event.created_at}>{formatTimestamp(event.created_at)}</time>
                {hasProgress && <span>{event.progress_percent}% at this event</span>}
              </footer>
            </article>
          </li>
        );
      })}
    </ol>
  );
});

/** CR4-16: the 1s clock re-renders only this label, not the panel. */
function RunDurationLabel({ run, isActive }: { run: AnalysisRunStatus; isActive: boolean }) {
  const [now, setNow] = useState(0);
  useEffect(() => {
    if (!isActive || !run.started_at) return;
    const update = () => setNow(Date.now());
    const initial = window.setTimeout(update, 0);
    const interval = window.setInterval(update, 1_000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(interval);
    };
  }, [isActive, run.id, run.started_at]);
  const duration = runDurationMilliseconds(
    run.started_at, run.finished_at, isActive && now > 0 ? now : undefined,
  );
  return <>{formatRunDuration(duration)}</>;
}

function RunEtaLabel({ run, progress, isActive }: { run: AnalysisRunStatus; progress: number | null; isActive: boolean }) {
  const [now, setNow] = useState(0);
  useEffect(() => {
    if (!isActive) return;
    const update = () => setNow(Date.now());
    const initial = window.setTimeout(update, 0);
    const interval = window.setInterval(update, 5_000);
    return () => { window.clearTimeout(initial); window.clearInterval(interval); };
  }, [isActive]);
  const etaMs = now > 0
    ? estimatedRemainingMilliseconds(runDurationMilliseconds(run.started_at, null, now), progress)
    : null;
  if (etaMs === null) return null;
  return <p className="run-eta">About {formatRunDuration(etaMs)} left (rough estimate from current pace).</p>;
}

export function RunMonitorPanel({
  accessToken,
  run,
  runId,
  sessionName,
  events,
  streamState,
  isLoading,
  error,
  historyWarning,
  cancelNotice,
  isCancelling,
  canCancel,
  onReconnect,
  onCancel,
}: {
  accessToken: string | null;
  run: AnalysisRunStatus | null;
  runId: string;
  sessionName: string;
  events: RunEventRead[];
  streamState: RunStreamState;
  isLoading: boolean;
  error: string;
  historyWarning: string;
  cancelNotice: string;
  isCancelling: boolean;
  canCancel: boolean;
  onReconnect: () => void;
  onCancel: () => void;
}) {
  const [confirmCancel, setConfirmCancel] = useState(false);
  const [approving, setApproving] = useState(false);
  const [approvalError, setApprovalError] = useState("");
  const status = run ? runStatusPresentation(run.status) : null;
  const terminal = run ? ["succeeded", "partially_completed", "failed", "cancelled"].includes(run.status) : false;
  const connection = connectionLabel(streamState, terminal);
  const progress = run && Number.isFinite(run.progress_percent) && run.progress_percent >= 0 && run.progress_percent <= 100
    ? run.progress_percent
    : null;
  const userResponse = run?.user_response ?? null;
  const reduction = userResponse?.dimensionality_reduction;
  const reductionLinks = reduction ? dimensionalityReductionNavigation(reduction.session_id, reduction.run_id, reduction.model_artifact_id) : null;
  const composite = userResponse?.composition;
  const compositeLinks = composite && composite.run_id === run?.id && composite.session_id === run.session_id
    ? compositeHistoryNavigation({ id: composite.run_id, session_id: composite.session_id }) : null;
  const pendingReduction = run?.status === "awaiting_approval" ? run.pending_dimensionality_reduction_plan : null;
  const pendingComposition = run?.status === "awaiting_approval" ? run.pending_composition_plan : null;
  const pendingImage = run?.status === "awaiting_approval" ? run.pending_image_plan : null;
  const approveReduction = async () => {
    const planId = pendingReduction?.plan_id ?? pendingComposition?.plan_id ?? pendingImage?.plan_id;
    if (!accessToken || !run || !planId || approving) return;
    setApproving(true);
    setApprovalError("");
    try {
      await apiRequest<{ run_id: string; status: string }, { plan_id: string }>(`/runs/${encodeURIComponent(run.id)}/approve`, {
        method: "POST", token: accessToken, body: { plan_id: planId },
      });
      onReconnect();
    } catch (error) {
      setApprovalError(error instanceof ApiError ? error.message : "The plan could not be approved. Refresh the run and try again.");
    } finally { setApproving(false); }
  };
  const visibleResults = userResponse?.results.filter((result) =>
    (result.href.startsWith("/workspace/results?") || result.href.startsWith("/workspace/reports?"))
    && !result.href.startsWith("//")
    && !result.href.includes("\\"),
  ) ?? [];
  const isActive = run !== null && ["queued", "running", "cancelling", "awaiting_input", "awaiting_approval"].includes(run.status);
  // PUX-16: notify on completion (opt-in), and reflect state in the
  // tab title so a background tab still communicates.
  const [notifyOverride, setNotifyOverride] = useState<boolean | null>(null);
  const permissionGranted = useSyncExternalStore(
    () => () => undefined,
    () => typeof Notification !== "undefined" && Notification.permission === "granted",
    () => false,
  );
  const notifyEnabled = notifyOverride ?? permissionGranted;
  const setNotifyEnabled = setNotifyOverride;
  const previousStatusRef = useRef<string | null>(null);
  useEffect(() => {
    if (!run) return;
    const previous = previousStatusRef.current;
    previousStatusRef.current = run.status;
    const originalTitle = document.title.replace(/^\(\d+%?\) |^✓ |^✕ /, "");
    if (isActive) {
      document.title = progress !== null ? `(${Math.round(progress)}%) ${originalTitle}` : originalTitle;
    } else if (terminal && previous && previous !== run.status) {
      document.title = `${run.status === "succeeded" ? "✓" : "✕"} ${originalTitle}`;
      if (notifyEnabled && document.hidden) {
        try {
          new Notification(`Melyron run ${run.status.replaceAll("_", " ")}`, {
            body: `${sessionName} · Run ${shortId(run.id)}`,
          });
        } catch {
          // Notification construction can fail on some platforms.
        }
      }
    }
    return () => { document.title = originalTitle; };
  }, [run, isActive, terminal, progress, notifyEnabled, sessionName]);

  return (
    <Card className="run-monitor-panel" aria-label="Run monitoring">
      <header className="run-monitor-header">
        <div className="run-monitor-title-row">
          <span className="run-monitor-icon"><Activity size={16} aria-hidden="true" /></span>
          <div className="run-monitor-title-copy"><span className="section-overline">RUN ACTIVITY</span><h2>Live run monitor</h2></div>
          <StatusIndicator label={connection.label} tone={connection.tone} />
        </div>
        <div className="run-monitor-runline">
          {status && <StatusIndicator label={status.label} tone={status.tone} />}
          <span>Dataset · {sessionName}</span>
          <span>Run · <code title={run?.id ?? runId}>{shortId(run?.id ?? runId)}</code></span>
          {run?.provider_attributions?.map((attribution) => (
            <span key={`${attribution.resolved_at}-${attribution.profile_id ?? attribution.provider_id}`}>
              Provider · {attribution.profile_name || attribution.provider_name} · {attribution.model_identifier}
            </span>
          ))}
        </div>
        {run && <div className="run-monitor-runline run-monitor-timing">
          <span>Started · {run.started_at ? formatTimestamp(run.started_at) : "Not recorded"}</span>
          <span>Finished · {run.finished_at ? formatTimestamp(run.finished_at) : terminal ? "Not recorded" : "In progress"}</span>
          <span>Duration · <RunDurationLabel run={run} isActive={isActive} /></span>
          {run.current_step && <span>Current stage · {stageLabel(run.current_step)}</span>}
        </div>}
        {run && status && <p className="run-monitor-description">{status.description}</p>}
        {run?.composition_provenance && <CompositionStages run={run} />}
        {progress !== null && (
          <div className="run-progress-block">
            <div><span>Progress</span><strong>{progress}%</strong></div>
            <progress max={100} value={progress} aria-label={`Run progress ${progress} percent`} />
            {isActive && run && <RunEtaLabel run={run} progress={progress} isActive={isActive} />}
          </div>
        )}
        <div className="run-monitor-actions">
          {visibleResults.map((result) => <Link className="button button-outline" href={result.href} key={result.href}>{result.label}</Link>)}
          {run && !userResponse && (terminal || run.status === "awaiting_input" || run.status === "awaiting_approval") && (
            <Button type="button" variant="outline" leadingIcon={<RotateCw size={14} />} onClick={onReconnect}>
              Refresh run outcome
            </Button>
          )}
          {(streamState === "disconnected" || streamState === "error") && !terminal && (
            <Button type="button" variant="outline" leadingIcon={<RotateCw size={14} />} onClick={onReconnect}>Reconnect</Button>
          )}
          {isActive && typeof Notification !== "undefined" && Notification.permission === "default" && !notifyEnabled && (
            <Button type="button" variant="outline" onClick={() => {
              void Notification.requestPermission().then((permission) => setNotifyEnabled(permission === "granted"));
            }}>
              Notify me when done
            </Button>
          )}
          {canCancel && (
            <Button type="button" variant="destructive" disabled={isCancelling} leadingIcon={<X size={14} />} onClick={() => setConfirmCancel(true)}>
              Cancel run
            </Button>
          )}
        </div>
      </header>

      {error && <div className="run-monitor-alert"><Alert tone="error" title="Run monitoring issue">{error}</Alert></div>}
      {historyWarning && <div className="run-monitor-alert"><Alert tone="warning" title="Activity history notice">{historyWarning}</Alert></div>}
      {cancelNotice && <div className="run-monitor-alert"><Alert tone="info" title="Cancellation response">{cancelNotice}</Alert></div>}
      {pendingReduction && <section className="run-user-response" aria-label="Dimensionality reduction plan">
        <h3>Review dimensionality reduction plan</h3>
        <p>Estimator · {pendingReduction.options.estimator_id}</p>
        <p>Features · {Array.isArray(pendingReduction.options.feature_columns) ? pendingReduction.options.feature_columns.join(", ") : "All eligible features"}</p>
        <pre>{JSON.stringify({ parameters: pendingReduction.options.estimator_parameters, preprocessing: pendingReduction.options.preprocessing }, null, 2)}</pre>
        <Button type="button" disabled={!accessToken || approving} loading={approving} onClick={() => void approveReduction()}>Approve plan and run</Button>
        {approvalError && <Alert tone="error" title="Approval unavailable">{approvalError}</Alert>}
      </section>}
      {pendingImage && <section className="run-user-response" aria-label="Image training plan">
        <h3>Review image training plan</h3>
        <p>{pendingImage.architecture} · {pendingImage.training_mode} · {pendingImage.epochs} epochs · batch {pendingImage.batch_size} · {pendingImage.image_size}px</p>
        <p>Classes · {pendingImage.class_names.join(", ")}</p>
        <pre>{JSON.stringify({ augmentation: pendingImage.augmentation }, null, 2)}</pre>
        <p>Training starts only after you approve this exact plan.</p>
        <Button type="button" disabled={!accessToken || approving} loading={approving} onClick={() => void approveReduction()}>Approve image plan and run</Button>
        {approvalError && <Alert tone="error" title="Approval unavailable">{approvalError}</Alert>}
      </section>}
      {pendingComposition && <section className="run-user-response" aria-label="Composite plan">
        <h3>Review reduction and clustering plan</h3>
        <p>Dataset · {pendingComposition.configuration.session_id}</p>
        <p>Features · {pendingComposition.configuration.feature_columns.join(", ")}</p>
        <pre>{JSON.stringify({
          preprocessing: pendingComposition.configuration.preprocessing,
          stages: pendingComposition.configuration.stages,
          resources: pendingComposition.configuration.resource_limits,
        }, null, 2)}</pre>
        <Button type="button" disabled={!accessToken || approving} loading={approving} onClick={() => void approveReduction()}>Approve plan and run</Button>
        {approvalError && <Alert tone="error" title="Approval unavailable">{approvalError}</Alert>}
      </section>}

      {userResponse && <section className="run-user-response" aria-labelledby="run-user-response-title">
        <div><span className="section-overline">RUN OUTCOME</span><h3 id="run-user-response-title">{userResponse.outcome === "partial" ? "Partially completed" : userResponse.outcome === "failed" ? "Run outcome" : userResponse.outcome === "awaiting_input" ? "More information needed" : userResponse.outcome === "awaiting_approval" ? "Approval needed" : userResponse.outcome === "cancelled" ? "Run cancelled" : userResponse.outcome === "answered" ? "Response" : "Completed work"}</h3></div>
        <p>{userResponse.summary}</p>
        {userResponse.achievements.length > 0 && <ul>{userResponse.achievements.map((item) => <li key={item}>{item}</li>)}</ul>}
        {userResponse.limitations.length > 0 && <div className="run-user-response-limitations"><strong>Limitations</strong><ul>{userResponse.limitations.map((item) => <li key={item}>{item}</li>)}</ul></div>}
        {userResponse.next_action && <p className="run-user-response-next"><strong>Next step:</strong> {userResponse.next_action}</p>}
        {reduction && <details><summary>Dimensionality reduction details</summary>
          <p>{reduction.estimator_name} · {reduction.fitted_row_count.toLocaleString(intlLocale(currentLocale()))} fitted rows · {reduction.raw_selected_feature_count} raw features · {reduction.prepared_feature_count} prepared · {reduction.output_component_count} components</p>
          <p>Components · {reduction.output_component_names.join(", ")}</p>
          <p>Report · {reduction.report_available ? "Available" : "Unavailable"} · Notebook · {reduction.notebook_available ? "Available" : "Unavailable"}</p>
          {reduction.warnings.length > 0 && <ul>{reduction.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul>}
          <pre>{JSON.stringify({ diagnostics: reduction.diagnostics, resources: reduction.resource_usage }, null, 2)}</pre>
        </details>}
        {reductionLinks && <div className="run-user-response-links">
          <Link href={reductionLinks.visualizationHref}>Visualization Lab</Link>
          {reductionLinks.playgroundHref && <Link href={reductionLinks.playgroundHref}>Playground</Link>}
        </div>}
        {composite && compositeLinks && <details><summary>Composite details</summary>
          <p>{composite.dr_estimator_id} + {composite.clustering_estimator_id}</p>
          <p>{composite.fitted_row_count ?? "Unavailable"} fitted rows · {composite.prepared_feature_count ?? "Unavailable"} prepared features · {composite.dr_component_count ?? "Unavailable"} components</p>
          <p>{Object.entries(composite.cluster_summary).map(([name, value]) => `${name}: ${value}`).join(" · ")}</p>
          <p>Report · {composite.report_available ? "Available" : "Unavailable"} · Notebook · {composite.notebook_available ? "Available" : "Unavailable"}</p>
          {composite.warnings.map((warning, index) => <p key={index}>{warning}</p>)}
          <Link href={compositeLinks.visualizationHref}>Visualization Lab</Link>
        </details>}
        {visibleResults.length > 0 && <div className="run-user-response-links">{visibleResults.map((result) => <Link href={result.href} key={result.href}>{result.label}</Link>)}</div>}
      </section>}
      {!userResponse && run?.error_message && <div className="run-monitor-alert"><Alert tone="error" title="Run outcome">{run.error_message}</Alert></div>}

      {run?.execution_provenance && <ExecutionProvenanceDetails provenance={run.execution_provenance} />}

      <div className="run-monitor-body">
        <RunStageSummary run={run} events={events} />
        <div className="run-timeline-heading">
          <div><span className="section-overline">PERSISTED EVENTS</span><h3>Activity timeline</h3></div>
          <span>{events.length} {events.length === 1 ? "event" : "events"}</span>
        </div>
        {isLoading ? (
          <div className="run-timeline-loading" aria-label="Loading run activity"><span /><span /><span /></div>
        ) : events.length > 0 ? (
          <ActivityTimeline events={events} />
        ) : (
          <div className="run-timeline-empty">
            <Radio size={18} aria-hidden="true" />
            <strong>{terminal ? "No activity events were recorded" : "Waiting for the first run event"}</strong>
            <span>{terminal ? "The backend returned no persisted events for this run." : "New events will appear here as the backend records them."}</span>
          </div>
        )}
      </div>

      <Modal open={confirmCancel} onClose={() => setConfirmCancel(false)} title="Cancel this run?">
        <div className="run-cancel-dialog">
          <p>Cancellation is sent to the backend and may wait for the current operation to reach a safe checkpoint.</p>
          <p>The run will remain active until the backend confirms cancellation.</p>
          <div className="run-cancel-actions">
            <Button type="button" variant="ghost" disabled={isCancelling} onClick={() => setConfirmCancel(false)}>Keep running</Button>
            <Button type="button" variant="destructive" loading={isCancelling} onClick={() => { setConfirmCancel(false); onCancel(); }}>Confirm cancellation</Button>
          </div>
        </div>
      </Modal>
    </Card>
  );
}
