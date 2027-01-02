// Strict run-outcome oracle for the Windows UI E2E (Batch 05).
//
// The previous oracle accepted generic page text ("completed" +
// "best/score") for Standard AutoML and, for the extra modes, an
// observed active phase plus any "completed" text. Both can
// false-pass on a previous run's restored monitor: the page can
// show an old Completed run while the new run never started, is
// still queued behind a dead worker, or failed off-screen.
//
// This oracle binds success to a run identity that did not exist
// before the start click: the run-monitor panel renders
// `Run · <code title="<full run id>">`, and results/reports links
// carry `run_id=`. Success requires (a) a NEW run id in the
// monitor snapshot, (b) the monitor's own terminal-success copy
// for that panel, and (c) a finished timestamp that is not
// "In progress". Generic completed text with no new id is never
// success; a new id with a terminal failure label is an error.

const RUN_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{7,}$/;

/** Parse run ids out of a DOM snapshot taken in the webview. */
export function parseRunIds({ codeTitles = [], hrefs = [] } = {}) {
  const ids = new Set();
  for (const title of codeTitles) {
    const value = String(title ?? "").trim();
    if (RUN_ID_PATTERN.test(value)) ids.add(value);
  }
  for (const href of hrefs) {
    try {
      const url = new URL(String(href), "http://tauri.localhost");
      const runId = url.searchParams.get("run_id");
      if (runId && RUN_ID_PATTERN.test(runId)) ids.add(runId);
    } catch {
      // Non-URL hrefs carry no run identity.
    }
  }
  return [...ids];
}

export function newRunIds(beforeIds, currentIds) {
  const before = new Set(beforeIds ?? []);
  return (currentIds ?? []).filter((id) => !before.has(id));
}

const FAILURE_LABEL =
  /\b(Partial success|partially_completed|Failed|Cancelled|Cancellation requested)\b/;
const SUCCESS_LABEL = /\bCompleted\b/;
const SUCCESS_COPY = /The run completed successfully\./;

/**
 * Decide the outcome of a run started after `beforeIds` was taken.
 * `monitorText` must be the run-monitor panel's own text (not the
 * whole page, whose history lists can contain other runs' labels).
 * Returns { kind: "success", runId } | { kind: "error", runId,
 * detail } | null (still pending / not yet identifiable).
 */
export function runOutcome({ beforeIds, currentIds, monitorText }) {
  const fresh = newRunIds(beforeIds, currentIds);
  if (fresh.length === 0) return null;
  const runId = fresh[0];
  const text = String(monitorText ?? "");
  if (FAILURE_LABEL.test(text)) {
    return { kind: "error", runId, detail: text.slice(0, 2000) };
  }
  const finished = /Finished ·\s*(?!In progress|Not recorded)\S/.test(text);
  if (SUCCESS_LABEL.test(text) && SUCCESS_COPY.test(text) && finished) {
    return { kind: "success", runId };
  }
  return null;
}

/**
 * Image-training panel outcome (Batch 05b). The training panel
 * renders `Run <code title="<full run id>"> · <pct>% · <n>
 * epoch(s) recorded` plus a status badge; it is not the
 * run-monitor panel, so it needs its own oracle with the same
 * discipline: success requires a NEW run id (not present before
 * the Start click), the panel's terminal "completed" status, and
 * at least one recorded epoch. A previous run's completed panel
 * can never pass. `expect` is "completed" or "cancelled" (the
 * cancel-path assertion); the opposite terminal state is an
 * error, not a pass.
 */
export function imageRunOutcome({ beforeIds, currentIds, panelText, expect = "completed" }) {
  const fresh = newRunIds(beforeIds, currentIds);
  if (fresh.length === 0) return null;
  const runId = fresh[0];
  const text = String(panelText ?? "");
  const epochs = /(\d+)\s+epoch\(s\) recorded/.exec(text);
  const epochCount = epochs ? Number(epochs[1]) : 0;
  const failed = /\b(failed|partially completed)\b/i.test(text);
  if (failed) return { kind: "error", runId, detail: text.slice(0, 2000) };
  const terminal = expect === "cancelled" ? /\bcancelled\b/i : /\bcompleted\b/i;
  const opposite = expect === "cancelled" ? /\bcompleted\b/i : /\bcancelled\b/i;
  if (opposite.test(text) && !terminal.test(text)) {
    return {
      kind: "error",
      runId,
      detail: `expected ${expect} but panel shows the opposite terminal state: ${text.slice(0, 1000)}`,
    };
  }
  if (!terminal.test(text)) return null;
  if (expect === "completed" && epochCount < 1) return null;
  return { kind: "success", runId, epochCount };
}

/** A downloaded report is proven only as a stable, real PDF. */
export function isStablePdf({ sizeBefore, sizeAfter, header }) {
  return (
    header === "%PDF-" &&
    Number.isFinite(sizeBefore) &&
    sizeBefore > 0 &&
    sizeBefore === sizeAfter
  );
}
