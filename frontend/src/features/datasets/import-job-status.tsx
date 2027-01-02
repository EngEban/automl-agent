"use client";

/**
 * Single asynchronous import job: live status/progress polling with
 * cancel/retry, shared by the tabular import dialog, the tabular upload
 * dialog, and the image dataset dialog. Carbon & Citrus tokens only.
 */
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/surfaces";
import {
  cancelDatasetImportJob,
  getDatasetImportJob,
  retryDatasetImportJob,
  type DatasetImportJobInfo,
} from "@/features/datasets/dataset-api";
import {
  canCancelImportJob,
  canRetryImportJob,
  importJobStatusLabel,
  isActiveImportJob,
} from "@/features/datasets/dataset-lifecycle-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import { createPollLoop } from "@/lib/polling";
import styles from "./dataset-versions-imports.module.css";

export function ImportJobStatus({
  token,
  job,
  onJobChange,
}: {
  token: string;
  job: DatasetImportJobInfo;
  onJobChange?: (job: DatasetImportJobInfo) => void;
}) {
  const [current, setCurrent] = useState(job);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const notifiedTerminal = useRef<string | null>(null);
  // Latest-callback ref: polling and terminal notification key off job
  // identity, so a new parent callback identity must not restart them,
  // but they must still call the current callback.
  const onJobChangeRef = useRef(onJobChange);
  useEffect(() => {
    onJobChangeRef.current = onJobChange;
  });

  // Callers key this component by job id, so a new job remounts with
  // fresh state instead of syncing props through an effect.
  // CR4-06: self-scheduling loop; unchanged progress or a transient
  // error never stops polling (errors back off, bounded).
  const jobId = current.id;
  const jobActive = isActiveImportJob(current);
  useEffect(() => {
    if (!jobActive) return;
    const controller = new AbortController();
    const loop = createPollLoop({
      intervalMs: 4000,
      // Batch 07: outlast a sidecar restart (cap 32s; 30 failures
      // ≈ 13 minutes) and report honestly instead of freezing.
      maxConsecutiveErrors: 30,
      run: async () => {
        const next = await getDatasetImportJob(token, jobId, controller.signal);
        setCurrent(next);
        setError("");
        onJobChangeRef.current?.(next);
        return isActiveImportJob(next);
      },
      onError: (err) => {
        if (!isApiCancelled(err)) {
          setError(
            err instanceof ApiError
              ? err.message
              : "Import status could not be refreshed.",
          );
        }
      },
      onGiveUp: () => {
        if (!controller.signal.aborted) {
          setError(
            "Import status could not be refreshed for an extended period, so live updates stopped. The import itself was not cancelled; reopen this dataset to check its current status.",
          );
        }
      },
    });
    loop.start();
    return () => {
      loop.stop();
      controller.abort();
    };
  }, [token, jobId, jobActive]);

  useEffect(() => {
    if (!isActiveImportJob(current)
      && notifiedTerminal.current !== current.id + current.status) {
      notifiedTerminal.current = current.id + current.status;
      onJobChangeRef.current?.(current);
    }
  }, [current]);

  async function act(action: "cancel" | "retry") {
    setBusy(action);
    setError("");
    try {
      const next = action === "cancel"
        ? await cancelDatasetImportJob(token, current.id)
        : await retryDatasetImportJob(token, current.id);
      setCurrent(next);
      onJobChange?.(next);
    } catch (err) {
      if (!isApiCancelled(err)) {
        setError(
          err instanceof ApiError ? err.message : "The import action could not be completed.",
        );
      }
    } finally {
      setBusy("");
    }
  }

  const progress = Math.min(100, Math.max(0, current.progress_percent));
  return (
    <div className={styles.job} aria-live="polite">
      <div className={styles.jobHeader}>
        <strong>{current.name || `${current.modality} ${current.source_kind} import`}</strong>
        <Badge tone={current.status === "succeeded" ? "green" : current.status === "failed" ? "red" : "neutral"}>
          {importJobStatusLabel(current.status)}
        </Badge>
      </div>
      <div
        className={styles.progressTrack}
        role="progressbar"
        aria-valuenow={progress}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label="Import progress"
      >
        <div className={styles.progressFill} style={{ width: `${progress}%` }} />
      </div>
      <p className={styles.note}>
        {current.modality} · {current.source_kind} · {progress}%
        {current.message ? ` · ${current.message}` : ""}
        {current.session_id ? ` · dataset session ${current.session_id}` : ""}
      </p>
      {current.error_message && (
        <Alert tone="error" title="Import failed">{current.error_message}</Alert>
      )}
      {error && <Alert tone="error" title="Import status">{error}</Alert>}
      {(canCancelImportJob(current) || canRetryImportJob(current)) && (
        <div className={styles.actions}>
          {canCancelImportJob(current) && (
            <Button type="button" variant="ghost" loading={busy === "cancel"}
              onClick={() => void act("cancel")}>
              Cancel import
            </Button>
          )}
          {canRetryImportJob(current) && (
            <Button type="button" variant="outline" loading={busy === "retry"}
              onClick={() => void act("retry")}>
              Retry import
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
