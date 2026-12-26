"use client";

/**
 * Shared dataset versions + asynchronous import jobs panel, mounted in
 * the existing dataset-details view for BOTH tabular and image datasets
 * (previously reachable only from the image panel). Carbon & Citrus.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/surfaces";
import {
  cancelDatasetImportJob,
  createDatasetVersion,
  listDatasetImportJobs,
  listDatasetVersions,
  retryDatasetImportJob,
  type DatasetImportJobInfo,
  type DatasetVersionInfo,
} from "@/features/datasets/dataset-api";
import {
  canCancelImportJob,
  canRetryImportJob,
  importJobStatusLabel,
  isActiveImportJob,
} from "@/features/datasets/dataset-lifecycle-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import styles from "./dataset-versions-imports.module.css";

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiError ? error.message || fallback : fallback;
}

export function DatasetVersionsImportsPanel({
  token,
  sessionId,
  modality,
}: {
  token: string;
  sessionId: string;
  modality: "tabular" | "image";
}) {
  const [versions, setVersions] = useState<DatasetVersionInfo[] | null>(null);
  const [jobs, setJobs] = useState<DatasetImportJobInfo[] | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    const [nextVersions, nextJobs] = await Promise.all([
      listDatasetVersions(token, sessionId, signal),
      listDatasetImportJobs(token, signal),
    ]);
    if (!mounted.current) return;
    setVersions(nextVersions);
    setJobs(nextJobs);
  }, [token, sessionId]);

  useEffect(() => {
    const controller = new AbortController();
    refresh(controller.signal).catch((err: unknown) => {
      if (!isApiCancelled(err) && mounted.current) {
        setError(errorMessage(err, "Dataset versions and import jobs could not be loaded."));
        setVersions((current) => current ?? []);
        setJobs((current) => current ?? []);
      }
    });
    return () => controller.abort();
  }, [refresh]);

  // Keep active import progress current without a manual refresh.
  const hasActiveJob = (jobs ?? []).some(isActiveImportJob);
  useEffect(() => {
    if (!hasActiveJob) return;
    const timer = window.setTimeout(() => {
      listDatasetImportJobs(token)
        .then((nextJobs) => {
          if (mounted.current) setJobs(nextJobs);
        })
        .catch(() => undefined);
    }, 5000);
    return () => window.clearTimeout(timer);
  }, [token, hasActiveJob, jobs]);

  async function run(action: string, fn: () => Promise<void>) {
    setBusy(action);
    setError("");
    try {
      await fn();
    } catch (err) {
      if (!isApiCancelled(err)) {
        setError(errorMessage(err, "The action could not be completed."));
      }
    } finally {
      if (mounted.current) setBusy("");
    }
  }

  return (
    <section
      aria-label="Dataset versions and import jobs"
      className={`dataset-detail-section ${styles.panel}`}
    >
      <h4>Versions &amp; import jobs</h4>
      <p className={styles.note}>
        Immutable {modality} dataset versions with lineage, plus your
        asynchronous import jobs with progress, cancellation, and retry.
        New background imports are created from the Import dataset dialog.
      </p>
      <div className={styles.actions}>
        <Button type="button" variant="outline" loading={busy === "refresh"}
          onClick={() => void run("refresh", () => refresh())}>
          Refresh
        </Button>
        <Button type="button" variant="outline" loading={busy === "snapshot"}
          onClick={() => void run("snapshot", async () => {
            await createDatasetVersion(token, sessionId);
            await refresh();
            setNotice("New immutable dataset version created.");
          })}>
          Snapshot version
        </Button>
      </div>
      {error && <Alert tone="error" title="Versions & import jobs">{error}</Alert>}
      {notice && <Alert tone="success" title="Done">{notice}</Alert>}
      {versions === null || jobs === null ? (
        <Skeleton />
      ) : (
        <>
          {versions.length === 0 ? (
            <EmptyState
              title="No dataset versions yet"
              description="Snapshot this dataset to record an immutable version with its fingerprint and lineage."
            />
          ) : (
            <ul className={styles.list} aria-label="Dataset versions">
              {versions.map((version) => (
                <li key={version.id}>
                  <span>
                    <strong>v{version.version_number}</strong> · {version.modality} ·{" "}
                    {version.source_type} · fingerprint{" "}
                    <code>{version.fingerprint.slice(0, 12)}…</code>
                  </span>
                  <span className={styles.note}>
                    {version.parent_version_id
                      ? `Parent version ${version.parent_version_id}`
                      : "Root version"}
                    {version.created_at ? ` · ${new Date(version.created_at).toLocaleString()}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          )}
          {jobs.length === 0 ? (
            <p className={styles.note}>No asynchronous import jobs yet.</p>
          ) : (
            <ul className={styles.list} aria-label="Import jobs">
              {jobs.slice(0, 10).map((job) => {
                const progress = Math.min(100, Math.max(0, job.progress_percent));
                return (
                  <li key={job.id}>
                    <span>
                      <strong>{job.name || `${job.modality} ${job.source_kind} import`}</strong>{" "}
                      <Badge tone={job.status === "succeeded" ? "green" : job.status === "failed" ? "red" : "neutral"}>
                        {importJobStatusLabel(job.status)}
                      </Badge>
                    </span>
                    <div
                      className={styles.progressTrack}
                      role="progressbar"
                      aria-valuenow={progress}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-label={`Import progress for ${job.name || job.id}`}
                    >
                      <div className={styles.progressFill} style={{ width: `${progress}%` }} />
                    </div>
                    <span className={styles.note}>
                      {job.modality} · {job.source_kind} · {progress}%
                      {job.message ? ` · ${job.message}` : ""}
                      {job.error_message ? ` · ${job.error_message}` : ""}
                    </span>
                    {(canCancelImportJob(job) || canRetryImportJob(job)) && (
                      <span className={styles.actions}>
                        {canCancelImportJob(job) && (
                          <Button type="button" variant="ghost" loading={busy === `cancel-${job.id}`}
                            onClick={() => void run(`cancel-${job.id}`, async () => {
                              await cancelDatasetImportJob(token, job.id);
                              setJobs(await listDatasetImportJobs(token));
                            })}>
                            Cancel
                          </Button>
                        )}
                        {canRetryImportJob(job) && (
                          <Button type="button" variant="ghost" loading={busy === `retry-${job.id}`}
                            onClick={() => void run(`retry-${job.id}`, async () => {
                              await retryDatasetImportJob(token, job.id);
                              setJobs(await listDatasetImportJobs(token));
                            })}>
                            Retry
                          </Button>
                        )}
                      </span>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </>
      )}
    </section>
  );
}
