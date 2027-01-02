"use client";

import { desktopAwareSessionMessage } from "@/lib/runtime";
import { useEffect, useRef, useState } from "react";
import { DATASET_NAME_MAX_LENGTH } from "@/lib/validation";
import type { ChangeEvent, FormEvent } from "react";
import {
  ApiError,
  ApiNetworkError,
  ApiTimeoutError,
  isApiCancelled,
} from "@/lib/api/client";
import type { UploadProgress } from "@/lib/api/upload-transport";
import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/feedback";
import { Modal } from "@/components/ui/modal";
import { CheckboxField, TextInput } from "@/components/ui/form-controls";
import { useAuth } from "@/features/auth/auth-provider";
import { uploadDatasetSession } from "@/features/dashboard/dashboard-api";
import {
  createDatasetImportUploadJob,
  type DatasetImportJobInfo,
} from "@/features/datasets/dataset-api";
import { ImportJobStatus } from "@/features/datasets/import-job-status";
import {
  clearPendingUpload,
  ensurePendingUpload,
  isConfirmedUploadSession,
  matchesUploadSelection,
  readPendingUpload,
  uploadFailureOutcome,
  uploadFailureMessage,
  uploadProgressStage,
  UploadSubmissionGate,
} from "@/features/dashboard/upload-operation";
import type {
  PendingUploadOperation,
  UploadSelection,
} from "@/features/dashboard/upload-operation";
import type { SessionDetails } from "@/types/api";

const SUPPORTED_EXTENSIONS = new Set(["csv", "tsv", "json", "jsonl", "xlsx", "xls"]);
type UploadStage = "idle" | "uploading" | "processing" | "success" | "error" | "cancelled";

function newIdempotencyKey(): string {
  const source = globalThis.crypto;
  if (typeof source.randomUUID === "function") return source.randomUUID();
  const bytes = source.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function selectionFor(file: File, name: string, targetColumn: string): UploadSelection {
  return {
    fileName: file.name,
    fileSize: file.size,
    fileLastModified: file.lastModified,
    name: name.trim(),
    targetColumn: targetColumn.trim(),
  };
}

export function UploadDatasetDialog({
  open,
  token,
  onClose,
  onCreated,
  onJobsChanged,
}: {
  open: boolean;
  token: string;
  onClose: () => void;
  onCreated: (session: SessionDetails) => void;
  onJobsChanged?: () => void;
}) {
  const { logout, user } = useAuth();
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [nameEdited, setNameEdited] = useState(false);
  const [targetColumn, setTargetColumn] = useState("");
  const [fileError, setFileError] = useState("");
  const [nameError, setNameError] = useState("");
  const [requestError, setRequestError] = useState("");
  const [pendingOperation, setPendingOperation] = useState<PendingUploadOperation | null>(null);
  const [pendingStateError, setPendingStateError] = useState(false);
  const [conflictCanReset, setConflictCanReset] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [stage, setStage] = useState<UploadStage>("idle");
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const [fileInputVersion, setFileInputVersion] = useState(0);
  const [asyncImport, setAsyncImport] = useState(false);
  const [importJob, setImportJob] = useState<DatasetImportJobInfo | null>(null);
  const submitGate = useRef(new UploadSubmissionGate());
  const controllerRef = useRef<AbortController | null>(null);
  const mounted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      controllerRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    let active = true;
    void Promise.resolve()
      .then(() => user?.id ? readPendingUpload(window.localStorage, user.id) : null)
      .then((pending) => {
        if (!active) return;
        setPendingOperation(pending);
        setPendingStateError(false);
        if (pending) {
          setName((current) => current || pending.selection.name);
          setNameEdited(true);
          setTargetColumn((current) => current || pending.selection.targetColumn);
        }
      })
      .catch(() => {
        if (active) setPendingStateError(true);
      });
    return () => { active = false; };
  }, [user?.id]);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.currentTarget.files?.[0] ?? null;
    setFile(selected);
    setFileError("");
    setRequestError("");
    if (selected && !nameEdited) setName(selected.name.replace(/\.[^.]+$/, "").slice(0, DATASET_NAME_MAX_LENGTH));
  }

  function closeDialog() {
    if (submitting) controllerRef.current?.abort();
    if (stage === "success") {
      setFile(null);
      setName("");
      setNameEdited(false);
      setTargetColumn("");
      setFileError("");
      setNameError("");
      setRequestError("");
      setProgress(null);
      setStage("idle");
      setFileInputVersion((current) => current + 1);
    }
    onClose();
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!submitGate.current.tryStart()) return;
    setRequestError("");

    const extension = file?.name.split(".").pop()?.toLowerCase();
    if (!file) {
      setFileError("Choose a dataset file to upload.");
      submitGate.current.release();
      return;
    }
    if (!extension || !SUPPORTED_EXTENSIONS.has(extension)) {
      setFileError("Choose a CSV, TSV, JSON, JSONL, XLSX, or XLS file.");
      submitGate.current.release();
      return;
    }
    if (file.size > 200 * 1024 * 1024) {
      setFileError("This file exceeds the 200 MB upload limit.");
      submitGate.current.release();
      return;
    }
    if (!name.trim()) {
      setNameError("Enter a name for this dataset session.");
      submitGate.current.release();
      return;
    }
    if (!user?.id) {
      setRequestError(desktopAwareSessionMessage("Your account could not be verified. Sign in again before uploading."));
      submitGate.current.release();
      return;
    }

    const selection = selectionFor(file, name, targetColumn);
    if (asyncImport && pendingOperation) {
      // CR4-12: never silently fall back to the synchronous path.
      setRequestError("Background import is unavailable while a synchronous upload retry is pending. Retry or resolve that upload first.");
      submitGate.current.release();
      return;
    }
    if (asyncImport) {
      setSubmitting(true);
      setStage("uploading");
      setProgress(null);
      const controller = new AbortController();
      controllerRef.current = controller;
      try {
        const job = await createDatasetImportUploadJob(token, {
          modality: "tabular",
          name: selection.name,
          file,
          target_column: selection.targetColumn || undefined,
        }, controller.signal, (nextProgress) => {
          if (!mounted.current || controller.signal.aborted) return;
          setProgress(nextProgress);
          setStage(uploadProgressStage(nextProgress.loaded, nextProgress.total));
        });
        if (mounted.current) {
          setImportJob(job);
          onJobsChanged?.();
        }
      } catch (error) {
        if (mounted.current && !isApiCancelled(error)) {
          setRequestError(error instanceof ApiError
            ? error.message
            : "The background import could not be started. Check import jobs in dataset details before retrying.");
          if (error instanceof ApiError && error.status === 401) void logout();
        }
      } finally {
        if (controllerRef.current === controller) controllerRef.current = null;
        submitGate.current.release();
        if (mounted.current) setSubmitting(false);
      }
      return;
    }
    let operation: PendingUploadOperation;
    try {
      operation = ensurePendingUpload(window.localStorage, user.id, selection, newIdempotencyKey);
    } catch {
      setPendingStateError(true);
      setRequestError("The saved retry information is unavailable. Check your dataset list before clearing browser storage or starting a new upload.");
      submitGate.current.release();
      return;
    }
    setPendingOperation(operation);
    setPendingStateError(false);
    if (!matchesUploadSelection(operation, selection)) {
      setRequestError("A previous upload is still unconfirmed. Select the same file and restore the saved dataset name and target column to retry it safely.");
      submitGate.current.release();
      return;
    }

    setSubmitting(true);
    setStage("uploading");
    setProgress(null);
    const controller = new AbortController();
    controllerRef.current = controller;
    try {
      const created = await uploadDatasetSession(token, {
        name: selection.name,
        file,
        targetColumn: selection.targetColumn,
        idempotencyKey: operation.idempotencyKey,
        signal: controller.signal,
        onProgress: (nextProgress) => {
          if (!mounted.current || controller.signal.aborted) return;
          setProgress(nextProgress);
          setStage(uploadProgressStage(nextProgress.loaded, nextProgress.total));
        },
      });
      if (!isConfirmedUploadSession(created)) {
        throw new Error("The server response did not confirm a dataset session.");
      }
      try {
        const cleared = clearPendingUpload(window.localStorage, user.id, operation.idempotencyKey);
        if (cleared && mounted.current) setPendingOperation(null);
      } catch {
        // A confirmed server result remains success even if local cleanup is unavailable.
      }
      if (mounted.current) {
        setStage("success");
        onCreated(created);
      }
    } catch (error) {
      const outcome = uploadFailureOutcome({
        cancelled: isApiCancelled(error),
        status: error instanceof ApiError ? error.status : undefined,
      });
      if (outcome.clearPendingOperation) {
        try {
          if (clearPendingUpload(window.localStorage, user.id, operation.idempotencyKey)) {
            setPendingOperation(null);
          }
        } catch {
          // Keep the key when browser storage cannot confirm removal.
        }
      }
      if (!mounted.current) return;
      setConflictCanReset(error instanceof ApiError && error.status === 409);
      setStage(outcome.state);
      setRequestError(uploadFailureMessage({
        cancelled: isApiCancelled(error),
        networkOrTimeout: error instanceof ApiNetworkError || error instanceof ApiTimeoutError,
        status: error instanceof ApiError ? error.status : undefined,
      }));
      if (error instanceof ApiError && (error.status === 401)) void logout();
    } finally {
      if (controllerRef.current === controller) controllerRef.current = null;
      submitGate.current.release();
      if (mounted.current) setSubmitting(false);
    }
  }

  function startNewAfterConflict() {
    if (!user?.id || !pendingOperation) return;
    try {
      clearPendingUpload(window.localStorage, user.id, pendingOperation.idempotencyKey);
      setPendingOperation(null);
      setConflictCanReset(false);
      setRequestError("The previous key was rejected. A new upload operation will use a new retry key.");
    } catch {
      setRequestError("The saved retry key could not be cleared. Check your dataset list and try again later.");
    }
  }

  const currentSelection = file ? selectionFor(file, name, targetColumn) : null;
  const pendingMatches = Boolean(
    pendingOperation && currentSelection && matchesUploadSelection(pendingOperation, currentSelection),
  );
  const progressPercent = progress?.total
    ? Math.min(100, Math.floor((progress.loaded / progress.total) * 100))
    : undefined;

  return (
    <Modal open={open} onClose={closeDialog} title="Upload tabular dataset">
      <div className="upload-dialog-content">
        <p>Upload a CSV, TSV, JSON, JSONL, XLS, or XLSX file up to 200 MB. This creates a dataset session; training starts afterwards from the Agent Workspace with Standard AutoML (no AI key needed) or the Agent.</p>
        {pendingStateError && <Alert tone="error" title="Upload retry information unavailable">The previous upload result may be uncertain. Check your dataset list before clearing browser storage or starting another upload.</Alert>}
        {pendingOperation && !submitting && stage !== "success" && (
          <Alert tone={pendingMatches ? "info" : "warning"} title="Saved upload retry">
            {pendingMatches
              ? "The previous upload will be retried with the same identifier."
              : "A previous upload is unconfirmed. Reselect the same file and use the saved dataset name and target column to retry safely."}
          </Alert>
        )}
        {requestError && <Alert tone="error" title={stage === "cancelled" ? "Upload cancelled" : "Upload status"}>{requestError}</Alert>}
        {conflictCanReset && <Button type="button" variant="outline" onClick={startNewAfterConflict}>I checked; start a new upload</Button>}
        {stage === "success" && <Alert tone="success" title="Dataset session created">The server confirmed the upload. The new session is available in your workspace.</Alert>}
        {submitting && (
          <div className="upload-progress" role="status" aria-live="polite">
            <span>{stage === "processing" ? "File sent. Processing dataset…" : "Uploading dataset…"}</span>
            <progress max={100} value={progressPercent} aria-label="Dataset upload progress" />
            {progressPercent !== undefined && <span>{progressPercent}%</span>}
          </div>
        )}
        {stage !== "success" && (
          <form className="upload-dataset-form" onSubmit={handleSubmit} noValidate>
            <TextInput
              label="Dataset file"
              key={fileInputVersion}
              type="file"
              accept=".csv,.tsv,.json,.jsonl,.xlsx,.xls"
              hint="CSV, TSV, JSON, JSONL, XLS, or XLSX · up to 200 MB"
              onChange={handleFileChange}
              error={fileError || undefined}
              required
              disabled={submitting}
            />
            <TextInput
              label="Dataset name"
              value={name}
              maxLength={DATASET_NAME_MAX_LENGTH}
              onChange={(event) => {
                setName(event.target.value);
                setNameEdited(true);
                setNameError("");
              }}
              placeholder="e.g. Customer churn"
              error={nameError || undefined}
              required
              disabled={submitting}
            />
            <TextInput
              label="Target column (optional)"
              value={targetColumn}
              onChange={(event) => setTargetColumn(event.target.value)}
              placeholder="e.g. churned"
              disabled={submitting}
            />
            <CheckboxField
              label="Import in the background so I can keep working"
              checked={asyncImport}
              disabled={submitting || Boolean(pendingOperation)}
              onChange={(event) => { setAsyncImport(event.currentTarget.checked); setRequestError(""); }}
            />
            {pendingOperation && !submitting && (
              <p>Background import is unavailable while a synchronous upload retry is pending.</p>
            )}
            {asyncImport && !pendingOperation && (
              <p>
                The file is staged and imported by a background job you can track,
                cancel, or retry below and in dataset details. You may close this
                dialog while it runs.
              </p>
            )}
            {importJob && (
              <ImportJobStatus
                key={importJob.id}
                token={token}
                job={importJob}
                onJobChange={(job) => {
                  setImportJob(job);
                  if (job.status === "succeeded") onJobsChanged?.();
                }}
              />
            )}
            <div className="upload-dialog-actions">
              {submitting ? (
                <Button type="button" variant="ghost" onClick={() => controllerRef.current?.abort()}>
                  Cancel upload
                </Button>
              ) : (
                <Button type="button" variant="ghost" onClick={closeDialog}>Cancel</Button>
              )}
              <Button
                type="submit"
                loading={submitting}
                disabled={pendingStateError || conflictCanReset || Boolean(pendingOperation && !pendingMatches)}
              >
                {submitting
                  ? "Uploading dataset…"
                  : pendingOperation
                    ? "Retry dataset upload"
                    : asyncImport ? "Start background import" : "Create dataset session"}
              </Button>
            </div>
          </form>
        )}
        {stage === "success" && <div className="upload-dialog-actions"><Button type="button" onClick={closeDialog}>Done</Button></div>}
      </div>
    </Modal>
  );
}
