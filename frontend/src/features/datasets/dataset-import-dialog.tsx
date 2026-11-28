"use client";

import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ArrowLeft, FileUp, Link2, Database } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { TextInput } from "@/components/ui/form-controls";
import { Modal } from "@/components/ui/modal";
import { createSessionFromKaggle, createSessionFromUrl } from "@/features/datasets/dataset-api";
import {
  DatasetActionGate,
  datasetImportFailureMessage,
  type DatasetImportSource,
} from "@/features/datasets/dataset-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { SessionDetails } from "@/types/api";

export function DatasetImportDialog({
  open,
  token,
  onClose,
  onUpload,
  onCreated,
  onUnauthorized,
}: {
  open: boolean;
  token: string;
  onClose: () => void;
  onUpload: () => void;
  onCreated: (session: SessionDetails) => void;
  onUnauthorized: () => void;
}) {
  const [source, setSource] = useState<"choose" | DatasetImportSource>("choose");
  const [name, setName] = useState("");
  const [targetColumn, setTargetColumn] = useState("");
  const [url, setUrl] = useState("");
  const [kaggleReference, setKaggleReference] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const gate = useRef(new DatasetActionGate());
  const controller = useRef<AbortController | null>(null);
  const mounted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      controller.current?.abort();
    };
  }, []);

  function resetForm() {
    setSource("choose");
    setName("");
    setTargetColumn("");
    setUrl("");
    setKaggleReference("");
    setError("");
  }

  function closeDialog() {
    if (submitting) return;
    resetForm();
    onClose();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (source === "choose" || submitting || !gate.current.tryStart()) return;
    const normalizedName = name.trim();
    const reference = source === "url" ? url.trim() : kaggleReference.trim();
    if (!normalizedName || normalizedName.length > 255) {
      setError("Enter a dataset name with 1 to 255 characters.");
      gate.current.release();
      return;
    }
    if (!reference) {
      setError(source === "url" ? "Enter a dataset URL." : "Enter a Kaggle dataset identifier or URL.");
      gate.current.release();
      return;
    }
    if (source === "url") {
      try {
        const parsed = new URL(reference);
        if (parsed.protocol !== "https:" && parsed.protocol !== "http:") throw new Error("unsupported scheme");
      } catch {
        setError("Enter an absolute HTTP or HTTPS URL to a supported dataset file.");
        gate.current.release();
        return;
      }
    }

    const requestController = new AbortController();
    controller.current = requestController;
    setError("");
    setSubmitting(true);
    try {
      const fields = {
        name: normalizedName,
        ...(targetColumn.trim() ? { target_column: targetColumn.trim() } : {}),
      };
      const created = source === "url"
        ? await createSessionFromUrl(token, { ...fields, url: reference }, requestController.signal)
        : await createSessionFromKaggle(token, { ...fields, kaggle_ref: reference }, requestController.signal);
      if (!mounted.current || requestController.signal.aborted) return;
      onCreated(created);
      resetForm();
      onClose();
    } catch (requestError) {
      if (!mounted.current || isApiCancelled(requestError)) return;
      if (requestError instanceof ApiError && (requestError.status === 401 || requestError.status === 403)) {
        onUnauthorized();
      }
      setError(datasetImportFailureMessage(requestError, source));
    } finally {
      if (controller.current === requestController) controller.current = null;
      gate.current.release();
      if (mounted.current) setSubmitting(false);
    }
  }

  const sourceLabel = source === "url" ? "URL" : "Kaggle";
  return (
    <Modal open={open} onClose={closeDialog} title={source === "choose" ? "Import a dataset" : `Import from ${sourceLabel}`}>
      {source === "choose" ? (
        <div className="dataset-import-choices">
          <p>Choose how to add a dataset session to your library.</p>
          <Button type="button" variant="outline" leadingIcon={<FileUp size={15} aria-hidden="true" />} onClick={() => { resetForm(); onClose(); onUpload(); }}>
            Upload a file
          </Button>
          <Button type="button" variant="outline" leadingIcon={<Link2 size={15} aria-hidden="true" />} onClick={() => { setError(""); setSource("url"); }}>
            Import from URL
          </Button>
          <Button type="button" variant="outline" leadingIcon={<Database size={15} aria-hidden="true" />} onClick={() => { setError(""); setSource("kaggle"); }}>
            Import from Kaggle
          </Button>
        </div>
      ) : (
        <form className="dataset-source-import-form" onSubmit={submit} noValidate>
          <Button type="button" variant="ghost" leadingIcon={<ArrowLeft size={14} aria-hidden="true" />} disabled={submitting} onClick={() => { setSource("choose"); setError(""); }}>
            Choose another source
          </Button>
          <TextInput
            label="Dataset name"
            value={name}
            maxLength={255}
            required
            disabled={submitting}
            onChange={(event) => setName(event.currentTarget.value)}
            placeholder="e.g. Customer churn"
          />
          {source === "url" ? (
            <TextInput
              label="Dataset URL"
              type="url"
              value={url}
              maxLength={2048}
              required
              disabled={submitting}
              onChange={(event) => setUrl(event.currentTarget.value)}
              placeholder="https://example.com/data.csv"
              hint="Supported sources are public HTTP or HTTPS CSV, TSV, JSON, JSONL, XLS, or XLSX files."
            />
          ) : (
            <TextInput
              label="Kaggle dataset identifier or URL"
              value={kaggleReference}
              maxLength={2048}
              required
              disabled={submitting}
              onChange={(event) => setKaggleReference(event.currentTarget.value)}
              placeholder="owner/dataset or kaggle.com/datasets/owner/dataset"
              hint="Uses the first CSV file in the dataset. The server must have valid Kaggle credentials configured."
            />
          )}
          <TextInput
            label="Target column (optional)"
            value={targetColumn}
            maxLength={255}
            disabled={submitting}
            onChange={(event) => setTargetColumn(event.currentTarget.value)}
            placeholder="e.g. churned"
          />
          {submitting && (
            <div className="dataset-import-progress" role="status" aria-live="polite">
              <span>Downloading and validating the dataset. This source does not report byte-level progress or support server-side cancellation.</span>
              <progress aria-label={`${sourceLabel} import in progress`} />
            </div>
          )}
          {error && <Alert tone="error" title={`${sourceLabel} import status`}>{error}</Alert>}
          <div className="dataset-import-actions">
            <Button type="button" variant="ghost" disabled={submitting} onClick={closeDialog}>Close</Button>
            <Button type="submit" loading={submitting} disabled={submitting}>
              {submitting ? "Importing dataset" : `Import from ${sourceLabel}`}
            </Button>
          </div>
        </form>
      )}
    </Modal>
  );
}
