"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { DATASET_NAME_MAX_LENGTH } from "@/lib/validation";
import type { FormEvent } from "react";
import { BookOpen, FileUp, Link2, Database } from "lucide-react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { CheckboxField, SelectField, TextInput } from "@/components/ui/form-controls";
import { Modal } from "@/components/ui/modal";
import {
  createDatasetImportJob,
  createSessionFromKaggle,
  createSessionFromUrl,
  createSessionFromUCI,
  previewSessionFromUrl,
  previewUCIImport,
} from "@/features/datasets/dataset-api";
import {
  DatasetActionGate,
  canShowDatasetURLImportButton,
  datasetURLPreviewKey,
  datasetImportFailureMessage,
  hasReusableDatasetURLPreview,
  type DatasetImportSource,
} from "@/features/datasets/dataset-state";
import type { DatasetImportJobInfo } from "@/features/datasets/dataset-api";
import { buildAsyncImportRequest, supportsAsyncImport } from "@/features/datasets/dataset-lifecycle-state";
import { ImportJobStatus } from "@/features/datasets/import-job-status";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { SessionDetails } from "@/types/api";

export function DatasetImportDialog({
  open,
  token,
  onClose,
  onUpload,
  onCreated,
  onUnauthorized,
  onJobsChanged,
}: {
  open: boolean;
  token: string;
  onClose: () => void;
  onUpload: () => void;
  onCreated: (session: SessionDetails) => void;
  onUnauthorized: () => void;
  onJobsChanged?: () => void;
}) {
  const [source, setSource] = useState<"choose" | DatasetImportSource>("choose");
  const [urlStep, setUrlStep] = useState<"source" | "preview">("source");
  const [name, setName] = useState("");
  const [targetColumn, setTargetColumn] = useState("");
  const [url, setUrl] = useState("");
  const [delimiter, setDelimiter] = useState<"auto" | "," | "\t" | ";" | "|">("auto");
  const [hasHeader, setHasHeader] = useState(true);
  const [archiveMembers, setArchiveMembers] = useState<string[]>([]);
  const [archiveMember, setArchiveMember] = useState("");
  const [preview, setPreview] = useState<Awaited<ReturnType<typeof previewSessionFromUrl>> | null>(null);
  const [urlPreviewKey, setUrlPreviewKey] = useState<string | null>(null);
  const [uciReference, setUciReference] = useState("");
  const [uciPreview, setUciPreview] = useState<Awaited<ReturnType<typeof previewUCIImport>> | null>(null);
  const [kaggleReference, setKaggleReference] = useState("");
  const [error, setError] = useState("");
  const [asyncImport, setAsyncImport] = useState(false);
  const [importJob, setImportJob] = useState<DatasetImportJobInfo | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const gate = useRef(new DatasetActionGate());
  const controller = useRef<AbortController | null>(null);
  const mounted = useRef(false);
  const previewLock = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      controller.current?.abort();
    };
  }, []);

  function resetForm() {
    setSource("choose");
    setUrlStep("source");
    setName("");
    setTargetColumn("");
    setUrl("");
    setDelimiter("auto");
    setHasHeader(true);
    setArchiveMembers([]);
    setArchiveMember("");
    setPreview(null);
    setUrlPreviewKey(null);
    setUciReference("");
    setUciPreview(null);
    setKaggleReference("");
    setAsyncImport(false);
    setImportJob(null);
    setError("");
  }

  function closeDialog() {
    if (submitting || previewing || previewLock.current) return;
    resetForm();
    onClose();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (source === "choose" || submitting || previewLock.current || !gate.current.tryStart()) return;
    const normalizedName = name.trim();
    const reference = source === "url"
      ? url.trim()
      : source === "uci" ? uciReference.trim() : kaggleReference.trim();
    const activeURLPreview = hasReusableDatasetURLPreview(
      preview,
      urlPreviewKey,
      datasetURLPreviewKey(url, { delimiter, hasHeader, archiveMember }),
    );
    const activeURLPreviewId = preview?.preview_id ?? undefined;
    if (!normalizedName || normalizedName.length > DATASET_NAME_MAX_LENGTH) {
      setError("Enter a dataset name with 1 to 255 characters.");
      gate.current.release();
      return;
    }
    if (!reference) {
      setError(source === "url"
        ? "Enter a dataset URL."
        : source === "uci" ? "Enter a UCI dataset URL, ID, or name." : "Enter a Kaggle dataset identifier or URL.");
      gate.current.release();
      return;
    }
    const useAsyncImport = asyncImport && supportsAsyncImport("tabular", source);
    if (source === "url" && !useAsyncImport) {
      if (!activeURLPreview || !activeURLPreviewId) {
        setError("Preview this URL and select a ZIP member before importing.");
        gate.current.release();
        return;
      }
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
      if (useAsyncImport && source !== "uci") {
        const built = buildAsyncImportRequest({
          modality: "tabular",
          sourceKind: source,
          name: normalizedName,
          reference,
          targetColumn,
        });
        if ("error" in built) {
          setError(built.error);
          return;
        }
        const job = await createDatasetImportJob(
          token,
          { modality: "tabular", source_kind: source, request: built.request },
          requestController.signal,
        );
        if (!mounted.current || requestController.signal.aborted) return;
        setImportJob(job);
        onJobsChanged?.();
        return;
      }
      const fields = {
        name: normalizedName,
        ...(targetColumn.trim() ? { target_column: targetColumn.trim() } : {}),
      };
      let created: SessionDetails;
      if (source === "url") {
        created = await createSessionFromUrl(token, {
          ...fields,
          url: reference,
          delimiter,
          has_header: hasHeader,
          ...(archiveMember ? { archive_member: archiveMember } : {}),
          preview_id: activeURLPreviewId,
        }, requestController.signal);
      } else if (source === "uci") {
        const activePreview = uciPreview;
        if (!activePreview?.import_supported || !activePreview.preview_id) {
          setError("Preview a supported UCI dataset before importing.");
          return;
        }
        created = await createSessionFromUCI(token, {
          ...fields,
          preview_id: activePreview.preview_id,
        }, requestController.signal);
      } else {
        created = await createSessionFromKaggle(
          token,
          { ...fields, kaggle_ref: reference },
          requestController.signal,
        );
      }
      if (!mounted.current || requestController.signal.aborted) return;
      onCreated(created);
      resetForm();
      onClose();
    } catch (requestError) {
      if (!mounted.current || isApiCancelled(requestError)) return;
      if (requestError instanceof ApiError && (requestError.status === 401)) {
        onUnauthorized();
      }
      if (source === "uci" && requestError instanceof ApiError && requestError.status === 409) {
        setUciPreview(null);
        setError("This UCI preview expired or is no longer valid. Preview the dataset again.");
      } else if (source === "url" && requestError instanceof ApiError && requestError.status === 409) {
        setPreview(null);
        setUrlPreviewKey(null);
        setUrlStep("source");
        setError("This URL preview expired or is no longer valid. Preview the dataset again.");
      } else {
        setError(datasetImportFailureMessage(requestError, source));
      }
    } finally {
      if (controller.current === requestController) controller.current = null;
      gate.current.release();
      if (mounted.current) setSubmitting(false);
    }
  }

  async function previewUrl() {
    if (source !== "url" || submitting || previewing || previewLock.current) return;
    const reference = url.trim();
    const requestPreviewKey = datasetURLPreviewKey(reference, { delimiter, hasHeader, archiveMember });
    if (hasReusableDatasetURLPreview(preview, urlPreviewKey, requestPreviewKey)) {
      setError("");
      setUrlStep("preview");
      return;
    }
    try {
      const parsed = new URL(reference);
      if (parsed.protocol !== "https:" && parsed.protocol !== "http:") throw new Error("unsupported scheme");
    } catch {
      setError("Enter an absolute HTTP or HTTPS URL to a supported dataset file.");
      return;
    }

    const requestController = new AbortController();
    controller.current = requestController;
    previewLock.current = true;
    setPreview(null);
    setUrlPreviewKey(null);
    setUrlStep("source");
    setError("");
    setPreviewing(true);
    try {
      const result = await previewSessionFromUrl(token, {
        url: reference,
        delimiter,
        has_header: hasHeader,
        ...(archiveMember ? { archive_member: archiveMember } : {}),
      }, requestController.signal);
      if (!mounted.current || requestController.signal.aborted) return;
      if (result.archive_members.length > 0) setArchiveMembers(result.archive_members);
      setPreview(result);
      setUrlPreviewKey(result.preview_id ? requestPreviewKey : null);
      if (result.preview_id) setUrlStep("preview");
    } catch (requestError) {
      if (!mounted.current || isApiCancelled(requestError)) return;
      if (requestError instanceof ApiError && (requestError.status === 401)) {
        onUnauthorized();
      }
      setError(datasetImportFailureMessage(requestError, "url"));
    } finally {
      if (controller.current === requestController) controller.current = null;
      previewLock.current = false;
      if (mounted.current) setPreviewing(false);
    }
  }

  async function previewUci() {
    if (source !== "uci" || submitting || previewing || previewLock.current) return;
    const reference = uciReference.trim();
    if (!reference) {
      setError("Enter a UCI dataset URL, ID, or name.");
      return;
    }

    const requestController = new AbortController();
    controller.current = requestController;
    previewLock.current = true;
    setUciPreview(null);
    setError("");
    setPreviewing(true);
    try {
      const result = await previewUCIImport(token, { reference }, requestController.signal);
      if (!mounted.current || requestController.signal.aborted) return;
      setUciPreview(result);
      if (result.import_supported && result.name) {
        setName(result.name);
        setTargetColumn(result.suggested_target ?? "");
      }
    } catch (requestError) {
      if (!mounted.current || isApiCancelled(requestError)) return;
      if (requestError instanceof ApiError && (requestError.status === 401)) {
        onUnauthorized();
      }
      setError(requestError instanceof ApiError && requestError.status === 404
        ? "No UCI dataset matched that ID or name."
        : datasetImportFailureMessage(requestError, "url"));
    } finally {
      if (controller.current === requestController) controller.current = null;
      previewLock.current = false;
      if (mounted.current) setPreviewing(false);
    }
  }

  const sourceLabel = source === "url" ? "URL" : source === "uci" ? "UCI" : "Kaggle";
  const busy = submitting || previewing;
  function selectSource(nextSource: DatasetImportSource) {
    if (busy) return;
    setError("");
    setSource(nextSource);
  }
  function openFileUpload() {
    if (busy) return;
    resetForm();
    onClose();
    onUpload();
  }
  const urlPreviewReady = hasReusableDatasetURLPreview(
    preview,
    urlPreviewKey,
    datasetURLPreviewKey(url, { delimiter, hasHeader, archiveMember }),
  );
  const showURLImportButton = canShowDatasetURLImportButton(
    urlStep,
    preview,
    urlPreviewKey,
    datasetURLPreviewKey(url, { delimiter, hasHeader, archiveMember }),
  );
  return (
    <Modal open={open} onClose={closeDialog} title={source === "choose" ? "Import a dataset" : `Import from ${sourceLabel}`}>
      <div className="dataset-import-tabs" role="group" aria-label="Import source">
        <button type="button" aria-pressed={source === "choose"} onClick={openFileUpload} disabled={busy}>
          <FileUp size={15} aria-hidden="true" /> Upload file
        </button>
        <button type="button" aria-pressed={source === "url"} onClick={() => selectSource("url")} disabled={busy}>
          <Link2 size={15} aria-hidden="true" /> From URL
        </button>
        <button type="button" aria-pressed={source === "uci"} onClick={() => selectSource("uci")} disabled={busy}>
          <BookOpen size={15} aria-hidden="true" /> UCI repository
        </button>
        <button type="button" aria-pressed={source === "kaggle"} onClick={() => selectSource("kaggle")} disabled={busy}>
          <Database size={15} aria-hidden="true" /> Kaggle
        </button>
      </div>
      {source === "choose" ? (
        <div className="dataset-import-file-panel">
          <span className="section-overline">LOCAL FILE</span>
          <h3>Import a tabular dataset</h3>
          <p>Upload CSV, TSV, JSON, JSONL, XLS, or XLSX (up to 200 MB) to create a dataset session. This step does not start a run.</p>
          <p className="dataset-import-idempotency">Retries are safe: if an upload is interrupted, retrying reuses the same operation instead of duplicating your dataset.</p>
          <p>Training images instead? <Link href="/workspace/datasets?add=image">Add an image dataset</Link> — class folders or labels.csv inside a ZIP.</p>
          <Button type="button" leadingIcon={<FileUp size={15} aria-hidden="true" />} onClick={openFileUpload}>
            Continue to file upload
          </Button>
        </div>
      ) : (
        <form className="dataset-source-import-form" onSubmit={submit} noValidate>
          <TextInput
            label="Dataset name"
            value={name}
            maxLength={DATASET_NAME_MAX_LENGTH}
            required
            disabled={submitting}
            onChange={(event) => setName(event.currentTarget.value)}
            placeholder="e.g. Customer churn"
          />
          {source === "uci" ? (
            <>
              <TextInput
                label="UCI dataset URL, ID, or name"
                value={uciReference}
                maxLength={2048}
                required
                disabled={busy}
                onChange={(event) => {
                  setUciReference(event.currentTarget.value);
                  setUciPreview(null);
                  setTargetColumn("");
                  setError("");
                }}
                placeholder="17, Breast Cancer Wisconsin Diagnostic, or an archive.ics.uci.edu dataset URL"
                hint="UCI URLs must use the official archive.ics.uci.edu dataset page."
              />
              <Button type="button" variant="outline" loading={previewing} disabled={busy} onClick={() => { void previewUci(); }}>
                {previewing ? "Loading UCI dataset" : "Preview UCI dataset"}
              </Button>
              {uciPreview?.import_supported && (
                <div className="dataset-url-preview" aria-live="polite">
                  <h3>{uciPreview.name}</h3>
                  {uciPreview.description && <p>{uciPreview.description}</p>}
                  <p>
                    UCI ID {uciPreview.uci_id}: {uciPreview.row_count?.toLocaleString(intlLocale(currentLocale())) ?? "Unknown"} rows,{" "}
                    {uciPreview.column_count?.toLocaleString(intlLocale(currentLocale())) ?? "Unknown"} columns.
                  </p>
                  <p>
                    Missing values: {uciPreview.missing_total.toLocaleString(intlLocale(currentLocale()))}
                    {uciPreview.id_columns.length > 0
                      ? ` · ID columns excluded from features: ${uciPreview.id_columns.join(", ")}`
                      : ""}
                  </p>
                  <SelectField
                    label="Target column (suggested)"
                    value={targetColumn}
                    disabled={busy}
                    options={[
                      { label: "No target", value: "" },
                      ...uciPreview.columns.map((column) => ({
                        label: `${column.name} (${column.role.toLowerCase()})`,
                        value: column.name,
                      })),
                    ]}
                    onChange={(event) => setTargetColumn(event.currentTarget.value)}
                  />
                  <div className="data-table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          {uciPreview.columns.map((column) => (
                            <th key={column.name} title={column.description ?? undefined}>
                              {column.name}
                              <small>{column.role} · {column.data_type}</small>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {uciPreview.sample_rows.map((row, index) => (
                          <tr key={index}>
                            {uciPreview.columns.map((column) => (
                              <td key={column.name} data-label={column.name}>{String(row[column.name] ?? "")}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <details>
                    <summary>Variable descriptions and missing-value counts</summary>
                    <div className="data-table-scroll">
                      <table className="data-table">
                        <thead>
                          <tr><th>Variable</th><th>Role</th><th>Type</th><th>Missing</th><th>Description</th></tr>
                        </thead>
                        <tbody>
                          {uciPreview.columns.map((column) => (
                            <tr key={column.name}>
                              <td data-label="Variable">{column.name}</td>
                              <td data-label="Role">{column.role}</td>
                              <td data-label="Type">{column.data_type}</td>
                              <td data-label="Missing">{column.missing_count.toLocaleString(intlLocale(currentLocale()))}</td>
                              <td data-label="Description">{column.description || "—"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    {Object.keys(uciPreview.missing_per_column).length > 0 && (
                      <p>
                        Columns with missing values: {Object.entries(uciPreview.missing_per_column)
                          .map(([column, count]) => `${column} (${count})`)
                          .join(", ")}
                      </p>
                    )}
                  </details>
                </div>
              )}
              {uciPreview?.fallback_required && (
                <Alert tone="info" title="Official UCI import is unavailable">
                  <p>{uciPreview.message}</p>
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => {
                      setSource("url");
                      setUrl("");
                      setPreview(null);
                      setError("");
                    }}
                  >
                    Use URL / ZIP Importer
                  </Button>
                </Alert>
              )}
            </>
          ) : source === "url" ? (
            urlStep === "preview" && urlPreviewReady && preview ? (
              <section className="dataset-url-preview" aria-live="polite">
                <h3>Dataset preview ready</h3>
                <p>
                  {preview.row_count?.toLocaleString(intlLocale(currentLocale())) ?? "Unknown"} rows,{" "}
                  {preview.columns.length.toLocaleString(intlLocale(currentLocale()))} columns. Showing up to five rows.
                </p>
                <p className="dataset-import-progress">
                  This preview is saved for up to 10 minutes and will be reused during import.
                </p>
                <div className="data-table-scroll">
                  <table className="data-table">
                    <thead><tr>{preview.columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
                    <tbody>
                      {preview.sample_rows.map((row, index) => (
                        <tr key={index}>
                          {preview.columns.map((column) => (
                            <td key={column} data-label={column}>{String(row[column] ?? "")}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <Button
                  type="button"
                  variant="outline"
                  disabled={busy}
                  onClick={() => { setUrlStep("source"); setError(""); }}
                >
                  Back / Edit Source
                </Button>
              </section>
            ) : (
              <>
                <TextInput
                  label="Dataset URL"
                  type="url"
                  value={url}
                  maxLength={2048}
                  required
                  disabled={busy}
                  onChange={(event) => {
                    setUrl(event.currentTarget.value);
                    setPreview(null);
                    setUrlPreviewKey(null);
                    setUrlStep("source");
                    setArchiveMembers([]);
                    setArchiveMember("");
                  }}
                  placeholder="https://example.com/data.csv"
                  hint="Preview public HTTP or HTTPS CSV, TSV, JSON, JSONL, XLS, XLSX, or ZIP sources before importing."
                />
                <SelectField
                  label="Delimiter"
                  value={delimiter}
                  disabled={busy}
                  options={[
                    { label: "Automatic (comma for CSV, tab for TSV)", value: "auto" },
                    { label: "Comma", value: "," },
                    { label: "Tab", value: "\t" },
                    { label: "Semicolon", value: ";" },
                    { label: "Pipe", value: "|" },
                  ]}
                  onChange={(event) => {
                    setDelimiter(event.currentTarget.value as typeof delimiter);
                    setPreview(null);
                    setUrlPreviewKey(null);
                    setUrlStep("source");
                  }}
                />
                <CheckboxField
                  label="First row contains column headers"
                  checked={hasHeader}
                  disabled={busy}
                  onChange={(event) => {
                    setHasHeader(event.currentTarget.checked);
                    setPreview(null);
                    setUrlPreviewKey(null);
                    setUrlStep("source");
                  }}
                />
                {archiveMembers.length > 0 && (
                  <SelectField
                    label="Dataset file in ZIP"
                    value={archiveMember}
                    disabled={busy}
                    options={[
                      { label: "Choose a file", value: "" },
                      ...archiveMembers.map((member) => ({ label: member, value: member })),
                    ]}
                    onChange={(event) => {
                      setArchiveMember(event.currentTarget.value);
                      setPreview(null);
                      setUrlPreviewKey(null);
                      setUrlStep("source");
                    }}
                  />
                )}
                {urlPreviewReady && (
                  <Alert tone="success" title="A successful preview is available">
                    Return to the preview without downloading the URL again.
                  </Alert>
                )}
                {preview?.requires_archive_member && (
                  <Alert tone="info" title="Choose a dataset file">
                    Select one supported data file from the ZIP archive, then preview it.
                  </Alert>
                )}
                <Button type="button" variant="outline" loading={previewing} disabled={busy} onClick={() => { void previewUrl(); }}>
                  {previewing ? "Previewing dataset" : "Preview Data"}
                </Button>
              </>
            )
          ) : (
            <TextInput
              label="Kaggle dataset identifier or URL"
              value={kaggleReference}
              maxLength={2048}
              required
              disabled={busy}
              onChange={(event) => setKaggleReference(event.currentTarget.value)}
              placeholder="owner/dataset or kaggle.com/datasets/owner/dataset"
              hint="Uses the first CSV file in the dataset. The server must have valid Kaggle credentials configured."
            />
          )}
          {source !== "uci" && (
            <TextInput
              label="Target column (optional)"
              value={targetColumn}
              maxLength={DATASET_NAME_MAX_LENGTH}
              disabled={submitting}
              onChange={(event) => setTargetColumn(event.currentTarget.value)}
              placeholder="e.g. churned"
            />
          )}
          {supportsAsyncImport("tabular", source) ? (
            <>
              <CheckboxField
                label="Run in background (asynchronous import job)"
                checked={asyncImport}
                disabled={busy}
                onChange={(event) => { setAsyncImport(event.currentTarget.checked); setError(""); }}
              />
              {asyncImport && (
                <p className="dataset-import-progress">
                  Creates an import job you can track, cancel, or retry here and in
                  dataset details. Background URL import uses default parsing;
                  delimiter, header, ZIP-member, and preview options apply only to
                  the synchronous import. You may close this dialog while it runs.
                </p>
              )}
            </>
          ) : (
            <p className="dataset-import-progress">
              Background import is not supported for tabular UCI datasets; this
              source stays synchronous.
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
          {busy && (
            <div className="dataset-import-progress" role="status" aria-live="polite">
              <span>
                {previewing
                  ? source === "uci"
                    ? "Fetching metadata and data from the official UCI Repository."
                    : "Downloading and inspecting a sample without creating a session."
                  : source === "uci"
                    ? "Saving the previously previewed UCI dataset without fetching it again."
                    : "Downloading and validating the dataset. This source does not report byte-level progress or support server-side cancellation."}
              </span>
              <progress aria-label={`${sourceLabel} ${previewing ? "preview" : "import"} in progress`} />
            </div>
          )}
          {error && <Alert tone="error" title={`${sourceLabel} import status`}>{error}</Alert>}
          <div className="dataset-import-actions">
            <Button type="button" variant="ghost" disabled={busy} onClick={closeDialog}>Close</Button>
            {(source !== "url" || showURLImportButton || asyncImport) && (
              <Button type="submit" loading={submitting} disabled={busy}>
                {submitting
                  ? "Importing dataset"
                  : asyncImport && supportsAsyncImport("tabular", source)
                    ? "Start background import"
                    : source === "url" ? "Import Dataset"
                      : source === "uci" ? "Import UCI dataset"
                        : "Import from Kaggle"}
              </Button>
            )}
          </div>
        </form>
      )}
    </Modal>
  );
}
