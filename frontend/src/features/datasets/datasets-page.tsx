"use client";
import { intlLocale } from "@/features/i18n/locale";

import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { DATASET_NAME_MAX_LENGTH, DATASET_NOTES_MAX_LENGTH } from "@/lib/validation";
import Link from "next/link";
import type { FormEvent } from "react";
import { Archive, ArrowUpRight, Database, FileSearch, MoreHorizontal, Pencil, Plus, RotateCcw, Search, Trash2 } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { ErrorSupportDetails } from "@/components/ui/error-support";
import { Button } from "@/components/ui/button";
import { CheckboxField, SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { UploadDatasetDialog } from "@/features/dashboard/upload-dataset-dialog";
import { DatasetImportDialog } from "@/features/datasets/dataset-import-dialog";
import {
  archiveDatasetSession,
  createDatasetImportJob,
  createDatasetImportUploadJob,
  deleteDatasetSession,
  previewDatasetSessionDeletion,
  renameDatasetSession,
  restoreDatasetSession,
} from "@/features/datasets/dataset-api";
import {
  canConfirmDatasetDelete,
  DatasetActionGate,
  datasetsForLifecycleView,
  datasetDeleteFailureMessage,
  datasetRenameFailureMessage,
  filterAndSortSessions,
  isArchivedDataset,
  type DatasetSortOrder,
} from "@/features/datasets/dataset-state";
import { getAgentSession, listAgentSessions } from "@/features/agent-workspace/agent-api";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import { getSessionQuota } from "@/features/image/image-api";
import { formatBytes, shortId } from "../../lib/shared.ts";
import type { SessionDeletePreview, SessionDetails, SessionListItem } from "@/types/api";
import { currentLocale, formatDate as formatDateForLocale } from "../i18n/locale.ts";
import { Modal } from "@/components/ui/modal";
import { useDismissibleDetailsByClass } from "@/components/ui/use-dismissible-details";
import { FeatureExplorationPanel } from "@/features/datasets/feature-exploration-panel";
import { DatasetVersionsImportsPanel } from "@/features/datasets/dataset-versions-imports-panel";
import type { DatasetImportJobInfo } from "@/features/datasets/dataset-api";
import { buildAsyncImportRequest } from "@/features/datasets/dataset-lifecycle-state";
import { ImportJobStatus } from "@/features/datasets/import-job-status";
import dynamic from "next/dynamic";
import { ModalitySwitch } from "@/features/image/modality-switch";
// FE-16: image panels are heavy and only mount for image sessions.
const ImageDatasetPanel = dynamic(
  () => import("@/features/image/image-panels").then((m) => m.ImageDatasetPanel),
  { loading: () => <Skeleton /> },
);
const ImageTrainingPanel = dynamic(
  () => import("@/features/image/image-panels").then((m) => m.ImageTrainingPanel),
  { loading: () => <Skeleton /> },
);
import {
  createImageSample,
  importImageFromKaggle,
  importImageFromUci,
  importImageFromUrl,
  previewImageArchive,
  uploadImageDataset,
  type ImageArchivePreview,
} from "@/features/image/image-api";
import {
  filterSessionsByModality,
  sessionModality,
  type ModalityFilter,
} from "@/features/image/image-state";
import type { ImageDatasetMeta } from "@/types/api";
import {
  isDatasetDetailLoading,
  selectionAfterCancelledDetailRequest,
} from "@/lib/api/cancellation-state";

const SESSION_PAGE_SIZE = 50;

interface SessionPageRequest {
  offset: number;
  generation: number;
}

interface SessionDetailState {
  sessionId: string;
  session?: SessionDetails;
  error?: string;
}

function datasetErrorMessage(error: unknown, detail = false): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) return "The request took too long. Check your connection and try again.";
  if (error instanceof ApiError) {
    if (error.status === 404) return detail
      ? "This session is no longer available to your account."
      : "Your dataset sessions are unavailable.";
    if (error.status >= 500) return "The service is temporarily unavailable. Please try again shortly.";
  }
  if (error instanceof ApiNetworkError) return error.message;
  return detail ? "Dataset details could not be loaded." : "Your dataset sessions could not be loaded.";
}

function metadataCount(metadata: Record<string, unknown>, key: string): number | null {
  const value = metadata[key];
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function fileNameFromMetadata(metadata: Record<string, unknown>): string | null {
  const value = metadata.original_filename;
  if (typeof value !== "string" || !value.trim()) return null;
  const name = value.trim().split(/[\\/]/).pop();
  return name && name !== "." && name !== ".." ? name : null;
}

function metadataColumns(metadata: Record<string, unknown>): string[] {
  const value = metadata.columns;
  if (!Array.isArray(value)) return [];
  return value.flatMap((column) => {
    if (typeof column === "string") return [column];
    if (typeof column === "object" && column !== null && !Array.isArray(column)) {
      const name = (column as Record<string, unknown>).name;
      return typeof name === "string" ? [name] : [];
    }
    return [];
  });
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Date unavailable"
    : formatDateForLocale(currentLocale(), date, { dateStyle: "medium", timeStyle: "short" });
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function statusTone(status: string): "neutral" | "blue" | "green" | "amber" | "red" {
  const value = status.toLowerCase();
  if (["created", "ready", "completed"].includes(value)) return "green";
  if (["pending", "processing", "running"].includes(value)) return "blue";
  if (["failed", "error"].includes(value)) return "red";
  if (["cancelling", "awaiting_input", "awaiting_approval"].includes(value)) return "amber";
  return "neutral";
}

function SessionListSkeleton() {
  return (
    <div className="datasets-skeleton-list" role="status" aria-label="Loading dataset sessions">
      <div className="datasets-skeleton-header"><Skeleton /><Skeleton /><Skeleton /></div>
      {Array.from({ length: 5 }, (_, index) => <Skeleton key={index} />)}
    </div>
  );
}

function DatasetDetails({
  session,
  token,
  onUnauthorized,
}: {
  session: SessionDetails;
  token: string;
  onUnauthorized: () => void;
}) {
  const metadata = session.dataset_meta ?? {};
  const [imageMeta, setImageMeta] = useState<ImageDatasetMeta | null>(null);
  const isImage = sessionModality(session) === "image";
  const columns = metadataColumns(metadata);
  const dtypes = typeof metadata.dtypes === "object" && metadata.dtypes !== null && !Array.isArray(metadata.dtypes)
    ? metadata.dtypes as Record<string, unknown>
    : {};
  const originalFileName = fileNameFromMetadata(metadata);
  const metrics = [
    { label: "Rows", value: metadataCount(metadata, "n_rows") },
    { label: "Columns", value: metadataCount(metadata, "n_columns") },
    { label: "Missing values", value: metadataCount(metadata, "missing_total") },
    { label: "Duplicate rows", value: metadataCount(metadata, "duplicate_rows") },
  ].filter((metric): metric is { label: string; value: number } => metric.value !== null);

  return (
    <div className="dataset-detail-content">
      <div className="dataset-detail-summary">
        <span className="dataset-detail-icon"><Database size={17} aria-hidden="true" /></span>
        <div>
          <span className="section-overline">DATASET SESSION</span>
          <h3>{session.name}</h3>
          <p>Created {formatDate(session.created_at)}</p>
        </div>
        <Badge tone={isImage ? "brand" : "neutral"}>{isImage ? "Image classification" : "Tabular"}</Badge>
        <Badge tone={statusTone(session.status)}>{session.status.replaceAll("_", " ")}</Badge>
      </div>

      <section className="dataset-detail-section" aria-labelledby="dataset-file-heading">
        <h4 id="dataset-file-heading">File and session</h4>
        <dl className="dataset-detail-list">
          {originalFileName && <div><dt>Source file</dt><dd title={originalFileName}>{originalFileName}</dd></div>}
          <div><dt>Source type</dt><dd>{session.source_type}</dd></div>
          <div><dt>Session reference</dt><dd><code title={session.id}>{shortId(session.id)}</code></dd></div>
          {session.updated_at && <div><dt>Last updated</dt><dd>{formatDate(session.updated_at)}</dd></div>}
          {session.target_column && <div><dt>Target column</dt><dd>{session.target_column}</dd></div>}
          {session.task_type && <div><dt>Task type</dt><dd>{session.task_type}</dd></div>}
        </dl>
        <Link className="button button-outline dataset-open-workspace" href={`/workspace/agent?session_id=${encodeURIComponent(session.id)}`}>
          Open Agent Workspace <ArrowUpRight size={14} aria-hidden="true" />
        </Link>
        <Link className="button button-outline dataset-open-workspace" href={`/workspace/results?session_id=${encodeURIComponent(session.id)}`}>
          View Results <ArrowUpRight size={14} aria-hidden="true" />
        </Link>
      </section>

      {metrics.length > 0 && (
        <section className="dataset-detail-section" aria-labelledby="dataset-metadata-heading">
          <h4 id="dataset-metadata-heading">Dataset metadata</h4>
          <dl className="dataset-metrics">
            {metrics.map(({ label, value }) => <div key={label}><dt>{label}</dt><dd>{value.toLocaleString(intlLocale(currentLocale()))}</dd></div>)}
          </dl>
        </section>
      )}

      {columns.length > 0 && (
        <section className="dataset-detail-section" aria-labelledby="dataset-columns-heading">
          <div className="dataset-columns-heading">
            <h4 id="dataset-columns-heading">Available columns</h4>
            <span>{columns.length.toLocaleString(intlLocale(currentLocale()))} returned</span>
          </div>
          <ul className="dataset-column-list">
            {columns.slice(0, 24).map((column) => {
              const dtype = dtypes[column];
              return <li key={column}><span title={column}>{column}</span>{typeof dtype === "string" && <code>{dtype}</code>}</li>;
            })}
          </ul>
          {columns.length > 24 && <p className="dataset-column-note">Showing the first 24 of {columns.length.toLocaleString(intlLocale(currentLocale()))} returned columns.</p>}
        </section>
      )}

      {isImage ? (
        <>
          <ImageDatasetPanel
            key={session.id}
            token={token}
            sessionId={session.id}
            onSummary={setImageMeta}
          />
          {imageMeta && (
            <ImageTrainingPanel key={session.id} token={token} sessionId={session.id} meta={imageMeta} />
          )}
        </>
      ) : (
        <FeatureExplorationPanel
          key={session.id}
          session={session}
          token={token}
          onUnauthorized={onUnauthorized}
        />
      )}

      <DatasetVersionsImportsPanel
        key={`versions-${session.id}`}
        token={token}
        sessionId={session.id}
        modality={isImage ? "image" : "tabular"}
      />
    </div>
  );
}

function DatasetsPageContent() {
  const { accessToken, logout } = useAuth();
  // FE-14: row "More" menus close on Escape / outside press, and
  // opening one closes the others.
  useDismissibleDetailsByClass("datasets-row-more");
  const [sessions, setSessions] = useState<SessionListItem[]>([]);
  const [initialLoading, setInitialLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [hasMore, setHasMore] = useState(true);
  const [nextOffset, setNextOffset] = useState(0);
  const [listError, setListError] = useState("");
  const [listErrorRaw, setListErrorRaw] = useState<unknown>(null);
  const [errorOffset, setErrorOffset] = useState<number | null>(null);
  const [pageRequest, setPageRequest] = useState<SessionPageRequest>({ offset: 0, generation: 0 });
  const requestGeneration = useRef(0);
  const createdSessions = useRef<SessionListItem[]>([]);
  const [search, setSearch] = useState("");
  const [serverSearch, setServerSearch] = useState("");
  const [quota, setQuota] = useState<Awaited<ReturnType<typeof getSessionQuota>> | null>(null);
  const [sort, setSort] = useState<DatasetSortOrder>("newest");
  const [archivedView, setArchivedView] = useState(false);
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [modalityFilter, setModalityFilter] = useState<ModalityFilter>("all");
  const [imageUploadOpenState, setImageUploadOpenState] = useState(false);
  const [imageDialogDismissed, setImageDialogDismissed] = useState(false);
  // PUX-03: /workspace/datasets?add=image lands in the image dialog.
  const addImageParam = useSyncExternalStore(
    () => () => undefined,
    () => new URLSearchParams(window.location.search).get("add") === "image",
    () => false,
  );
  const imageUploadOpen = imageUploadOpenState || (addImageParam && !imageDialogDismissed);
  const setImageUploadOpen = (open: boolean) => {
    setImageUploadOpenState(open);
    setImageDialogDismissed(!open);
  };
  const [imageName, setImageName] = useState("");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imageUploadBusy, setImageUploadBusy] = useState(false);
  const [imageUploadError, setImageUploadError] = useState("");
  const [imageSource, setImageSource] = useState<"upload" | "url" | "kaggle" | "uci" | "sample">("upload");
  const [imageReference, setImageReference] = useState("");
  const [imageNotes, setImageNotes] = useState("");
  const [imagePreview, setImagePreview] = useState<ImageArchivePreview | null>(null);
  const [imageAsyncImport, setImageAsyncImport] = useState(false);
  const [imageImportJob, setImageImportJob] = useState<DatasetImportJobInfo | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadNotice, setUploadNotice] = useState("");
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [detailState, setDetailState] = useState<SessionDetailState | null>(null);
  const [detailRetry, setDetailRetry] = useState(0);
  const [renameTarget, setRenameTarget] = useState<SessionListItem | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [renameError, setRenameError] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<SessionListItem | null>(null);
  const [deleteError, setDeleteError] = useState("");
  const [deletePreview, setDeletePreview] = useState<SessionDeletePreview | null>(null);
  const [deletePreviewLoading, setDeletePreviewLoading] = useState(false);
  const [deleteConfirmation, setDeleteConfirmation] = useState("");
  const [lifecycleTarget, setLifecycleTarget] = useState<{
    session: SessionListItem;
    action: "archive" | "restore";
  } | null>(null);
  const [lifecycleError, setLifecycleError] = useState("");
  const [actionBusy, setActionBusy] = useState(false);
  const actionGate = useRef(new DatasetActionGate());
  const actionController = useRef<AbortController | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      actionController.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!accessToken) return;
    const controller = new AbortController();
    const { offset } = pageRequest;
    listAgentSessions(accessToken, SESSION_PAGE_SIZE, offset, controller.signal, archivedView, serverSearch)
      .then((page) => {
        if (controller.signal.aborted) return;
        setSessions((current) => {
          const matchingPage = page.filter((session) => isArchivedDataset(session) === archivedView);
          const loaded = offset === 0
            ? matchingPage
            : [...current, ...matchingPage.filter((session) => !current.some((item) => item.id === session.id))];
          const loadedIds = new Set(loaded.map((session) => session.id));
          const newlyCreated = createdSessions.current.filter((session) =>
            !loadedIds.has(session.id) && isArchivedDataset(session) === archivedView,
          );
          return [...newlyCreated, ...loaded];
        });
        setNextOffset(offset + page.length);
        setHasMore(page.length === SESSION_PAGE_SIZE);
        setListError("");
        setErrorOffset(null);
        setInitialLoading(false);
        setLoadingMore(false);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        if (isApiCancelled(error)) {
          setListError("");
          setErrorOffset(null);
          setInitialLoading(false);
          setLoadingMore(false);
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          logout();
          return;
        }
        setListError(datasetErrorMessage(error));
        setListErrorRaw(error);
        setErrorOffset(offset);
        setInitialLoading(false);
        setLoadingMore(false);
      });
    return () => controller.abort();
  }, [accessToken, archivedView, logout, pageRequest, serverSearch]);

  useEffect(() => {
    if (!accessToken || !selectedSessionId) return;
    const controller = new AbortController();
    const sessionId = selectedSessionId;
    let active = true;
    getAgentSession(accessToken, sessionId, controller.signal)
      .then((session) => {
        if (active && !controller.signal.aborted) setDetailState({ sessionId, session });
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) return;
        if (isApiCancelled(error)) {
          setSelectedSessionId((current) =>
            selectionAfterCancelledDetailRequest(current, sessionId),
          );
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          logout();
          return;
        }
        setDetailState({ sessionId, error: datasetErrorMessage(error, true) });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [accessToken, detailRetry, logout, selectedSessionId]);

  const filteredSessions = useMemo(
    () => filterSessionsByModality(
      filterAndSortSessions(datasetsForLifecycleView(sessions, archivedView), search, sort),
      modalityFilter,
    ),
    [archivedView, modalityFilter, search, sessions, sort],
  );

  async function submitImageUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!accessToken || !imageName.trim()) return;
    if (imageSource === "upload" && !imageFile) return;
    if (imageSource !== "upload" && imageSource !== "sample" && !imageReference.trim()) return;
    setImageUploadBusy(true);
    setImageUploadError("");
    try {
      const name = imageName.trim();
      const notes = imageNotes.trim() || undefined;
      if (imageAsyncImport) {
        const job = imageSource === "upload"
          ? await createDatasetImportUploadJob(accessToken, {
              modality: "image", name, file: imageFile as File, notes,
            })
          : await (async () => {
              const built = buildAsyncImportRequest({
                modality: "image",
                sourceKind: imageSource,
                name,
                reference: imageReference,
                notes,
              });
              if ("error" in built) throw new Error(built.error);
              return createDatasetImportJob(accessToken, {
                modality: "image", source_kind: imageSource, request: built.request,
              });
            })();
        setImageImportJob(job);
        setModalityFilter("image");
        requestPage(0);
        return;
      }
      const created =
        imageSource === "upload"
          ? await uploadImageDataset(accessToken, { name, file: imageFile as File, notes })
          : imageSource === "url"
            ? await importImageFromUrl(accessToken, { name, url: imageReference.trim(), notes })
            : imageSource === "kaggle"
              ? await importImageFromKaggle(accessToken, { name, kaggle_ref: imageReference.trim(), notes })
              : imageSource === "uci"
                ? await importImageFromUci(accessToken, { name, reference: imageReference.trim(), notes })
                : await createImageSample(accessToken, { name, notes });
      setImageUploadOpen(false);
      setImageName("");
      setImageFile(null);
      setImageReference("");
      setImageNotes("");
      setImagePreview(null);
      setModalityFilter("image");
      handleSessionCreated(created);
    } catch (error) {
      setImageUploadError(
        error instanceof ApiError
          ? error.message
          : "The image dataset could not be imported. Check the source and ZIP layout (class folders, split/class folders, or labels.csv) and try again.",
      );
    } finally {
      setImageUploadBusy(false);
    }
  }

  async function previewImageFile() {
    if (!accessToken || !imageFile) return;
    setImageUploadBusy(true);
    setImageUploadError("");
    try {
      setImagePreview(await previewImageArchive(accessToken, imageFile));
    } catch (error) {
      setImagePreview(null);
      setImageUploadError(error instanceof ApiError ? error.message : "The archive could not be previewed.");
    } finally {
      setImageUploadBusy(false);
    }
  }

  const requestPage = useCallback((offset: number) => {
    setListError("");
    setErrorOffset(null);
    if (offset === 0) {
      setInitialLoading(true);
      setLoadingMore(false);
      setSessions([]);
      setNextOffset(0);
      setHasMore(true);
    } else {
      setLoadingMore(true);
    }
    setPageRequest({ offset, generation: ++requestGeneration.current });
  }, []);

  // CR4-28: search runs on the server across all sessions, not only
  // the loaded page.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setServerSearch((current) => {
        if (current === search.trim()) return current;
        requestPage(0);
        return search.trim();
      });
    }, 350);
    return () => window.clearTimeout(timer);
  }, [search, requestPage]);

  useEffect(() => {
    if (!accessToken) return;
    const controller = new AbortController();
    getSessionQuota(accessToken, controller.signal)
      .then((result) => { if (!controller.signal.aborted) setQuota(result); })
      .catch(() => { /* quota is informational */ });
    return () => controller.abort();
  }, [accessToken, uploadNotice]);

  function handleLoadMore() {
    if (!hasMore || initialLoading || loadingMore) return;
    requestPage(nextOffset);
  }

  function handleRetry() {
    const offset = errorOffset ?? 0;
    requestPage(offset);
  }

  function handleSessionCreated(created: SessionDetails) {
    setArchivedView(false);
    createdSessions.current = [created, ...createdSessions.current.filter((session) => session.id !== created.id)];
    setSessions((current) => [created, ...current.filter((session) => session.id !== created.id)]);
    setHasMore(true);
    setSearch("");
    setUploadNotice(`“${created.name}” was added to your dataset sessions.`);
    requestPage(0);
  }

  function beginRename(session: SessionListItem) {
    setRenameTarget(session);
    setRenameValue(session.name);
    setRenameError("");
  }

  async function submitRename(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!renameTarget || !accessToken || !actionGate.current.tryStart()) return;
    const normalizedName = renameValue.trim();
    if (!normalizedName || normalizedName.length > DATASET_NAME_MAX_LENGTH || /[\u0000-\u001f\u007f]/.test(normalizedName)) {
      setRenameError("Enter a name with 1 to 255 printable characters.");
      actionGate.current.release();
      return;
    }
    const controller = new AbortController();
    actionController.current = controller;
    setActionBusy(true);
    setRenameError("");
    try {
      const updated = await renameDatasetSession(accessToken, renameTarget.id, normalizedName, controller.signal);
      if (!mounted.current || controller.signal.aborted) return;
      setSessions((current) => current.map((session) => session.id === updated.id ? { ...session, ...updated } : session));
      createdSessions.current = createdSessions.current.map((session) => session.id === updated.id ? { ...session, ...updated } : session);
      setDetailState((current) => current?.sessionId === updated.id ? { sessionId: updated.id, session: updated } : current);
      setUploadNotice(`“${renameTarget.name}” was renamed to “${updated.name}”.`);
      setRenameTarget(null);
    } catch (error) {
      if (!mounted.current || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) logout();
      setRenameError(datasetRenameFailureMessage(error));
    } finally {
      if (actionController.current === controller) actionController.current = null;
      actionGate.current.release();
      if (mounted.current) setActionBusy(false);
    }
  }

  function beginDelete(session: SessionListItem) {
    setDeleteTarget(session);
    setDeleteError("");
    setDeletePreview(null);
    setDeleteConfirmation("");
    void loadDeletePreview(session);
  }

  async function loadDeletePreview(target: SessionListItem) {
    if (!accessToken || !actionGate.current.tryStart()) return;
    const controller = new AbortController();
    actionController.current = controller;
    setActionBusy(true);
    setDeletePreviewLoading(true);
    setDeleteError("");
    try {
      const preview = await previewDatasetSessionDeletion(accessToken, target.id, controller.signal);
      if (!mounted.current || controller.signal.aborted) return;
      setDeletePreview(preview);
      setDeleteConfirmation("");
    } catch (error) {
      if (!mounted.current || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) logout();
      setDeleteError(datasetDeleteFailureMessage(error));
    } finally {
      if (actionController.current === controller) actionController.current = null;
      actionGate.current.release();
      if (mounted.current) {
        setActionBusy(false);
        setDeletePreviewLoading(false);
      }
    }
  }

  function beginLifecycleAction(session: SessionListItem, action: "archive" | "restore") {
    setLifecycleTarget({ session, action });
    setLifecycleError("");
  }

  async function confirmLifecycleAction() {
    if (!lifecycleTarget || !accessToken || !actionGate.current.tryStart()) return;
    const { session, action } = lifecycleTarget;
    const controller = new AbortController();
    actionController.current = controller;
    setActionBusy(true);
    setLifecycleError("");
    try {
      const updated = action === "archive"
        ? await archiveDatasetSession(accessToken, session.id, controller.signal)
        : await restoreDatasetSession(accessToken, session.id, controller.signal);
      if (!mounted.current || controller.signal.aborted) return;
      createdSessions.current = createdSessions.current.filter((item) => item.id !== updated.id);
      setLifecycleTarget(null);
      setUploadNotice(action === "archive"
        ? `“${session.name}” was archived. Its files and history remain available.`
        : `“${session.name}” was restored and is available for new analysis.`);
      requestPage(0);
    } catch (error) {
      if (!mounted.current || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) logout();
      setLifecycleError(error instanceof ApiError && error.status === 404
        ? "This dataset session is no longer available to your account."
        : "The dataset status could not be changed. Refresh the library and try again.");
    } finally {
      if (actionController.current === controller) actionController.current = null;
      actionGate.current.release();
      if (mounted.current) setActionBusy(false);
    }
  }

  async function confirmDelete() {
    const preview = deletePreview;
    if (
      !deleteTarget
      || !accessToken
      || !preview
      || !canConfirmDatasetDelete(preview, deleteConfirmation)
      || !actionGate.current.tryStart()
    ) return;
    const target = deleteTarget;
    const controller = new AbortController();
    actionController.current = controller;
    setActionBusy(true);
    setDeleteError("");
    try {
      const result = await deleteDatasetSession(accessToken, target.id, {
        confirmation_phrase: preview.confirmation_phrase,
        dependency_fingerprint: preview.dependency_fingerprint,
      }, controller.signal);
      if (!mounted.current || controller.signal.aborted) return;
      setSessions((current) => current.filter((session) => session.id !== target.id));
      createdSessions.current = createdSessions.current.filter((session) => session.id !== target.id);
      if (selectedSessionId === target.id) closeSessionDetails();
      setDeleteTarget(null);
      setDeletePreview(null);
      setDeleteConfirmation("");
      setUploadNotice(result.cleanup_pending
        ? `“${target.name}” was deleted. Storage cleanup remains pending and will be retried on a later library refresh.${result.preserved_prediction_history_count ? ` ${result.preserved_prediction_history_count} prediction history snapshot(s) were preserved.` : ""}`
        : `“${target.name}” was deleted.${result.preserved_prediction_history_count ? ` ${result.preserved_prediction_history_count} prediction history snapshot(s) were preserved.` : ""}`);
      // Refresh from the first server page so an offset-based next-page request
      // cannot skip a session after the deletion shifts the result set.
      requestPage(0);
    } catch (error) {
      if (!mounted.current || isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) logout();
      setDeleteError(datasetDeleteFailureMessage(error));
    } finally {
      if (actionController.current === controller) actionController.current = null;
      actionGate.current.release();
      if (mounted.current) setActionBusy(false);
    }
  }

  function openSessionDetails(sessionId: string) {
    setDetailState(null);
    setSelectedSessionId(sessionId);
  }

  function closeSessionDetails() {
    setSelectedSessionId(null);
  }

  function closeDeleteDialog() {
    if (actionBusy) return;
    setDeleteTarget(null);
    setDeletePreview(null);
    setDeleteConfirmation("");
    setDeleteError("");
  }

  function retrySessionDetails() {
    setDetailState(null);
    setDetailRetry((current) => current + 1);
  }

  const selectedSession = detailState?.sessionId === selectedSessionId ? detailState.session : undefined;
  const detailError = detailState?.sessionId === selectedSessionId ? detailState.error : undefined;
  const detailLoading = isDatasetDetailLoading(selectedSessionId, detailState);

  return (
    <>
      <AppShell
        title="Datasets"
        eyebrow="DATA LIBRARY"
        description="Browse, import, and manage dataset sessions connected to your workspace."
        breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Datasets" }]}
        activeItem="Datasets"
        homeHref="/workspace"
        actions={(
          <>
            <Button variant="outline" onClick={() => { setUploadNotice(""); setImageUploadError(""); setImageUploadOpen(true); }} leadingIcon={<Plus size={15} aria-hidden="true" />}>
              Add image dataset
            </Button>
            <Button onClick={() => { setUploadNotice(""); setImportDialogOpen(true); }} leadingIcon={<Plus size={15} aria-hidden="true" />}>
              Import dataset
            </Button>
          </>
        )}
      >
        <div className="datasets-page">
          {uploadNotice && <Alert tone="success" title="Dataset library updated">{uploadNotice}</Alert>}
          {quota && (
            <Alert tone={quota.datasets_used >= quota.datasets_limit ? "warning" : "info"} title="Dataset quota">
              {quota.datasets_used} of {quota.datasets_limit} datasets used
              ({quota.tabular_datasets} tabular, {quota.image_datasets} image) ·{" "}
              {formatBytes(quota.storage_bytes_used)} of {formatBytes(quota.storage_bytes_limit)} storage.
              {quota.datasets_used >= quota.datasets_limit
                ? " Delete or archive a dataset before adding another."
                : ""}
            </Alert>
          )}
          {listError && (
            <div className="datasets-list-error">
              <Alert tone="error" title="Dataset sessions unavailable">{listError}<ErrorSupportDetails error={listErrorRaw} /></Alert>
              {errorOffset !== null && <Button className="datasets-inline-retry" variant="outline" onClick={handleRetry}>Retry</Button>}
            </div>
          )}

          <Card className="datasets-toolbar-card">
            <div className="datasets-search-wrap">
              <Search size={15} aria-hidden="true" />
              <TextInput
                label={`Search ${archivedView ? "archived" : "active"} datasets`}
                type="search"
                value={search}
                onChange={(event) => setSearch(event.currentTarget.value)}
                placeholder="Search datasets"
                hint="Searches all your dataset sessions on the server by name, ID, or source."
              />
            </div>
            <ModalitySwitch value={modalityFilter} onChange={setModalityFilter} />
            <div className="datasets-lifecycle-switch" role="group" aria-label="Dataset lifecycle filter">
              <button
                type="button"
                aria-pressed={!archivedView}
                onClick={() => {
                  if (archivedView) {
                    setArchivedView(false);
                    requestPage(0);
                  }
                }}
              >
                Active
              </button>
              <button
                type="button"
                aria-pressed={archivedView}
                onClick={() => {
                  if (!archivedView) {
                    setArchivedView(true);
                    requestPage(0);
                  }
                }}
              >
                Archived
              </button>
            </div>
            <SelectField
              label="Sort sessions"
              value={sort}
              onChange={(event) => setSort(event.currentTarget.value as DatasetSortOrder)}
              options={[
                { label: "Newest first", value: "newest" },
                { label: "Oldest first", value: "oldest" },
                { label: "Name A to Z", value: "name_asc" },
                { label: "Name Z to A", value: "name_desc" },
              ]}
            />
          </Card>

          <section className="datasets-list-section" aria-labelledby="datasets-list-heading">
            <div className="datasets-list-heading">
              <div>
                <span className="section-overline">{archivedView ? "ARCHIVE" : "DATA LIBRARY"}</span>
                <h2 id="datasets-list-heading">{archivedView ? "Archived datasets" : "Active datasets"}</h2>
              </div>
              {!initialLoading && (
                <span>
                  {filteredSessions.length.toLocaleString(intlLocale(currentLocale()))} shown · {sessions.length.toLocaleString(intlLocale(currentLocale()))} loaded
                </span>
              )}
            </div>

            {initialLoading && sessions.length === 0 ? (
              <Card className="datasets-table-card"><SessionListSkeleton /></Card>
            ) : filteredSessions.length > 0 ? (
              <Card className="datasets-table-card">
                <div className="datasets-table-scroll" role="region" aria-label="Dataset sessions table" tabIndex={0}>
                  <table className="dashboard-table datasets-table">
                    <caption className="sr-only">
                      {archivedView ? "Archived" : "Active"} dataset sessions and available actions
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">Dataset / session</th>
                        <th scope="col">Source</th>
                        <th scope="col">Status</th>
                        <th scope="col">Target</th>
                        <th scope="col">Task type</th>
                        <th scope="col">Created</th>
                        <th scope="col"><span className="sr-only">Actions</span></th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredSessions.map((session) => (
                        <tr key={session.id}>
                          <th scope="row">
                            <span className="datasets-name bidi-isolate" dir="auto" title={session.name}>{session.name}</span>
                            <code className="datasets-session-id" title={session.id}>Session {shortId(session.id)}</code>
                          </th>
                          <td data-label="Source">
                            <Badge className="datasets-source-badge" tone={sessionModality(session) === "image" ? "brand" : "neutral"}>
                              {sessionModality(session) === "image" ? "Image" : "Tabular"}
                            </Badge>{" "}
                            <Badge className="datasets-source-badge" tone="neutral">{session.source_type ?? "Unknown source"}</Badge>
                          </td>
                          <td data-label="Status"><Badge tone={statusTone(session.status)} marker="dot">{session.status.replaceAll("_", " ")}</Badge></td>
                          <td data-label="Target">{session.target_column || <span className="datasets-muted">—</span>}</td>
                          <td data-label="Task type">{sessionModality(session) === "image" ? "image classification" : session.task_type || <span className="datasets-muted">—</span>}</td>
                          <td data-label="Created"><time dateTime={session.created_at}>{formatDate(session.created_at)}</time></td>
                          <td data-label="Actions">
                            <div className="datasets-row-actions">
                              {!isArchivedDataset(session) && (
                                <Link
                                  className="button button-primary datasets-use-action"
                                  href={`/workspace/agent?session_id=${encodeURIComponent(session.id)}`}
                                >
                                  Use dataset <ArrowUpRight size={14} aria-hidden="true" />
                                </Link>
                              )}
                              <Button type="button" variant="outline" leadingIcon={<FileSearch size={14} aria-hidden="true" />} onClick={() => openSessionDetails(session.id)}>
                                Details
                              </Button>
                              <details className="datasets-row-more">
                                <summary aria-label={`More actions for ${session.name}`}>
                                  <MoreHorizontal size={17} aria-hidden="true" />
                                  <span>More</span>
                                </summary>
                                <div className="datasets-row-more-actions">
                                  <Button type="button" variant="ghost" leadingIcon={<Pencil size={14} aria-hidden="true" />} disabled={actionBusy} onClick={(event) => { event.currentTarget.closest("details")?.removeAttribute("open"); beginRename(session); }}>
                                    Rename
                                  </Button>
                                  {isArchivedDataset(session) ? (
                                    <Button type="button" variant="ghost" leadingIcon={<RotateCcw size={14} aria-hidden="true" />} disabled={actionBusy} onClick={(event) => { event.currentTarget.closest("details")?.removeAttribute("open"); beginLifecycleAction(session, "restore"); }}>
                                      Restore
                                    </Button>
                                  ) : (
                                    <Button type="button" variant="ghost" leadingIcon={<Archive size={14} aria-hidden="true" />} disabled={actionBusy} onClick={(event) => { event.currentTarget.closest("details")?.removeAttribute("open"); beginLifecycleAction(session, "archive"); }}>
                                      Archive
                                    </Button>
                                  )}
                                  <Link className="button button-ghost" href={`/workspace/results?session_id=${encodeURIComponent(session.id)}`}>
                                    Results
                                  </Link>
                                  <Button type="button" variant="destructive" leadingIcon={<Trash2 size={14} aria-hidden="true" />} disabled={actionBusy} onClick={(event) => { event.currentTarget.closest("details")?.removeAttribute("open"); beginDelete(session); }}>
                                    Permanently delete
                                  </Button>
                                </div>
                              </details>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            ) : sessions.length > 0 ? (
              <Card className="datasets-empty-card">
                <EmptyState
                  title={`No matching ${archivedView ? "archived" : "active"} datasets`}
                  description="Search runs on the server across all your sessions. Try a different name, ID, or source."
                  action={<Button type="button" variant="outline" onClick={() => setSearch("")}>Clear search</Button>}
                />
              </Card>
            ) : !initialLoading && !listError ? (
              <Card className="datasets-empty-card datasets-no-sessions">
                <EmptyState
                  title={archivedView ? "No archived datasets" : "No dataset sessions yet"}
                  description={archivedView
                    ? "Datasets you archive will appear here. Their runs, models, and files stay available."
                    : "Upload a dataset to create a session. It will appear here without starting an analysis."}
                  action={<Button onClick={() => setImportDialogOpen(true)} leadingIcon={<Plus size={14} aria-hidden="true" />}>Import dataset</Button>}
                  illustration="/images/identity/datasets.webp"
                />
              </Card>
            ) : null}

            <div className="datasets-pagination" aria-live="polite">
              <p>
                {hasMore
                  ? `${sessions.length.toLocaleString(intlLocale(currentLocale()))} matching sessions loaded; more are available.`
                  : `The server returned ${sessions.length.toLocaleString(intlLocale(currentLocale()))} sessions across the loaded pages.`}
              </p>
              {hasMore && sessions.length > 0 && (
                <Button type="button" variant="outline" loading={loadingMore} disabled={initialLoading} onClick={handleLoadMore}>
                  Load more sessions
                </Button>
              )}
              {!hasMore && sessions.length >= SESSION_PAGE_SIZE && <span className="datasets-end-note">No more sessions were returned.</span>}
            </div>
          </section>
        </div>
      </AppShell>

      {accessToken && (
        <DatasetImportDialog
          open={importDialogOpen}
          token={accessToken}
          onClose={() => setImportDialogOpen(false)}
          onUpload={() => { setUploadNotice(""); setUploadOpen(true); }}
          onCreated={handleSessionCreated}
          onUnauthorized={logout}
          onJobsChanged={() => requestPage(0)}
        />
      )}

      {accessToken && (
        <UploadDatasetDialog
          open={uploadOpen}
          token={accessToken}
          onClose={() => setUploadOpen(false)}
          onCreated={handleSessionCreated}
          onJobsChanged={() => requestPage(0)}
        />
      )}

      <Modal open={Boolean(selectedSessionId)} onClose={closeSessionDetails} title={selectedSession?.name ?? "Dataset details"}>
        {detailLoading ? (
          <div className="dataset-detail-loading" role="status" aria-label="Loading dataset details"><Skeleton /><Skeleton /><Skeleton /></div>
        ) : detailError ? (
          <div className="dataset-detail-error">
            <Alert tone="error" title="Could not load details">{detailError}</Alert>
            <Button type="button" variant="outline" onClick={retrySessionDetails}>Try again</Button>
          </div>
        ) : selectedSession && accessToken ? (
          <DatasetDetails session={selectedSession} token={accessToken} onUnauthorized={logout} />
        ) : null}
      </Modal>

      <Modal
        open={imageUploadOpen}
        onClose={() => { if (!imageUploadBusy) setImageUploadOpen(false); }}
        title="Add image classification dataset"
        description="Class folders, train/val/test split folders, or images with labels.csv (jpg, png, webp, bmp). Import from a local ZIP, public URL, Kaggle, UCI archive, or the built-in sample."
      >
        <form className="dataset-management-form" onSubmit={submitImageUpload}>
          <TextInput
            label="Dataset name"
            value={imageName}
            maxLength={DATASET_NAME_MAX_LENGTH}
            required
            disabled={imageUploadBusy}
            onChange={(event) => setImageName(event.currentTarget.value)}
          />
          <div role="group" aria-label="Image dataset source" style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {([
              ["upload", "Local ZIP"],
              ["url", "Public URL"],
              ["kaggle", "Kaggle"],
              ["uci", "UCI"],
              ["sample", "Sample"],
            ] as const).map(([value, label]) => (
              <Button
                key={value}
                type="button"
                variant={imageSource === value ? "primary" : "outline"}
                aria-pressed={imageSource === value}
                disabled={imageUploadBusy}
                onClick={() => { setImageSource(value); setImagePreview(null); setImageUploadError(""); }}
              >
                {label}
              </Button>
            ))}
          </div>
          {imageSource === "upload" && (
            <TextInput
              label="Image ZIP archive"
              type="file"
              accept=".zip,application/zip"
              required
              disabled={imageUploadBusy}
              onChange={(event) => { setImageFile(event.currentTarget.files?.[0] ?? null); setImagePreview(null); }}
              hint="ZIP up to 500 MB, up to 20,000 images and 200 classes (jpg, png, webp, bmp). Unsafe archives (traversal, symlinks, zip bombs, disguised files) are rejected."
            />
          )}
          {imageSource === "url" && (
            <TextInput label="Public ZIP URL" value={imageReference} required disabled={imageUploadBusy}
              onChange={(event) => setImageReference(event.currentTarget.value)}
              hint="Direct HTTPS link to an image ZIP. Private/internal addresses are blocked." />
          )}
          {imageSource === "kaggle" && (
            <TextInput label="Kaggle dataset" value={imageReference} required disabled={imageUploadBusy}
              onChange={(event) => setImageReference(event.currentTarget.value)}
              hint="owner/dataset or a Kaggle dataset URL. Uses the server-configured Kaggle credentials." />
          )}
          {imageSource === "uci" && (
            <TextInput label="UCI dataset ID, name, or URL" value={imageReference} required disabled={imageUploadBusy}
              onChange={(event) => setImageReference(event.currentTarget.value)}
              hint="Supported where UCI exposes an official ZIP archive of images; otherwise use URL/ZIP import." />
          )}
          {imageSource === "sample" && (
            <p>Creates a synthetic shapes dataset (circles, squares, triangles) so you can try the full image workflow immediately.</p>
          )}
          <TextInput label="Notes (optional)" value={imageNotes} maxLength={DATASET_NOTES_MAX_LENGTH} disabled={imageUploadBusy}
            onChange={(event) => setImageNotes(event.currentTarget.value)} />
          {imagePreview && (
            <Alert tone={imagePreview.importable ? "success" : "warning"} title="Archive preview">
              {imagePreview.total_images} images · {imagePreview.classes.map((c) => `${c.name} ${c.count}`).join(", ")}
              {Object.keys(imagePreview.source_splits).length > 0
                ? ` · splits ${Object.entries(imagePreview.source_splits).map(([k, v]) => `${k} ${v}`).join(", ")}`
                : ""}
              {imagePreview.importable ? "" : " · some classes are below the minimum per class"}
            </Alert>
          )}
          <CheckboxField
            label="Import in the background so I can keep working"
            checked={imageAsyncImport}
            disabled={imageUploadBusy}
            onChange={(event) => { setImageAsyncImport(event.currentTarget.checked); setImageUploadError(""); }}
          />
          {imageAsyncImport && (
            <p>
              Creates an import job you can track, cancel, or retry here and in
              dataset details. You may close this dialog while it runs.
            </p>
          )}
          {imageImportJob && accessToken && (
            <ImportJobStatus
              key={imageImportJob.id}
              token={accessToken}
              job={imageImportJob}
              onJobChange={(job) => {
                setImageImportJob(job);
                if (job.status === "succeeded") requestPage(0);
              }}
            />
          )}
          {imageUploadError && <Alert tone="error" title="Import failed">{imageUploadError}</Alert>}
          <div className="dataset-management-actions">
            <Button type="button" variant="ghost" disabled={imageUploadBusy} onClick={() => setImageUploadOpen(false)}>Cancel</Button>
            {imageSource === "upload" && (
              <Button type="button" variant="outline" disabled={imageUploadBusy || !imageFile}
                onClick={() => void previewImageFile()}>
                Preview layout
              </Button>
            )}
            <Button type="submit" loading={imageUploadBusy}
              disabled={imageUploadBusy || !imageName.trim() || (imageSource === "upload" && !imageFile) || (imageSource !== "upload" && imageSource !== "sample" && !imageReference.trim())}>
              Add image dataset
            </Button>
          </div>
        </form>
      </Modal>

      <Modal
        open={Boolean(renameTarget)}
        onClose={() => { if (!actionBusy) setRenameTarget(null); }}
        title={`Rename ${renameTarget?.name ?? "dataset"}`}
      >
        <form className="dataset-management-form" onSubmit={submitRename}>
          <TextInput
            label="Dataset name"
            value={renameValue}
            maxLength={DATASET_NAME_MAX_LENGTH}
            disabled={actionBusy}
            onChange={(event) => setRenameValue(event.currentTarget.value)}
            hint="Renaming changes the session label only; the imported data and session ID stay the same."
          />
          {renameError && <Alert tone="error" title="Rename failed">{renameError}</Alert>}
          <div className="dataset-management-actions">
            <Button type="button" variant="ghost" disabled={actionBusy} onClick={() => setRenameTarget(null)}>Cancel</Button>
            <Button type="submit" loading={actionBusy} disabled={actionBusy}>Save name</Button>
          </div>
        </form>
      </Modal>

      <Modal
        open={Boolean(deleteTarget)}
        onClose={closeDeleteDialog}
        title={`Permanently delete ${deleteTarget?.name ?? "dataset"}?`}
      >
        <div className="dataset-management-form">
          <p>Review every associated run, model, artifact, and stored file below. Permanent deletion removes the session and its dependent records.</p>
          {deletePreviewLoading && (
            <div className="dataset-detail-loading" role="status" aria-label="Loading deletion dependencies">
              <Skeleton /><Skeleton /><Skeleton />
            </div>
          )}
          {deletePreview && (
            <>
              <dl className="dataset-detail-list">
                <div><dt>Runs</dt><dd>{deletePreview.runs.length}</dd></div>
                <div><dt>Experiments</dt><dd>{deletePreview.experiments.length}</dd></div>
                <div><dt>Model versions</dt><dd>{deletePreview.model_versions.length}</dd></div>
                <div><dt>Artifacts</dt><dd>{deletePreview.artifacts.length}</dd></div>
                <div><dt>Stored files</dt><dd>{deletePreview.storage_files.length}</dd></div>
                <div><dt>Messages / operations</dt><dd>{deletePreview.record_counts.messages} / {deletePreview.record_counts.operations}</dd></div>
                <div><dt>Run events / plans</dt><dd>{deletePreview.record_counts.run_events} / {deletePreview.record_counts.analysis_plans}</dd></div>
                <div><dt>Dataset source records</dt><dd>{deletePreview.record_counts.dataset_sources}</dd></div>
                <div><dt>Recent usage entries</dt><dd>{deletePreview.record_counts.recent_usage_entries}</dd></div>
              </dl>

              {deletePreview.runs.length > 0 && (
                <section aria-labelledby="delete-preview-runs">
                  <h3 id="delete-preview-runs">Runs and states</h3>
                  <ul>
                    {deletePreview.runs.map((run) => (
                      <li key={run.id}><code title={run.id}>{shortId(run.id)}</code> · {run.status}{run.current_step ? ` · ${run.current_step}` : ""}</li>
                    ))}
                  </ul>
                </section>
              )}
              {deletePreview.experiments.length > 0 && (
                <section aria-labelledby="delete-preview-experiments">
                  <h3 id="delete-preview-experiments">Experiments</h3>
                  <ul>
                    {deletePreview.experiments.map((experiment) => (
                      <li key={experiment.id}>{experiment.name} · Run <code title={experiment.run_id}>{shortId(experiment.run_id)}</code></li>
                    ))}
                  </ul>
                </section>
              )}
              {deletePreview.model_versions.length > 0 && (
                <section aria-labelledby="delete-preview-models">
                  <h3 id="delete-preview-models">Model versions</h3>
                  <ul>
                    {deletePreview.model_versions.map((model) => (
                      <li key={model.id}>{model.model_name} v{model.version} · {model.artifact_available ? "artifact stored" : "artifact unavailable"}</li>
                    ))}
                  </ul>
                </section>
              )}
              {deletePreview.artifacts.length > 0 && (
                <section aria-labelledby="delete-preview-artifacts">
                  <h3 id="delete-preview-artifacts">Reports and generated artifacts</h3>
                  <ul>
                    {deletePreview.artifacts.map((artifact) => (
                      <li key={artifact.id}>
                        {artifact.artifact_type}: <code>{artifact.name}</code>
                        {artifact.size_bytes !== null ? ` · ${formatFileSize(artifact.size_bytes)}` : ""}
                        {artifact.shared_with_other_sessions ? " · shared file retained" : ""}
                      </li>
                    ))}
                  </ul>
                </section>
              )}
              {deletePreview.storage_files.length > 0 && (
                <section aria-labelledby="delete-preview-files">
                  <h3 id="delete-preview-files">Stored dataset and generated files</h3>
                  <ul>
                    {deletePreview.storage_files.map((file) => (
                      <li key={file.name}>
                        <code>{file.name}</code> · {formatFileSize(file.size_bytes)}
                        {file.shared_with_other_sessions ? " · shared file retained" : ""}
                      </li>
                    ))}
                  </ul>
                </section>
              )}
              {deletePreview.preserved_prediction_history_count > 0 && (
                <Alert tone="info" title="Prediction history is preserved">
                  {deletePreview.preserved_prediction_history_count} immutable prediction history snapshot(s) will remain in your account after the Dataset Session is deleted.
                </Alert>
              )}
              {deletePreview.blocking_runs.length > 0 && (
                <Alert tone="error" title="Active Runs block deletion">
                  {deletePreview.blocking_runs.map((run) => `Run ${shortId(run.id)} (${run.status})`).join(", ")}. Use the existing safe cancellation flow, wait for a terminal state, then refresh this preview.
                </Alert>
              )}
              {deletePreview.active_session_status && deletePreview.blocking_runs.length === 0 && (
                <Alert tone="error" title="Dataset processing blocks deletion">
                  Session state: {deletePreview.active_session_status}. Wait for processing to finish, then refresh the preview.
                </Alert>
              )}
              {deletePreview.unsafe_storage_paths.length > 0 && (
                <Alert tone="error" title="Storage ownership could not be verified">
                  {deletePreview.unsafe_storage_paths.join("; ")}
                </Alert>
              )}
              <TextInput
                label={`Type ${deletePreview.confirmation_phrase} to confirm`}
                value={deleteConfirmation}
                disabled={actionBusy || !deletePreview.can_delete}
                onChange={(event) => setDeleteConfirmation(event.currentTarget.value)}
                autoComplete="off"
              />
            </>
          )}
          {deleteError && <Alert tone="error" title="Deletion blocked or unavailable">{deleteError}</Alert>}
          <div className="dataset-management-actions">
            {deleteError && !deletePreviewLoading && deleteTarget && (
              <Button type="button" variant="outline" disabled={actionBusy} onClick={() => void loadDeletePreview(deleteTarget)}>
                Refresh preview
              </Button>
            )}
            <Button type="button" variant="ghost" disabled={actionBusy} onClick={closeDeleteDialog}>Keep dataset</Button>
            <Button
              type="button"
              variant="destructive"
              loading={actionBusy && !deletePreviewLoading}
              disabled={actionBusy || !canConfirmDatasetDelete(deletePreview, deleteConfirmation)}
              onClick={() => void confirmDelete()}
            >
              Permanently delete
            </Button>
          </div>
        </div>
      </Modal>

      <Modal
        open={Boolean(lifecycleTarget)}
        onClose={() => { if (!actionBusy) setLifecycleTarget(null); }}
        title={`${lifecycleTarget?.action === "archive" ? "Archive" : "Restore"} ${lifecycleTarget?.session.name ?? "dataset"}?`}
      >
        <div className="dataset-management-form">
          {lifecycleTarget?.action === "archive" ? (
            <p>Archiving removes this dataset from active selection and recent suggestions. Existing runs, results, models, reports, and files remain available.</p>
          ) : (
            <p>Restoring makes this existing dataset available for new analysis again. Its existing session and history are reused; restoration does not promote a model.</p>
          )}
          {lifecycleError && <Alert tone="error" title="Dataset status was not changed">{lifecycleError}</Alert>}
          <div className="dataset-management-actions">
            <Button type="button" variant="ghost" disabled={actionBusy} onClick={() => setLifecycleTarget(null)}>Cancel</Button>
            <Button type="button" loading={actionBusy} disabled={actionBusy} onClick={() => void confirmLifecycleAction()}>
              {lifecycleTarget?.action === "archive" ? "Archive dataset" : "Restore dataset"}
            </Button>
          </div>
        </div>
      </Modal>
    </>
  );
}

export function DatasetsPage() {
  return <DatasetsPageContent />;
}
