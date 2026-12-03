import type { SessionListItem } from "@/types/api";

export type DatasetSortOrder = "newest" | "oldest" | "name_asc" | "name_desc";
export type DatasetImportSource = "url" | "uci" | "kaggle";

export interface DatasetURLPreviewSettings {
  delimiter: "auto" | "," | "\t" | ";" | "|";
  hasHeader: boolean;
  archiveMember: string;
}

export function datasetURLPreviewKey(url: string, settings: DatasetURLPreviewSettings): string {
  return JSON.stringify([url.trim(), settings.delimiter, settings.hasHeader, settings.archiveMember]);
}

export function hasReusableDatasetURLPreview(
  preview: { preview_id: string | null; requires_archive_member: boolean } | null,
  previewKey: string | null,
  currentKey: string,
): boolean {
  return Boolean(
    preview
    && preview.preview_id
    && !preview.requires_archive_member
    && previewKey === currentKey,
  );
}

export function canShowDatasetURLImportButton(
  step: "source" | "preview",
  preview: { preview_id: string | null; requires_archive_member: boolean } | null,
  previewKey: string | null,
  currentKey: string,
): boolean {
  return step === "preview" && hasReusableDatasetURLPreview(preview, previewKey, currentKey);
}

export class DatasetActionGate {
  private active = false;

  isActive(): boolean {
    return this.active;
  }

  tryStart(): boolean {
    if (this.active) return false;
    this.active = true;
    return true;
  }

  release(): void {
    this.active = false;
  }
}

export function filterAndSortSessions(
  sessions: SessionListItem[],
  search: string,
  sort: DatasetSortOrder,
): SessionListItem[] {
  const query = search.trim().toLocaleLowerCase();
  const filtered = query
    ? sessions.filter((session) => session.name.toLocaleLowerCase().includes(query)
      || session.id.toLocaleLowerCase().includes(query)
      || (session.source_type ?? "").toLocaleLowerCase().includes(query))
    : [...sessions];

  return filtered.sort((left, right) => {
    if (sort === "name_asc" || sort === "name_desc") {
      const order = left.name.localeCompare(right.name, undefined, { sensitivity: "base" });
      return sort === "name_asc" ? order : -order;
    }
    const leftDate = Date.parse(left.created_at);
    const rightDate = Date.parse(right.created_at);
    const safeLeft = Number.isFinite(leftDate) ? leftDate : 0;
    const safeRight = Number.isFinite(rightDate) ? rightDate : 0;
    return sort === "oldest" ? safeLeft - safeRight : safeRight - safeLeft;
  });
}

export function datasetRenameFailureMessage(error: unknown): string {
  const failure = typeof error === "object" && error !== null
    ? error as { name?: unknown; status?: unknown; message?: unknown }
    : {};
  if (failure.name === "ApiCancelledError") return "";
  if (failure.name === "ApiTimeoutError") return "The rename request took too long. Refresh the library to confirm the current name.";
  if (failure.name === "ApiNetworkError" && typeof failure.message === "string") return failure.message;
  if (failure.name === "ApiError" && failure.status === 404) return "This dataset session is no longer available to your account.";
  if (failure.name === "ApiError" && failure.status === 422) return "Enter a name with 1 to 255 printable characters.";
  if (failure.name === "ApiError" && typeof failure.status === "number" && failure.status >= 500) return "The dataset name could not be updated. Try again shortly.";
  return "The dataset name could not be updated.";
}

export function datasetDeleteFailureMessage(error: unknown): string {
  const failure = typeof error === "object" && error !== null
    ? error as { name?: unknown; status?: unknown; message?: unknown }
    : {};
  if (failure.name === "ApiCancelledError") return "";
  if (failure.name === "ApiTimeoutError") return "The deletion result is uncertain. Refresh the library before trying again.";
  if (failure.name === "ApiNetworkError") return "The deletion result is uncertain. Refresh the library before trying again.";
  if (failure.name === "ApiError" && failure.status === 404) return "This dataset session is no longer available to your account.";
  if (failure.name === "ApiError" && failure.status === 409) return "Deletion is blocked while work is active or when the session has runs, models, messages, operations, or saved artifacts.";
  if (failure.name === "ApiError" && failure.status === 503) return "The deletion could not be confirmed safely. Refresh the library and try again if the dataset remains.";
  return "The dataset could not be deleted. Refresh the library and try again.";
}

export function datasetImportFailureMessage(error: unknown, source: DatasetImportSource): string {
  const failure = typeof error === "object" && error !== null
    ? error as { name?: unknown; status?: unknown; message?: unknown }
    : {};
  if (failure.name === "ApiCancelledError") return "";
  if (failure.name === "ApiTimeoutError" || failure.name === "ApiNetworkError") {
    return "The import result may be uncertain. Check the Dataset Library before retrying.";
  }
  if (failure.name === "ApiError" && (failure.status === 401 || failure.status === 403)) return "Your sign-in session expired. Sign in again to continue.";
  if (source === "uci" && failure.name === "ApiError" && failure.status === 502) {
    return "The UCI Repository could not be reached. Check the connection and try again.";
  }
  if (source === "uci" && failure.name === "ApiError" && failure.status === 504) {
    return "The UCI Repository request timed out. Try previewing the dataset again.";
  }
  if (source === "uci" && failure.name === "ApiError" && failure.status === 413) {
    return "This UCI dataset exceeds the server's import size limit.";
  }
  if (source === "url" && failure.name === "ApiError" && failure.status === 409) {
    return "The remote dataset preview expired or is no longer valid. Preview it again before importing.";
  }
  if (failure.name === "ApiError" && failure.status === 422) {
    return source === "url"
      ? "The URL or downloaded file could not be used. Check the URL and supported CSV, TSV, JSON, or Excel format."
      : "The Kaggle reference or downloaded dataset could not be used. Check the dataset identifier and supported files.";
  }
  if (source === "kaggle" && failure.name === "ApiError" && failure.status === 503) return "Kaggle credentials are missing or invalid. Ask the administrator to configure Kaggle access.";
  if (failure.name === "ApiError" && failure.status === 504) return "The import timed out. Check the Dataset Library before retrying.";
  if (failure.name === "ApiError" && typeof failure.status === "number" && failure.status >= 500) return "The import service could not complete the request. Check the Dataset Library before retrying.";
  if (source === "uci") return "The UCI import could not be completed.";
  return source === "url" ? "The URL import could not be completed." : "The Kaggle import could not be completed.";
}
