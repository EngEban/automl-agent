/**
 * Pure contracts for shared dataset versions / asynchronous imports.
 * Mirrors backend SUPPORTED in dataset_import_service.py: tabular UCI
 * and tabular sample have no async route and must stay synchronous.
 */
import type {
  AsyncImportModality,
  AsyncImportRequest,
  AsyncImportSourceKind,
  DatasetImportJobInfo,
} from "@/features/datasets/dataset-api";

const SUPPORTED: ReadonlySet<string> = new Set([
  "image:url",
  "image:kaggle",
  "image:uci",
  "image:sample",
  "image:upload",
  "tabular:url",
  "tabular:kaggle",
  "tabular:upload",
]);

export function supportsAsyncImport(
  modality: AsyncImportModality,
  sourceKind: AsyncImportSourceKind,
): boolean {
  return SUPPORTED.has(`${modality}:${sourceKind}`);
}

export const ACTIVE_IMPORT_STATUSES: ReadonlySet<string> = new Set([
  "queued",
  "running",
  "cancelling",
]);

export function isActiveImportJob(job: Pick<DatasetImportJobInfo, "status">): boolean {
  return ACTIVE_IMPORT_STATUSES.has(job.status);
}

export function canCancelImportJob(job: Pick<DatasetImportJobInfo, "status">): boolean {
  return job.status === "queued" || job.status === "running";
}

export function canRetryImportJob(job: Pick<DatasetImportJobInfo, "status">): boolean {
  return job.status === "failed" || job.status === "cancelled";
}

export function importJobStatusLabel(status: string): string {
  return status.replaceAll("_", " ");
}

/**
 * Build the allowlisted async-import request for a supported source, or
 * return an error message. Only fields the backend persists are sent;
 * synchronous-only options (delimiter, archive member, preview id) are
 * deliberately not forwarded.
 */
export function buildAsyncImportRequest(input: {
  modality: AsyncImportModality;
  sourceKind: Exclude<AsyncImportSourceKind, "upload">;
  name: string;
  reference?: string;
  notes?: string;
  targetColumn?: string;
}): { request: AsyncImportRequest } | { error: string } {
  if (!supportsAsyncImport(input.modality, input.sourceKind)) {
    return {
      error: `Background import is not supported for ${input.modality} ${input.sourceKind}; use the synchronous import instead.`,
    };
  }
  const name = input.name.trim();
  if (!name || name.length > 255) {
    return { error: "Enter a dataset name with 1 to 255 characters." };
  }
  const reference = input.reference?.trim() ?? "";
  const request: AsyncImportRequest = { name };
  if (input.notes?.trim()) request.notes = input.notes.trim();
  if (input.modality === "tabular" && input.targetColumn?.trim()) {
    request.target_column = input.targetColumn.trim();
  }
  if (input.sourceKind === "url") {
    if (!reference) return { error: "Enter a dataset URL." };
    try {
      const parsed = new URL(reference);
      if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
        throw new Error("unsupported scheme");
      }
    } catch {
      return { error: "Enter an absolute HTTP or HTTPS URL." };
    }
    request.url = reference;
  } else if (input.sourceKind === "kaggle") {
    if (!reference) return { error: "Enter a Kaggle dataset identifier or URL." };
    request.kaggle_ref = reference;
  } else if (input.sourceKind === "uci") {
    if (!reference) return { error: "Enter a UCI dataset URL, ID, or name." };
    request.reference = reference;
  }
  return { request };
}
