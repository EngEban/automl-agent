export interface UploadSelection {
  fileName: string;
  fileSize: number;
  fileLastModified: number;
  name: string;
  targetColumn: string;
}

export interface PendingUploadOperation {
  idempotencyKey: string;
  selection: UploadSelection;
}

export interface UploadStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export class PendingUploadStateError extends Error {
  constructor() {
    super("The saved upload retry state could not be read safely.");
    this.name = "PendingUploadStateError";
  }
}

export function pendingUploadStorageKey(userId: string): string {
  return `automl:pending-dataset-upload:${encodeURIComponent(userId)}`;
}

function isSelection(value: unknown): value is UploadSelection {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<UploadSelection>;
  return typeof candidate.fileName === "string"
    && typeof candidate.fileSize === "number"
    && Number.isFinite(candidate.fileSize)
    && typeof candidate.fileLastModified === "number"
    && Number.isFinite(candidate.fileLastModified)
    && typeof candidate.name === "string"
    && typeof candidate.targetColumn === "string";
}

function parseOperation(raw: string): PendingUploadOperation {
  try {
    const value: unknown = JSON.parse(raw);
    if (!value || typeof value !== "object") throw new PendingUploadStateError();
    const candidate = value as Partial<PendingUploadOperation>;
    if (
      typeof candidate.idempotencyKey !== "string"
      || !UUID_PATTERN.test(candidate.idempotencyKey)
      || !isSelection(candidate.selection)
    ) {
      throw new PendingUploadStateError();
    }
    return {
      idempotencyKey: candidate.idempotencyKey,
      selection: candidate.selection,
    };
  } catch (error) {
    if (error instanceof PendingUploadStateError) throw error;
    throw new PendingUploadStateError();
  }
}

export function readPendingUpload(
  storage: UploadStorage,
  userId: string,
): PendingUploadOperation | null {
  const raw = storage.getItem(pendingUploadStorageKey(userId));
  return raw === null ? null : parseOperation(raw);
}

export function ensurePendingUpload(
  storage: UploadStorage,
  userId: string,
  selection: UploadSelection,
  createKey: () => string,
): PendingUploadOperation {
  const key = pendingUploadStorageKey(userId);
  const raw = storage.getItem(key);
  if (raw !== null) return parseOperation(raw);

  const idempotencyKey = createKey();
  if (!UUID_PATTERN.test(idempotencyKey)) throw new PendingUploadStateError();
  const operation = { idempotencyKey, selection };
  storage.setItem(key, JSON.stringify(operation));
  return operation;
}

export function matchesUploadSelection(
  operation: PendingUploadOperation,
  selection: UploadSelection,
): boolean {
  return operation.selection.fileName === selection.fileName
    && operation.selection.fileSize === selection.fileSize
    && operation.selection.fileLastModified === selection.fileLastModified
    && operation.selection.name === selection.name
    && operation.selection.targetColumn === selection.targetColumn;
}

export function clearPendingUpload(
  storage: UploadStorage,
  userId: string,
  idempotencyKey: string,
): boolean {
  const key = pendingUploadStorageKey(userId);
  const raw = storage.getItem(key);
  if (raw === null || parseOperation(raw).idempotencyKey !== idempotencyKey) return false;
  storage.removeItem(key);
  return true;
}

export function uploadProgressStage(loaded: number, total: number | null): "uploading" | "processing" {
  return total !== null && total > 0 && loaded >= total ? "processing" : "uploading";
}

export type UploadFailureOutcome = {
  state: "error" | "cancelled";
  clearPendingOperation: boolean;
};

export function uploadFailureOutcome({
  cancelled,
  status,
}: {
  cancelled: boolean;
  status?: number;
}): UploadFailureOutcome {
  if (cancelled) return { state: "cancelled", clearPendingOperation: false };
  return {
    state: "error",
    clearPendingOperation: status !== undefined
      && [400, 401, 403, 413, 422].includes(status),
  };
}

export function uploadFailureMessage({
  cancelled,
  networkOrTimeout,
  status,
}: {
  cancelled: boolean;
  networkOrTimeout: boolean;
  status?: number;
}): string {
  if (cancelled) {
    return "Upload cancelled. The server may have received it; retry with the same file and details to safely confirm the result.";
  }
  if (networkOrTimeout) {
    return "We could not confirm whether the upload completed. Retry with the same file and details to safely check the result.";
  }
  if (status === 413) return "This file exceeds the server's upload size limit.";
  if (status === 400 || status === 422) {
    return "The dataset was rejected. Check the file type, file contents, and session details before retrying.";
  }
  if (status === 401 || status === 403) {
    return "Your session has expired. Sign in again before retrying the upload.";
  }
  if (status === 409) {
    return "The server rejected this retry because its key belongs to a different upload. Check your dataset list before starting a new upload.";
  }
  return "We could not confirm the upload result. Retry with the same file and details; the saved retry key will be reused.";
}

export function isConfirmedUploadSession(value: unknown): value is {
  id: string;
  name: string;
  status: string;
  source_type: string;
} {
  if (!value || typeof value !== "object") return false;
  const session = value as Record<string, unknown>;
  return typeof session.id === "string"
    && typeof session.name === "string"
    && typeof session.status === "string"
    && typeof session.source_type === "string";
}

export class UploadSubmissionGate {
  private locked = false;

  tryStart(): boolean {
    if (this.locked) return false;
    this.locked = true;
    return true;
  }

  release(): void {
    this.locked = false;
  }
}
