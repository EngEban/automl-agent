/**
 * CR4-09: lightweight runtime validators for API responses. A shape
 * drift must surface as a recoverable ApiResponseError, not a white
 * screen from `.map`/`.toFixed` on undefined deep in a panel.
 */
import { ApiResponseError } from "@/lib/api/errors";
import { isRecord } from "../shared.ts";

export function assertRecord<T>(value: unknown): T {
  if (!isRecord(value)) throw new ApiResponseError();
  return value as T;
}

export function assertArray<T>(value: unknown): T[] {
  if (!Array.isArray(value)) throw new ApiResponseError();
  return value as T[];
}

/** List endpoints return either a bare array or an {items: [...]} page. */
export function assertListLike<T>(value: unknown): T {
  if (Array.isArray(value)) return value as T;
  if (isRecord(value) && Array.isArray(value.items)) return value as T;
  throw new ApiResponseError();
}

export function assertFields<T>(
  value: unknown,
  fields: Record<string, "string" | "number" | "boolean" | "array" | "object">,
): T {
  if (!isRecord(value)) throw new ApiResponseError();
  for (const [field, kind] of Object.entries(fields)) {
    const candidate = value[field];
    const ok = kind === "array"
      ? Array.isArray(candidate)
      : kind === "object"
        ? isRecord(candidate)
        : typeof candidate === kind;
    if (!ok) throw new ApiResponseError();
  }
  return value as T;
}

/** Paginated page: {items: [...], total: number, ...}. */
export function assertPage<T>(value: unknown): T {
  if (!isRecord(value) || !Array.isArray(value.items) || typeof value.total !== "number") {
    throw new ApiResponseError();
  }
  return value as T;
}
