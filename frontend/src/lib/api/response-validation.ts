/**
 * CR4-09: lightweight runtime validators for API responses. A shape
 * drift must surface as a recoverable ApiResponseError, not a white
 * screen from `.map`/`.toFixed` on undefined deep in a panel.
 *
 * FE-M3: the checks are deliberately stricter than bare `typeof`:
 * an empty object is not a typed record, a null element is not a
 * list entry, and NaN/Infinity are not usable numbers or totals.
 */
import { ApiResponseError } from "@/lib/api/errors";
import { isRecord } from "../shared.ts";

function hasNullItem(items: unknown[]): boolean {
  return items.some((item) => item === null || item === undefined);
}

export function assertRecord<T>(value: unknown): T {
  if (!isRecord(value) || Object.keys(value).length === 0) {
    throw new ApiResponseError();
  }
  return value as T;
}

export function assertArray<T>(value: unknown): T[] {
  if (!Array.isArray(value) || hasNullItem(value)) throw new ApiResponseError();
  return value as T[];
}

/** List endpoints return either a bare array or an {items: [...]} page. */
export function assertListLike<T>(value: unknown): T {
  if (Array.isArray(value) && !hasNullItem(value)) return value as T;
  if (isRecord(value) && Array.isArray(value.items) && !hasNullItem(value.items)) {
    return value as T;
  }
  throw new ApiResponseError();
}

export type AssertFieldKind =
  | "string"
  | "nonempty-string"
  | "number"
  | "boolean"
  | "array"
  | "object";

export function assertFields<T>(
  value: unknown,
  fields: Record<string, AssertFieldKind>,
): T {
  if (!isRecord(value)) throw new ApiResponseError();
  for (const [field, kind] of Object.entries(fields)) {
    const candidate = value[field];
    const ok = kind === "array"
      ? Array.isArray(candidate) && !hasNullItem(candidate)
      : kind === "object"
        ? isRecord(candidate)
        : kind === "number"
          ? typeof candidate === "number" && Number.isFinite(candidate)
          : kind === "nonempty-string"
            ? typeof candidate === "string" && candidate.length > 0
            : typeof candidate === kind;
    if (!ok) throw new ApiResponseError();
  }
  return value as T;
}

/** Paginated page: {items: [...], total: number, ...}. */
export function assertPage<T>(value: unknown): T {
  if (
    !isRecord(value)
    || !Array.isArray(value.items)
    || hasNullItem(value.items)
    || typeof value.total !== "number"
    || !Number.isInteger(value.total)
    || value.total < 0
  ) {
    throw new ApiResponseError();
  }
  return value as T;
}

/**
 * FRESH-F3: spot-validate nested list items, not just that the
 * container is an array. A drifted item (string/null/missing id)
 * must fail here as a recoverable ApiResponseError instead of
 * crashing a panel that maps over `item.id`/`item.name`.
 */
export function assertItemsFields<T>(
  value: unknown,
  fields: Record<string, AssertFieldKind>,
): T[] {
  const items = assertArray<unknown>(value);
  for (const item of items) assertFields(item, fields);
  return items as T[];
}

/** Page whose items are spot-validated the same way. */
export function assertPageItems<T>(
  value: unknown,
  fields: Record<string, AssertFieldKind>,
): T {
  assertPage(value);
  const items = (value as { items: unknown[] }).items;
  for (const item of items) assertFields(item, fields);
  return value as T;
}

/** Validate fields of a nested array property (e.g. summary.activity). */
export function assertNestedItemsFields<T>(
  value: unknown,
  fields: Record<string, AssertFieldKind>,
  nested: Record<string, Record<string, AssertFieldKind>>,
): T {
  assertFields(value, fields);
  const record = value as Record<string, unknown>;
  for (const [property, itemFields] of Object.entries(nested)) {
    assertItemsFields(record[property], itemFields);
  }
  return value as T;
}
