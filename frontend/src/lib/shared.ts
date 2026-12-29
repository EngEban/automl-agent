import { currentLocale, formatDate } from "../features/i18n/locale.ts";
/**
 * CR4-24: single home for helpers that were copy-pasted across pages
 * (isRecord x10, UUID_PATTERN x7, dateLabel x4, formatPercent xN).
 * Pages migrate to these; behaviour is the union of the old copies.
 */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export const UUID_PATTERN =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isUuid(value: unknown): value is string {
  return typeof value === "string" && UUID_PATTERN.test(value);
}

export function dateLabel(
  value: string | null | undefined,
  fallback = "Unavailable",
): string {
  if (!value) return fallback;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return fallback;
  return formatDate(currentLocale(), date, { dateStyle: "medium" });
}

export function dateTimeLabel(
  value: string | null | undefined,
  fallback = "Unavailable",
): string {
  if (!value) return fallback;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return fallback;
  return formatDate(currentLocale(), date, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

/** Accepts a 0..1 ratio or an already-percent value > 1. */
export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const percent = Math.abs(value) <= 1 ? value * 100 : value;
  return `${percent.toFixed(digits)}%`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let size = bytes / 1024;
  let unit = units[0];
  for (let index = 1; index < units.length && size >= 1024; index += 1) {
    size /= 1024;
    unit = units[index];
  }
  return `${size >= 100 ? size.toFixed(0) : size.toFixed(1)} ${unit}`;
}

/** PUX-15: short, speakable reference for a UUID; full value stays in title/copy. */
export function shortId(id: string): string {
  const clean = id.trim();
  return clean.length > 12 ? `${clean.slice(0, 8)}…` : clean;
}

/**
 * PUX-16: rough remaining-time estimate from elapsed time and reported
 * progress. Returns null when progress is too small to extrapolate
 * honestly; callers must label the value as an estimate.
 */
export function estimatedRemainingMilliseconds(
  elapsedMs: number | null,
  progressPercent: number | null,
): number | null {
  if (elapsedMs === null || progressPercent === null) return null;
  if (!Number.isFinite(elapsedMs) || elapsedMs <= 0) return null;
  if (progressPercent < 5 || progressPercent >= 100) return null;
  return Math.round((elapsedMs * (100 - progressPercent)) / progressPercent);
}
