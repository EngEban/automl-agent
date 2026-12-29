/**
 * Shared CSV cell encoding for every spreadsheet export.
 *
 * Quoting alone does not stop formula injection: spreadsheet apps may
 * execute a cell whose text starts with =, +, -, or @ (optionally after
 * leading whitespace/tab) as a formula. Prefix such string cells with a
 * single quote so they are treated as text. Non-string values (numbers,
 * booleans) cannot smuggle a formula and are left untouched, so a
 * numeric -5 stays numeric.
 */
export function csvCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  const raw = typeof value === "object" ? JSON.stringify(value) : String(value);
  const text = typeof value === "string" && /^[\t\r\n ]*[=+\-@]/.test(raw) ? `'${raw}` : raw;
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}
