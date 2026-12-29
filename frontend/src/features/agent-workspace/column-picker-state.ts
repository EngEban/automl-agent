/**
 * FE-5: datasets may carry up to ~2,000 columns; rendering a checkbox
 * per column (times several panels) makes the studio unusable. The
 * picker filters by search text and renders a bounded window; the
 * selection itself lives outside and is unaffected by filtering.
 */
export const MAX_VISIBLE_COLUMNS = 100;

export interface ColumnWindow {
  visible: string[];
  matching: number;
  total: number;
}

export function columnWindow(
  columns: readonly string[],
  query: string,
  cap: number = MAX_VISIBLE_COLUMNS,
): ColumnWindow {
  const needle = query.trim().toLocaleLowerCase();
  const matching = needle
    ? columns.filter((column) => column.toLocaleLowerCase().includes(needle))
    : [...columns];
  return {
    visible: matching.slice(0, Math.max(0, cap)),
    matching: matching.length,
    total: columns.length,
  };
}
