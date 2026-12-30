"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useMemo, useState } from "react";
import { CheckboxField, TextInput } from "@/components/ui/form-controls";
import { columnWindow, MAX_VISIBLE_COLUMNS } from "./column-picker-state";

/**
 * Searchable, windowed column picker (FE-5). Renders at most
 * MAX_VISIBLE_COLUMNS checkboxes; selected columns outside the window
 * stay selected and are reachable through search.
 */
export function ColumnPicker({
  legend,
  columns,
  selected,
  disabled = false,
  isColumnDisabled,
  labelFor,
  onToggle,
}: {
  legend: string;
  columns: readonly string[];
  selected: readonly string[];
  disabled?: boolean;
  isColumnDisabled?: (column: string) => boolean;
  labelFor?: (column: string) => string;
  onToggle: (column: string, checked: boolean) => void;
}) {
  const [query, setQuery] = useState("");
  const window_ = useMemo(() => columnWindow(columns, query), [columns, query]);
  const selectedSet = useMemo(() => new Set(selected), [selected]);
  return (
    <fieldset className="analysis-studio-model-options">
      <legend>{legend}</legend>
      {columns.length > MAX_VISIBLE_COLUMNS && (
        <TextInput
          label="Search columns"
          type="search"
          value={query}
          disabled={disabled}
          placeholder={`Filter ${columns.length.toLocaleString(intlLocale(currentLocale()))} columns`}
          onChange={(event) => setQuery(event.currentTarget.value)}
        />
      )}
      {window_.visible.map((column) => (
        <CheckboxField
          key={column}
          label={labelFor ? labelFor(column) : column}
          checked={selectedSet.has(column)}
          disabled={disabled || (isColumnDisabled ? isColumnDisabled(column) : false)}
          onChange={(event) => onToggle(column, event.currentTarget.checked)}
        />
      ))}
      {window_.matching > window_.visible.length && (
        <p className="analysis-studio-note" role="status">
          Showing {window_.visible.length.toLocaleString(intlLocale(currentLocale()))} of {window_.matching.toLocaleString(intlLocale(currentLocale()))} matching
          columns ({window_.total.toLocaleString(intlLocale(currentLocale()))} total). Search to reach the rest; selections outside
          this list are kept.
        </p>
      )}
      {window_.matching === 0 && (
        <p className="analysis-studio-note" role="status">No columns match “{query}”.</p>
      )}
    </fieldset>
  );
}
