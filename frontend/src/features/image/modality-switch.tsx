"use client";

// FE-16: extracted from image-panels.tsx (1,426 lines) so pages that
// only need this small switch do not pull the whole image panel
// bundle into their initial chunk; the panels load via next/dynamic.
import { ImageIcon, Images, Table2 } from "lucide-react";
import type { ModalityFilter } from "@/features/image/image-state";
import styles from "./modality-switch.module.css";

export function ModalitySwitch({
  value,
  onChange,
  includeAll = true,
  label = "Dataset modality",
}: {
  value: ModalityFilter;
  onChange: (value: ModalityFilter) => void;
  includeAll?: boolean;
  label?: string;
}) {
  const options: Array<{ value: ModalityFilter; label: string; icon: typeof Table2 }> = [
    ...(includeAll ? [{ value: "all" as const, label: "All", icon: Images }] : []),
    { value: "tabular", label: "Tabular", icon: Table2 },
    { value: "image", label: "Image", icon: ImageIcon },
  ];
  return (
    <div className={styles.switch} role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
        >
          <option.icon size={14} aria-hidden="true" /> {option.label}
        </button>
      ))}
    </div>
  );
}
