import type { TableHTMLAttributes } from "react";
import { cn } from "@/lib/utils";

export interface DataTableProps extends TableHTMLAttributes<HTMLTableElement> {
  wrapperClassName?: string;
}

/** Lightweight table styling foundation; feature tables can adopt it incrementally. */
export function DataTable({ className, wrapperClassName, ...props }: DataTableProps) {
  return (
    <div className={cn("data-table-scroll", wrapperClassName)}>
      <table className={cn("data-table", className)} {...props} />
    </div>
  );
}
