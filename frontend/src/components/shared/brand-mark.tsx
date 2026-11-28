import { cn } from "@/lib/utils";
import Image from "next/image";

export function BrandMark({ compact = false }: { compact?: boolean }) {
  return (
    <span className={cn("brand-lockup", compact && "brand-compact")}>
      <span className="brand-mark" aria-hidden="true">
        <Image src="/assets/brand/brand-mark.svg" width={32} height={32} alt={compact ? "AutoML Agent" : ""} aria-hidden={!compact} priority />
      </span>
      {!compact && (
        <span className="brand-copy">
          <strong>AutoML Agent</strong>
          <span>Intelligent Data Science Workspace</span>
        </span>
      )}
    </span>
  );
}
