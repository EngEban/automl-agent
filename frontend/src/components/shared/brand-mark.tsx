import { cn } from "@/lib/utils";
import Image from "next/image";

export function BrandMark({ compact = false }: { compact?: boolean }) {
  return (
    <span className={cn("brand-lockup", compact && "brand-compact")}>
      <span className="brand-mark" aria-hidden="true">
        <Image src="/assets/brand/brand-mark.svg" width={30} height={30} alt="" aria-hidden priority />
      </span>
      {!compact && (
        <span className="brand-copy">
          <strong>Melyron</strong>
          <span>From Data to Intelligence</span>
        </span>
      )}
    </span>
  );
}
