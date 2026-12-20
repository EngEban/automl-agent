import { cn } from "@/lib/utils";

export function Spinner({ size = "md", label, decorative = false }: { size?: "sm" | "md" | "lg"; label?: string; decorative?: boolean }) {
  return <span className={cn("spinner", `spinner-${size}`)} role={decorative ? undefined : "status"}
    aria-hidden={decorative || undefined} aria-label={decorative ? undefined : label ?? "Loading"} />;
}
