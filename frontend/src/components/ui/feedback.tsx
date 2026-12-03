import type { ReactNode } from "react";
import Image from "next/image";
import { Activity, Box, CircleAlert, Database, FileText, Search } from "lucide-react";
import { cn } from "@/lib/utils";
export { Spinner } from "./spinner";

export function Skeleton({ className }: { className?: string }) {
  return <span className={cn("skeleton", className)} aria-hidden="true" />;
}

export type EmptyStateVariant = "dataset" | "activity" | "model" | "report" | "search" | "error";

export interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
  variant?: EmptyStateVariant;
  illustration?: string;
  className?: string;
}

function EmptyStateIcon({ variant }: { variant: EmptyStateVariant }) {
  const iconProps = { size: 28, strokeWidth: 1.7, "aria-hidden": true } as const;
  if (variant === "activity") return <Activity {...iconProps} />;
  if (variant === "model") return <Box {...iconProps} />;
  if (variant === "report") return <FileText {...iconProps} />;
  if (variant === "search") return <Search {...iconProps} />;
  if (variant === "error") return <CircleAlert {...iconProps} />;
  return <Database {...iconProps} />;
}

export function EmptyState({
  title,
  description,
  action,
  variant = "dataset",
  illustration,
  className,
}: EmptyStateProps) {
  const resolvedIllustration = illustration ?? (variant === "dataset" ? "/assets/illustrations/dataset-empty.svg" : undefined);

  return (
    <div className={cn("empty-state", `empty-state-${variant}`, className)}>
      {resolvedIllustration ? <Image src={resolvedIllustration} width={180} height={130} alt="" aria-hidden="true" /> : <span className="empty-state-icon"><EmptyStateIcon variant={variant} /></span>}
      <h3>{title}</h3>
      <p>{description}</p>
      {action}
    </div>
  );
}

export type AlertTone = "success" | "warning" | "error" | "info";

export interface AlertProps {
  tone: AlertTone;
  title: string;
  children: ReactNode;
  className?: string;
}

export function Alert({ tone, title, children, className }: AlertProps) {
  return (
    <div className={cn("alert", `alert-${tone}`, className)} role={tone === "error" ? "alert" : "status"}>
      <span className="alert-mark" aria-hidden="true">{tone === "success" ? "✓" : tone === "error" ? "!" : tone === "warning" ? "!" : "i"}</span>
      <div><strong>{title}</strong><div className="alert-message">{children}</div></div>
    </div>
  );
}
