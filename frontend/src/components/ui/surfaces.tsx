import type { HTMLAttributes, ReactNode } from "react";
import { useId } from "react";
import { Info } from "lucide-react";
import { cn } from "@/lib/utils";
import { InteractiveCard } from "./interactive-card";

export type CardVariant = "default" | "subtle" | "interactive";

export interface CardProps extends HTMLAttributes<HTMLElement> {
  variant?: CardVariant;
  hover?: boolean;
}

export function Card({ className, variant = "default", hover = false, ...props }: CardProps) {
  const classes = cn("card", variant !== "default" && `card-${variant}`, hover && "card-hover", className);
  if (hover || variant === "interactive" || classes.split(" ").includes("card-hover")) return <InteractiveCard className={classes} {...props} />;
  return <section className={classes} {...props} />;
}

export function CardHeader({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("card-header", className)} {...props} />;
}

export function CardTitle({ className, ...props }: HTMLAttributes<HTMLHeadingElement>) {
  return <h3 className={cn("card-title", className)} {...props} />;
}

export function CardDescription({ className, ...props }: HTMLAttributes<HTMLParagraphElement>) {
  return <p className={cn("card-description", className)} {...props} />;
}

export interface MetricCardProps {
  label: string;
  value: string;
  detail?: string;
  icon?: ReactNode;
}

export function MetricCard({ label, value, detail, icon }: MetricCardProps) {
  return (
    <Card className="metric-card">
      <div className="metric-topline"><span>{label}</span>{icon && <span className="metric-icon">{icon}</span>}</div>
      <strong className="metric-value">{value}</strong>
      {detail && <span className="metric-detail">{detail}</span>}
    </Card>
  );
}

export type StatusMarker = "dot" | "running" | "queued" | "awaiting-input" | "awaiting-approval" | "cancelling" | "cancelled" | "partial";
export type StatusTone = "success" | "warning" | "error" | "info" | "neutral" | "running" | "awaiting" | "partial";
export type BadgeTone = StatusTone | "brand" | "blue" | "purple" | "green" | "amber" | "red";

export interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  children: ReactNode;
  tone?: BadgeTone;
  marker?: StatusMarker;
}

const badgeToneClass: Record<BadgeTone, string> = {
  neutral: "badge-neutral",
  info: "badge-info",
  success: "badge-success",
  warning: "badge-warning",
  error: "badge-error",
  running: "badge-running",
  awaiting: "badge-awaiting",
  partial: "badge-partial",
  brand: "badge-brand",
  blue: "badge-info",
  purple: "badge-brand",
  green: "badge-success",
  amber: "badge-warning",
  red: "badge-error",
};

export function Badge({ children, tone = "neutral", marker, className, ...props }: BadgeProps) {
  return <span className={cn("badge", badgeToneClass[tone], className)} {...props}>
    {marker && <span className="status-dot" data-marker={marker} aria-hidden="true" />}{children}
  </span>;
}


export interface StatusIndicatorProps extends HTMLAttributes<HTMLSpanElement> {
  label: string;
  tone?: StatusTone;
  marker?: StatusMarker;
}

export function StatusIndicator({ label, tone = "neutral", marker = "dot", className, ...props }: StatusIndicatorProps) {
  return (
    <span className={cn("status-indicator", `status-${tone}`, className)} {...props}>
      <span className="status-dot" data-marker={marker} aria-hidden="true" />
      {label}
    </span>
  );
}

export function Divider({ label }: { label?: string }) {
  if (!label) return <hr className="divider" />;
  return <div className="divider-with-label"><span /> <span>{label}</span> <span /></div>;
}

export function Tooltip({ label, children }: { label: string; children: ReactNode }) {
  const tooltipId = useId();
  return (
    <span className="tooltip" role="note" tabIndex={0} aria-describedby={tooltipId}>
      {children}
      <Info size={14} aria-hidden="true" />
      <span className="tooltip-content" id={tooltipId} role="tooltip">{label}</span>
    </span>
  );
}
