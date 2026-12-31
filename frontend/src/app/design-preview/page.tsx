import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { DesignSystemPreview } from "@/components/shared/design-system-preview";

export const metadata: Metadata = {
  title: "Design system preview",
  robots: { index: false, follow: false },
};

// No force-dynamic: it breaks the desktop static export. The
// NODE_ENV gate below keeps this dev-only on every build.

export default function DesignPreviewPage() {
  if (process.env.NODE_ENV !== "development") notFound();
  return <DesignSystemPreview />;
}
