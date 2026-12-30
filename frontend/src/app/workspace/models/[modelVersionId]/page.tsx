import type { Metadata } from "next";
import { ModelVersionDetailPage } from "@/features/models/model-version-detail-page";

export const metadata: Metadata = { title: "Model version" };

// Kept for existing web deep links. generateStaticParams lets the
// desktop static export build (only the placeholder is generated
// there; desktop navigation uses /workspace/models/detail?id=...),
// while the web standalone server still renders any id on demand.
export function generateStaticParams() {
  return [{ modelVersionId: "placeholder" }];
}

export default async function WorkspaceModelVersionRoute({
  params,
}: {
  params: Promise<{ modelVersionId: string }>;
}) {
  const { modelVersionId } = await params;
  return <ModelVersionDetailPage modelVersionId={modelVersionId} />;
}
